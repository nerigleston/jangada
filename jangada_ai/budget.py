"""Teto de gasto em US$ por janela de tempo, por usuário ou global.

`LLM(..., budget=Budget(max_cost=5.0, per="day"))` soma o `Completion.cost` de cada
chamada bem-sucedida e, quando o gasto da janela atual chega em `max_cost`, as
próximas chamadas levantam `BudgetExceededError` sem ir ao provider. A janela vira
sozinha (hora, dia, semana ou mês em UTC) e o gasto volta a zero.

Com `key=`, o gasto é separado por chave: uma função sem argumentos, chamada a cada
requisição, que devolve o id do usuário/tenant atual (ex.: lido de um `ContextVar`
que o middleware do seu app preenche). `None` vira a chave global `"*"`.

Limites, de propósito:
- A checagem é ANTES da chamada e o custo só é conhecido DEPOIS. A última chamada
  da janela pode passar do teto (mesma regra do `Agent(max_cost=)`).
- Chamada sem preço conhecido (`cost=None`) não conta. Veja `pricing.register_price`.
- `stream`/`astream` (só texto) não trazem usage: são barrados com o teto estourado,
  mas não somam. `stream_complete`/`astream_complete` somam pelo evento `done`.
- O estado fica em memória, no processo. Vários workers ou réplicas têm cada um o
  seu; para teto compartilhado entre máquinas, use um gateway ou guarde o gasto no
  seu banco e chame `add()`/`spent()` você mesmo.

Python puro, sem dependência. Thread-safe (lock simples).
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Callable

from .errors import BudgetExceededError

PERIODS = (None, "minute", "hour", "day", "week", "month")
GLOBAL_KEY = "*"
_SECONDS = {"minute": 60, "hour": 3600, "day": 86400}


def _window(per: str | None, t: float) -> int:
    """Id da janela que contém o instante `t` (segundos epoch, UTC)."""
    if per is None:
        return 0
    if per in _SECONDS:
        return int(t // _SECONDS[per])
    if per == "week":  # semana começa na segunda; 1970-01-01 foi uma quinta
        return int((t // 86400 + 3) // 7)
    d = datetime.fromtimestamp(t, tz=timezone.utc)
    return d.year * 12 + (d.month - 1)


def _window_end(per: str, window: int) -> float:
    """Instante (epoch) em que a janela `window` termina."""
    if per in _SECONDS:
        return float((window + 1) * _SECONDS[per])
    if per == "week":
        return float(((window + 1) * 7 - 3) * 86400)
    ano, mes = divmod(window + 1, 12)
    return datetime(ano, mes + 1, 1, tzinfo=timezone.utc).timestamp()


class Budget:
    """Teto de gasto em US$ por janela de tempo.

    Args:
        max_cost: teto em US$ por janela (e por chave, com `key=`). Precisa ser > 0.
        per: janela que zera o gasto: `None` (nunca zera, vale pela vida do objeto),
            `"minute"`, `"hour"`, `"day"`, `"week"` (segunda a domingo) ou
            `"month"`. Sempre em UTC.
        key: função sem argumentos que devolve a chave atual (usuário, tenant).
            Sem ela, ou se ela devolver `None`, o gasto é global.
        clock: função de tempo em segundos epoch (padrão `time.time`); útil em testes.
    """

    def __init__(
        self,
        max_cost: float,
        per: str | None = None,
        *,
        key: Callable[[], str | None] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if isinstance(max_cost, bool) or not isinstance(max_cost, (int, float)) or max_cost <= 0:
            raise ValueError(f"max_cost deve ser um número > 0 (recebi {max_cost!r}).")
        if per not in PERIODS:
            raise ValueError(f"per deve ser um de {PERIODS} (recebi {per!r}).")
        self.max_cost = float(max_cost)
        self.per = per
        self.key = key
        self._clock = clock or time.time
        self._spent: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def current_key(self) -> str:
        """Chave da chamada atual (resultado de `key()`, ou `"*"`)."""
        k = self.key() if self.key is not None else None
        return GLOBAL_KEY if k is None else str(k)

    def _resolve(self, key: str | None) -> str:
        return self.current_key() if key is None else str(key)

    def _spent_now(self, k: str, now: float) -> float:
        reg = self._spent.get(k)
        if reg is None or reg[0] != _window(self.per, now):
            return 0.0
        return reg[1]

    def spent(self, key: str | None = None) -> float:
        """Gasto da janela atual, em US$."""
        k = self._resolve(key)
        with self._lock:
            return self._spent_now(k, self._clock())

    def remaining(self, key: str | None = None) -> float:
        """Quanto falta para o teto na janela atual (nunca negativo)."""
        return max(0.0, self.max_cost - self.spent(key))

    def resets_in(self) -> float | None:
        """Segundos até a janela atual virar (`None` com `per=None`)."""
        if self.per is None:
            return None
        now = self._clock()
        return max(0.0, _window_end(self.per, _window(self.per, now)) - now)

    def exceeded(self, key: str | None = None) -> bool:
        """True se o gasto da janela atual já chegou no teto."""
        return self.spent(key) >= self.max_cost

    def check(self, key: str | None = None, *, provider: str | None = None) -> None:
        """Levanta `BudgetExceededError` se o teto da janela atual já foi atingido."""
        k = self._resolve(key)
        gasto = self.spent(k)
        if gasto < self.max_cost:
            return
        quando = self.resets_in()
        zera = "" if quando is None else f" O gasto zera em {quando:.0f}s."
        quem = "" if k == GLOBAL_KEY else f" para a chave {k!r}"
        raise BudgetExceededError(
            f"Teto de gasto atingido{quem}: US$ {gasto:.4f} de US$ {self.max_cost:.4f}"
            f"{'' if self.per is None else ' por ' + self.per}.{zera}"
            " Nenhuma chamada foi feita ao provider.",
            provider=provider,
        )

    def add(self, cost: float | None, key: str | None = None) -> None:
        """Soma `cost` ao gasto da janela atual. `None` (sem preço) é ignorado."""
        if cost is None:
            return
        k = self._resolve(key)
        with self._lock:
            now = self._clock()
            self._spent[k] = (_window(self.per, now), self._spent_now(k, now) + float(cost))

    def reset(self, key: str | None = None) -> None:
        """Zera o gasto de uma chave (ou de todas, sem argumento)."""
        with self._lock:
            if key is None:
                self._spent.clear()
            else:
                self._spent.pop(str(key), None)

    def __repr__(self) -> str:
        return f"Budget(max_cost={self.max_cost}, per={self.per!r})"
