"""Circuit breaker por candidato do fallback.

Sem breaker, cada chamada a um `LLM` com fallback tenta o modelo principal de novo,
com todos os retries e backoffs, mesmo que ele esteja fora do ar há minutos. Com
`LLM(..., circuit_breaker=CircuitBreaker())`, depois de `failures` falhas seguidas
de um candidato (já contando os retries como uma falha só), o circuito dele abre e
as próximas chamadas vão direto para o próximo candidato durante `cooldown`
segundos. Passado o cooldown, o circuito fica meio aberto: a próxima chamada testa
o candidato; sucesso fecha o circuito, falha abre de novo por mais um cooldown.

O estado fica no objeto `CircuitBreaker`, por chave `"provider:name"` do candidato
(o `name` do `LLM` é o modelo, se não for passado). Um mesmo breaker pode ser
compartilhado por vários `LLM` do processo. Para dois candidatos com o mesmo
provider e modelo (pool de chaves), dê um `name=` diferente a cada um.

Python puro, sem dependência. Thread-safe (lock simples; nada de I/O dentro dele).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

from .errors import TRANSIENT, LLMError

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"


@dataclass
class _State:
    failures: int = 0
    opened_at: float | None = None


class CircuitBreaker:
    """Abre o circuito de um candidato depois de `failures` falhas seguidas.

    Args:
        failures: falhas seguidas (depois dos retries) que abrem o circuito. Padrão 3.
        cooldown: segundos com o circuito aberto antes de testar de novo. Padrão 30.
        count_on: erros que contam como falha. Padrão: `errors.TRANSIENT` (rate
            limit, timeout, conexão e 5xx). Erro fora dessa lista (ex.: auth, bad
            request) não conta, mas também não zera a contagem.
        clock: função de tempo em segundos (padrão `time.monotonic`); útil em testes.
    """

    def __init__(
        self,
        failures: int = 3,
        cooldown: float = 30.0,
        *,
        count_on: tuple[type[LLMError], ...] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not isinstance(failures, int) or failures < 1:
            raise ValueError(f"failures deve ser um inteiro >= 1 (recebi {failures!r}).")
        if cooldown < 0:
            raise ValueError(f"cooldown deve ser >= 0 (recebi {cooldown!r}).")
        self.failures = failures
        self.cooldown = float(cooldown)
        self.count_on: tuple[type[LLMError], ...] = tuple(count_on) if count_on else TRANSIENT
        self._clock = clock or time.monotonic
        self._states: dict[str, _State] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key_for(llm) -> str:
        """Chave do candidato no breaker: `"provider:name"`."""
        return f"{llm.provider_name}:{llm.name}"

    def _state_of(self, st: _State) -> str:
        if st.opened_at is None:
            return CLOSED
        if self._clock() - st.opened_at >= self.cooldown:
            return HALF_OPEN
        return OPEN

    def state(self, key: str) -> str:
        """`"closed"`, `"open"` ou `"half_open"` para a chave."""
        with self._lock:
            st = self._states.get(key)
            return CLOSED if st is None else self._state_of(st)

    def allow(self, key: str) -> bool:
        """True se a chamada pode ir ao candidato (fechado ou meio aberto)."""
        return self.state(key) != OPEN

    def retry_in(self, key: str) -> float:
        """Segundos até o circuito aberto deixar testar de novo (0 se não está aberto)."""
        with self._lock:
            st = self._states.get(key)
            if st is None or st.opened_at is None:
                return 0.0
            return max(0.0, self.cooldown - (self._clock() - st.opened_at))

    def record_success(self, key: str) -> None:
        """Sucesso fecha o circuito e zera a contagem."""
        with self._lock:
            self._states.pop(key, None)

    def record_failure(self, key: str, error: BaseException | None = None) -> None:
        """Conta uma falha (se `error` estiver em `count_on`) e abre o circuito ao
        chegar em `failures`. Falha no estado meio aberto reabre na hora."""
        if error is not None and not isinstance(error, self.count_on):
            return
        with self._lock:
            st = self._states.setdefault(key, _State())
            half_open = st.opened_at is not None and self._state_of(st) == HALF_OPEN
            st.failures += 1
            if half_open or st.failures >= self.failures:
                st.opened_at = self._clock()

    def reset(self, key: str | None = None) -> None:
        """Fecha o circuito de uma chave (ou de todas, sem argumento)."""
        with self._lock:
            if key is None:
                self._states.clear()
            else:
                self._states.pop(key, None)

    def __repr__(self) -> str:
        return f"CircuitBreaker(failures={self.failures}, cooldown={self.cooldown})"
