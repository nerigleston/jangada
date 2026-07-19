"""Tabela de preços (aproximada) e cálculo de custo por chamada.

ATENÇÃO: preços de API mudam com frequência. Os valores aqui são um retrato
aproximado (USD por 1M de tokens) e servem de ponto de partida. Verifique a
página de preços do provider e sobrescreva com `register_price()` quando
precisar de exatidão para billing.

A tabela embutida abaixo é o **fallback offline** (sempre disponível, sem rede no
import). Os preços mais recentes (publicados sem precisar atualizar a lib) chegam
de duas formas:

- **Automático** (padrão): a primeira vez que um custo é calculado (logo abaixo de
  cada chamada de provider, em `compute_cost`), a lib dispara **em background** um
  refresh do catálogo remoto, cacheado por **1 dia**. O usuário não escreve nada; o
  `import` não toca a rede; a chamada não trava (as primeiras usam o embutido até o
  refresh terminar). Desligue com a env `JANGADA_NO_PRICE_REFRESH=1`.
- **Manual** (`refresh_prices()`): para controle explícito/síncrono (ex.: garantir
  preços frescos no boot, ou forçar com `force=True`).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import warnings
from pathlib import Path

# URL padrão do catálogo de preços publicado (atualizado pela manutenção diária,
# sem exigir release da lib). Pode ser trocada por env JANGADA_PRICES_URL.
DEFAULT_PRICES_URL = "https://jangada.dev.br/prices.json"

# Auto-refresh: dispara no máximo UMA vez por processo (e a rede em si, no máximo
# 1x/dia por causa do cache em disco). Em background, nunca trava a chamada.
_auto_refresh_started = False
_auto_refresh_lock = threading.Lock()

# (regex do modelo, (input_per_mtok, output_per_mtok)). Primeira regra que casa vence.
_PRICES: list[tuple[re.Pattern[str], tuple[float, float]]] = []

# (regex do modelo, usd_por_minuto). Transcrição Whisper/gpt-4o-transcribe é
# cobrada por MINUTO de áudio, não por token. Só entra no custo quando o usage
# traz 'audio_seconds' (ver os providers de transcrição). Primeira regra vence.
_AUDIO_PRICES: list[tuple[re.Pattern[str], float]] = []


def register_price(pattern: str, input_per_mtok: float, output_per_mtok: float) -> None:
    """Registra/sobrescreve preço por token (no início, tem prioridade)."""
    _PRICES.insert(0, (re.compile(pattern), (input_per_mtok, output_per_mtok)))


def register_audio_price(pattern: str, usd_per_minute: float) -> None:
    """Registra/sobrescreve preço de transcrição POR MINUTO (no início, tem prioridade)."""
    _AUDIO_PRICES.insert(0, (re.compile(pattern), usd_per_minute))


def export_prices() -> dict:
    """Serializa a tabela atual num dict JSON-able (formato do `prices.json`).

    A ordem segue a de REGISTRO (genérico antes, específico depois) — replayar
    essa lista com `load_prices`/`register_price` reconstrói a precedência (a
    primeira regra que casa vence). É o que a manutenção diária usa para gerar o
    `prices.json` publicado a partir da tabela embutida.
    """
    return {
        "version": 1,
        "token": [
            {"pattern": rx.pattern, "input": p[0], "output": p[1]}
            for rx, p in reversed(_PRICES)
        ],
        "audio": [
            {"pattern": rx.pattern, "per_minute": pm}
            for rx, pm in reversed(_AUDIO_PRICES)
        ],
    }


def load_prices(data: dict) -> int:
    """Sobrepõe a tabela com um dict no formato de `export_prices`.

    Cada entrada vira um `register_price`/`register_audio_price` (que PREPENDE),
    então o que vem aqui tem prioridade sobre o embutido. Retorna quantas regras
    aplicou. Ignora entradas malformadas (não levanta).
    """
    n = 0
    token_batch: list[str] = []
    for item in data.get("token", []) or []:
        try:
            register_price(item["pattern"], float(item["input"]), float(item["output"]))
            token_batch.append(item["pattern"])
            n += 1
        except (KeyError, TypeError, ValueError, re.error):
            continue
    audio_batch: list[str] = []
    for item in data.get("audio", []) or []:
        try:
            register_audio_price(item["pattern"], float(item["per_minute"]))
            audio_batch.append(item["pattern"])
            n += 1
        except (KeyError, TypeError, ValueError, re.error):
            continue
    _warn_shadowed(token_batch, "token")
    _warn_shadowed(audio_batch, "áudio")
    return n


def _warn_shadowed(patterns: list[str], kind: str) -> None:
    """Avisa quando um catálogo vem FORA DE ORDEM: uma regra específica ofuscada por
    uma genérica listada DEPOIS dela no mesmo lote.

    Convenção: genérico ANTES, específico DEPOIS. Como o registro PREPENDE, a entrada
    que vem DEPOIS no arquivo ganha prioridade — então uma genérica posterior a uma
    específica que ela casa faz o preço genérico ser cobrado no lugar, **silenciosamente**
    (ex.: `glm-4.7` depois de `glm-4.7-flash` → cobra `glm-4.7`).

    A checagem é feita **só sobre o lote carregado** (não sobre a tabela global): valida
    a ordenação interna do catálogo, sem falso-positivar por sobreposição entre catálogos
    (ex.: recarregar o embutido, ou o remoto sobrepondo o embutido).
    """
    compiladas: list[tuple[str, re.Pattern[str]]] = []
    for p in patterns:
        try:
            compiladas.append((p, re.compile(p)))
        except re.error:
            continue
    for i, (pi, _) in enumerate(compiladas):
        # "modelo representante" do padrão: desescapa (\. -> .) e tira âncoras, pra
        # testar sobreposição de forma robusta a metacaracteres de regex.
        amostra = re.sub(r"\\(.)", r"\1", pi).strip("^$")
        for pk, rk in compiladas[i + 1:]:  # posterior no arquivo = maior prioridade
            if pk != pi and rk.search(amostra):
                warnings.warn(
                    f"[jangada.pricing] regra de preço ({kind}) '{pi}' está ofuscada por "
                    f"'{pk}', listada depois no catálogo (logo, maior prioridade) e que "
                    f"também casa '{pi}' — o preço de '{pk}' será cobrado no lugar. Liste "
                    f"o padrão GENÉRICO antes do específico.",
                    stacklevel=3,
                )
                break  # um aviso por regra ofuscada basta


def _cache_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(base) / "jangada" / "prices.json"


def refresh_prices(
    url: str | None = None,
    *,
    ttl: float = 86400.0,
    timeout: float = 5.0,
    force: bool = False,
) -> bool:
    """Busca o `prices.json` publicado e sobrepõe a tabela embutida.

    Mantém a lib atualizada com os preços do dia SEM precisar dar `pip install -U`:
    a tabela embutida é só o fallback offline; esta função puxa o catálogo remoto
    (atualizado pela manutenção diária) e o aplica por cima via `register_price`.

    Por padrão a lib já chama isto **automaticamente em background** na primeira vez
    que calcula um custo (ver `_maybe_auto_refresh`); use esta função direto só para
    controle explícito/síncrono (boot do app, `force=True`, URL custom). Nunca roda
    no import.

    - `url`: de onde baixar. Default: env `JANGADA_PRICES_URL` ou `DEFAULT_PRICES_URL`.
    - `ttl`: usa o cache local (`~/.cache/jangada/prices.json`) sem rede enquanto
      estiver mais novo que `ttl` segundos (padrão 24h).
    - `timeout`: timeout da requisição (s).
    - `force`: ignora o cache e rebusca da rede.

    Resiliente: se a rede falhar, cai para o cache (mesmo vencido) e, se não houver,
    para a tabela embutida — **nunca levanta**. Retorna `True` se aplicou preços
    (de rede ou cache), `False` se ficou só no embutido.
    """
    url = url or os.environ.get("JANGADA_PRICES_URL") or DEFAULT_PRICES_URL
    cache = _cache_path()
    data: dict | None = None

    if not force and cache.exists():
        try:
            if (time.time() - cache.stat().st_mtime) < ttl:
                data = json.loads(cache.read_text(encoding="utf-8"))
        except Exception:
            data = None

    if data is None:
        try:
            import urllib.request  # preguiçoso (stdlib, sem dep nova)

            with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
                raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(raw, encoding="utf-8")
            except Exception:
                pass  # cache é best-effort
        except Exception:
            if cache.exists():  # rede falhou: tenta cache vencido
                try:
                    data = json.loads(cache.read_text(encoding="utf-8"))
                except Exception:
                    data = None

    if not data:
        return False
    load_prices(data)
    return True


def _maybe_auto_refresh() -> None:
    """Dispara `refresh_prices()` em background, no máximo 1x por processo.

    Chamado de dentro de `compute_cost` (logo abaixo de cada chamada de provider).
    Não bloqueia: a busca roda numa thread daemon e o cache em disco (TTL 1 dia)
    garante que a rede seja tocada no máximo 1x/dia mesmo entre processos. As
    primeiras chamadas usam a tabela embutida até a thread terminar. Desligue com a
    env `JANGADA_NO_PRICE_REFRESH=1`.
    """
    global _auto_refresh_started
    if _auto_refresh_started:
        return
    if os.environ.get("JANGADA_NO_PRICE_REFRESH", "").lower() in ("1", "true", "yes"):
        return
    with _auto_refresh_lock:
        if _auto_refresh_started:
            return
        _auto_refresh_started = True

    def _run() -> None:
        try:
            refresh_prices()  # respeita o cache de 1 dia; nunca levanta
        except Exception:
            pass

    threading.Thread(target=_run, name="jangada-price-refresh", daemon=True).start()


def price_for(model: str) -> tuple[float, float] | None:
    for rx, price in _PRICES:
        if rx.search(model):
            return price
    return None


def audio_price_for(model: str) -> float | None:
    """Preço de transcrição em USD por minuto, se houver regra para o modelo."""
    for rx, price in _AUDIO_PRICES:
        if rx.search(model):
            return price
    return None


def compute_cost(model: str, usage: dict | None) -> float | None:
    """Custo em USD a partir do usage.

    Dois regimes, sem dupla contagem:
    - **Áudio por minuto** (transcrição): quando `usage['audio_seconds']` existe e
      o modelo tem preço de áudio, cobra `segundos/60 * preço_por_minuto` e ignora
      tokens (modelos token-based de transcrição também caem aqui se trouxerem
      duração — ver providers).
    - **Tokens** (texto, e imagem que os providers já contam como input tokens):
      `input*preço_in + output*preço_out`.

    Retorna `None` quando não há como estimar (modelo fora das tabelas, ou usage
    sem tokens nem duração) — honesto, não inventa preço.
    """
    _maybe_auto_refresh()  # 1x por processo, em background (cache 1 dia); não trava
    if not usage:
        return None
    secs = usage.get("audio_seconds")
    if secs:
        ap = audio_price_for(model)
        if ap is not None:
            return (secs / 60.0) * ap
        # tem duração mas sem preço de áudio: tenta cair para tokens, se houver.
    price = price_for(model)
    if price is None:
        return None
    inp = usage.get("input_tokens") or 0
    out = usage.get("output_tokens") or 0
    if not inp and not out:
        return None
    return (inp * price[0] + out * price[1]) / 1_000_000


# ---------- catálogo embutido (fallback offline) — carregado do prices.json ----
# FONTE ÚNICA: os preços ficam num JSON, não mais hardcoded aqui. `prices.json`
# (empacotado junto da lib) é o **fallback offline** e é carregado no import via
# `load_prices`. Em runtime, o catálogo publicado em jangada.dev.br/prices.json
# (atualizado sem release) sobrepõe este embutido (ver refresh_prices/auto-refresh).
#
# Para ATUALIZAR preço/modelo: edite o JSON, NÃO este arquivo. O snapshot embutido
# (`jangada_ai/prices.json`) é sincronizado do JSON servido na LP a cada release da
# lib — ver maintenance/pricing.md (seção ARQUITETURA).
#
# Ordem das listas no JSON: GENÉRICO antes, ESPECÍFICO depois (load_prices PREPENDE,
# então o específico fica na frente e vence — ex.: gpt-4o-mini vence gpt-4o).

def _load_embedded_prices() -> None:
    """Carrega o `prices.json` empacotado como fallback offline (sem rede)."""
    try:
        from importlib.resources import files

        raw = files("jangada_ai").joinpath("prices.json").read_text(encoding="utf-8")
        load_prices(json.loads(raw))
    except Exception:
        # sem o arquivo (cenário muito raro): a lib segue funcionando, só sem
        # tabela base — custo cai para None até um refresh_prices/register_price.
        pass


_load_embedded_prices()
