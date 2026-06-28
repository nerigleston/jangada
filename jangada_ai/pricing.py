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
    for item in data.get("token", []) or []:
        try:
            register_price(item["pattern"], float(item["input"]), float(item["output"]))
            n += 1
        except (KeyError, TypeError, ValueError, re.error):
            continue
    for item in data.get("audio", []) or []:
        try:
            register_audio_price(item["pattern"], float(item["per_minute"]))
            n += 1
        except (KeyError, TypeError, ValueError, re.error):
            continue
    return n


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


# ---------- preços embutidos (aproximados, USD / 1M tokens) ----------
# Ordem: GENÉRICO primeiro, ESPECÍFICO depois. Como register_price PREPENDE, o
# específico fica no início da lista e é checado antes (ex.: gpt-4o-mini precisa
# vencer gpt-4o). Verificado jun/2026 — confira a página de preços do provider.

# Groq (aprox.)
# ⚠️ llama-3.1-8b-instant e llama-3.3-70b-versatile foram DEPRECIADOS no free/dev
# tier em 17/06/2026 (ainda funcionam; sem data de shutdown). Substitutos
# recomendados pelo Groq: openai/gpt-oss-20b e openai/gpt-oss-120b.
register_price(r"llama-3\.1-8b", 0.05, 0.08)
register_price(r"llama-3\.3-70b", 0.59, 0.79)
register_price(r"gpt-oss-20b", 0.075, 0.30)               # Groq (substituto do llama-3.1-8b)
register_price(r"gpt-oss-120b", 0.15, 0.60)              # Groq (substituto do llama-3.3-70b)

# Anthropic (Claude 4.x / 5.x)
register_price(r"claude-haiku", 1.00, 5.00)                # Haiku 4.5
register_price(r"claude-sonnet", 3.00, 15.00)             # Sonnet 4.6
register_price(r"claude-opus", 5.00, 25.00)              # Opus 4.8 (antes 15/75 = legado)
register_price(r"claude-fable-5", 10.00, 50.00)         # Fable 5 (GA jun/2026, modelo top)

# Gemini (genérico antes do -lite, que é mais específico)
register_price(r"gemini-2\.5-flash", 0.30, 2.50)
register_price(r"gemini-2\.5-flash-lite", 0.10, 0.40)
register_price(r"gemini-2\.5-pro", 1.25, 10.00)
register_price(r"gemini-3\.1-pro", 2.00, 12.00)           # 3.1 Pro (≤200k; >200k = 4/18, não modelado)
register_price(r"gemini-3\.1-flash-lite", 0.25, 1.50)     # corrigido (era 0.10/0.40, preço do 2.5-flash-lite)
register_price(r"gemini-3\.5-flash", 1.50, 9.00)

# OpenAI (genérico antes dos mini/nano e do gpt-5.2)
register_price(r"gpt-4o", 2.50, 10.00)
register_price(r"gpt-4o-mini", 0.15, 0.60)
register_price(r"gpt-4\.1", 2.00, 8.00)
register_price(r"gpt-4\.1-mini", 0.40, 1.60)
register_price(r"gpt-4\.1-nano", 0.10, 0.40)
register_price(r"gpt-5", 1.25, 10.00)
register_price(r"gpt-5\.2", 1.75, 14.00)
register_price(r"gpt-5\.4", 2.50, 15.00)                  # GPT-5.4 (≤~270k; faixa longa não modelada)
register_price(r"gpt-5\.4-mini", 0.75, 4.50)              # específico vence gpt-5.4
register_price(r"gpt-5\.5", 5.00, 30.00)                  # GPT-5.5 flagship (abr/2026)

# Embeddings — só input (output = 0)
register_price(r"text-embedding-3-small", 0.02, 0.0)       # OpenAI
register_price(r"text-embedding-3-large", 0.13, 0.0)       # OpenAI
register_price(r"text-embedding-ada-002", 0.10, 0.0)       # OpenAI (legado)
register_price(r"gemini-embedding", 0.15, 0.0)             # gemini-embedding-001

# OpenRouter — o modelo é qualificado por provedor (ex.: "openai/gpt-4o"), mas
# como price_for usa re.search (substring), as regras acima JÁ casam pelo sufixo
# (openai/gpt-4o, anthropic/claude-sonnet-4.6, google/gemini-2.5-flash, ...). As
# linhas abaixo cobrem modelos populares exclusivos do OpenRouter (preços aprox.
# da página de modelos). Modelos não listados aqui ficam sem custo (cost=None) —
# sobrescreva com register_price() se precisar.
register_price(r"mistral-medium-3", 1.50, 7.50)            # mistralai/mistral-medium-3.5
register_price(r"glm-5", 0.95, 3.00)                       # z-ai/glm-5.2
register_price(r"minimax-m3", 0.30, 1.20)                  # minimax/minimax-m3

# ---------- transcrição de áudio (aproximado, USD / MINUTO) ----------
# Cobrado por minuto de ÁUDIO, não por token. Só conta quando o usage traz
# 'audio_seconds' (a transcrição precisa devolver a duração — ver os adapters e
# o doc de áudio). GENÉRICO primeiro, ESPECÍFICO depois (register_audio_price
# PREPENDE, então o específico vence). Verificado jun/2026.
register_audio_price(r"whisper-1", 0.006)                  # OpenAI $0.006/min
register_audio_price(r"gpt-4o-transcribe", 0.006)         # OpenAI $0.006/min
register_audio_price(r"gpt-4o-mini-transcribe", 0.003)    # OpenAI $0.003/min
register_audio_price(r"whisper-large-v3", 0.111 / 60)     # Groq $0.111/h
register_audio_price(r"whisper-large-v3-turbo", 0.04 / 60)  # Groq $0.04/h (vence o genérico acima)
# Gemini transcreve via modelo multimodal (generateContent): o áudio entra como
# input tokens e o custo já sai pela tabela de tokens — não há preço por minuto.
