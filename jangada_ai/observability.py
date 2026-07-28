"""Observabilidade automática (zero-config): envia cada chamada de LLM para a
plataforma, sem instrumentar o código.

Ative no `.env` do seu projeto:

    JANGADA_OBSERVABILITY=true
    JANGADA_OBSERVABILITY_API_KEY=<chave do projeto>
    # opcional: JANGADA_OBSERVABILITY_ENDPOINT=https://api.jangada.dev.br

A cada `llm.complete(...)`/`parse(...)` (e versões async) um trace é enviado em
background (não bloqueia a app), já com as capacidades detectadas.

Agrupar por lote
----------------
Por padrão cada chamada vira um trace próprio. Para agrupar várias chamadas de
uma request no MESMO lote (mesmo sendo enviadas uma a uma), abra um escopo — um
id de lote é gerado e todas as chamadas de dentro o usam; o backend agrupa:

    from jangada_ai import observability_session

    with observability_session(name="resumo+tradução", user_id="u1"):
        llm.complete("Resuma: ...")     # observation no mesmo trace
        llm.complete("Traduza: ...")    # idem — agrupadas pelo id do lote

Funciona em código sync e async (o escopo usa contextvars).

Encerramento
------------
O envio roda numa thread daemon, então não bloqueia a app. Para o último trace
não se perder quando o processo encerra logo após a última chamada (o
interpretador mataria a thread daemon no meio do POST), um handler `atexit`
espera os envios pendentes com prazo total (`FLUSH_TIMEOUT`). Se precisar
esperar num ponto específico — antes de um `os._exit`/`sys.exit` abrupto, por
exemplo — chame `flush_observability()`.
"""
from __future__ import annotations

import atexit
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Any

from .message import Completion

# Capacidades reconhecidas pela plataforma (referência/normalização).
KNOWN_CAPABILITIES = (
    "tools",
    "mcp",
    "a2a",
    "vision",
    "audio",
    "documents",
    "rag",
    "structured_output",
    "guardrails",
    "cache",
    "agents",
    "embeddings",
)

# Lote (trace) atual — quando ativo, as observations enviadas usam o mesmo id.
_current_group: ContextVar[dict[str, Any] | None] = ContextVar(
    "jangada_obs_group", default=None
)

# Prompt (registry) atual — quando ativo (via PromptVersion.use()), as chamadas
# registram qual prompt/versão as gerou.
_current_prompt: ContextVar[dict[str, Any] | None] = ContextVar(
    "jangada_obs_prompt", default=None
)


@contextmanager
def use_prompt(name: str, version: int) -> Iterator[None]:
    """Marca as chamadas de LLM do `with` como geradas por um prompt do registry.

    Use via `PromptVersion.use()`. As observations enviadas ganham
    `promptName`/`promptVersion` — o painel mostra "qual prompt gerou isso".
    """
    token = _current_prompt.set({"name": name, "version": version})
    try:
        yield
    finally:
        _current_prompt.reset(token)


@contextmanager
def observability_session(
    *,
    id: str | None = None,
    name: str | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Agrupa as chamadas de LLM feitas dentro do `with` num mesmo trace (lote).

    Gera (ou reutiliza, via `id`) um identificador de lote; cada chamada continua
    sendo enviada na hora, mas todas compartilham esse id e o backend as agrupa.
    Devolve o id do lote.
    """
    group = {
        "id": id or str(uuid.uuid4()),
        "name": name,
        "userId": user_id,
        "sessionId": session_id,
        "metadata": metadata,
    }
    token = _current_group.set(group)
    try:
        yield group["id"]
    finally:
        _current_group.reset(token)


def detect_capabilities(
    *,
    method: str = "complete",
    images: Any = None,
    files: Any = None,
    tools: Any = None,
    mcp_servers: Any = None,
    schema: Any = None,
    guardrails: Any = None,
) -> list[str]:
    """Deriva as capacidades de IA a partir dos argumentos de uma chamada."""
    caps: list[str] = []
    if images:
        caps.append("vision")
    if files:
        caps.append("documents")
    if tools:
        caps.append("tools")
    if mcp_servers:
        caps.append("mcp")
    if schema is not None or method in ("parse", "aparse"):
        caps.append("structured_output")
    if guardrails:
        caps.append("guardrails")
    return caps


class _Reporter:
    """Cliente HTTP mínimo que faz POST /v1/ingest (uma instância por processo)."""

    def __init__(self, api_key: str, endpoint: str, *, timeout: float = 5.0) -> None:
        self.api_key = api_key
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout

    def send(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint}/v1/ingest",
            data=data,
            headers={"content-type": "application/json", "x-api-key": self.api_key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            resp.read()


_TRUTHY = {"1", "true", "yes", "on", "sim"}

# Entrypoints genéricos que não dizem nada sobre o que rodou — não viram nome.
_GENERIC_ENTRYPOINTS = {"__main__", "python", "python3", "pytest", "py.test", "-c", "-m"}


def _entry_script_name() -> str | None:
    """Nome do script de entrada (basename sem extensão), ou ``None``.

    Serve de nome-padrão do trace quando não há `observability_session`: em
    scripts/demos, `python examples/02_multi.py` vira `02_multi` no dashboard, em
    vez de uma parede de traces `complete` indistinguíveis. Cai para ``None`` em
    REPL, `-c`, `-m` e runners genéricos (aí o nome recua para o método).
    """
    argv0 = sys.argv[0] if sys.argv else ""
    base = os.path.basename(argv0)
    stem = base.rsplit(".", 1)[0] if "." in base else base
    if not stem or stem.lower() in _GENERIC_ENTRYPOINTS:
        return None
    return stem


def _default_trace_name(method: str | None) -> str | None:
    """Nome de trace sem session: script de entrada, senão o método (complete/…)."""
    return _entry_script_name() or method


def auto_observability() -> _Reporter | None:
    """Reporter configurado por ambiente, ou ``None`` se o modo estiver desligado.

    Ativa quando ``JANGADA_OBSERVABILITY`` é "truthy" (1/true/yes/on/sim) e há um
    token em ``JANGADA_OBSERVABILITY_API_KEY`` (alias: ``..._TOKEN``). O endpoint
    vem de ``JANGADA_OBSERVABILITY_ENDPOINT`` (padrão da plataforma). Lido a cada
    chamada (barato) para refletir mudanças no ambiente.
    """
    flag = os.getenv("JANGADA_OBSERVABILITY", "").strip().lower()
    token = os.getenv("JANGADA_OBSERVABILITY_API_KEY") or os.getenv("JANGADA_OBSERVABILITY_TOKEN")
    if flag not in _TRUTHY or not token:
        return None
    endpoint = os.getenv("JANGADA_OBSERVABILITY_ENDPOINT", "https://api.jangada.dev.br")
    return _Reporter(token, endpoint)


def feedback(
    trace_id: str,
    value: float,
    *,
    name: str = "thumbs",
    comment: str | None = None,
    timeout: float = 5.0,
) -> bool:
    """Envia feedback de produção para um trace. Best-effort (nunca levanta).

    Use o id do trace no SDK — o devolvido por ``observability_session`` (ou o id
    do lote). 👍/👎 em escala numérica: ``value=1`` (positivo) / ``value=-1`` ou
    ``0`` (negativo). Requer ``JANGADA_OBSERVABILITY_API_KEY``; devolve ``True`` se
    enviou, ``False`` se faltou chave/deu erro de rede (não derruba a app).

        with observability_session() as tid:
            resp = llm.complete("...")
        # mais tarde, quando o usuário avaliar:
        feedback(tid, 1, comment="resolveu meu problema")
    """
    token = os.getenv("JANGADA_OBSERVABILITY_API_KEY") or os.getenv("JANGADA_OBSERVABILITY_TOKEN")
    if not token:
        return False
    endpoint = os.getenv("JANGADA_OBSERVABILITY_ENDPOINT", "https://api.jangada.dev.br").rstrip("/")
    payload: dict[str, Any] = {"traceId": trace_id, "name": name, "value": float(value)}
    if comment:
        payload["comment"] = comment
    req = urllib.request.Request(
        f"{endpoint}/v1/feedback",
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json", "x-api-key": token},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
        return True
    except Exception:  # pragma: no cover - best-effort
        return False


def _build_observation(
    completion: Completion,
    latency_ms: int | None,
    capabilities: list[str] | None,
    name: str | None,
    input: Any = None,
    output: Any = None,
) -> dict[str, Any]:
    """Monta o dict de uma observation a partir do Completion (campos não-nulos)."""
    usage = completion.usage or {}
    now = datetime.now(timezone.utc)
    inicio = now - timedelta(milliseconds=latency_ms) if latency_ms else now

    tool_calls = completion.tool_calls or []
    tools = (
        [{"id": tc.id, "name": tc.name, "args": tc.args} for tc in tool_calls] or None
    )

    # capacidades: normaliza (minúsculas/dedupe) e deriva "tools" das tool calls
    caps: list[str] = []
    for c in capabilities or []:
        c = str(c).strip().lower()
        if c and c not in caps:
            caps.append(c)
    if tool_calls and "tools" not in caps:
        caps.append("tools")

    # status: resposta truncada (finish_reason "length") vira INCOMPLETE; o resto
    # é OK. (Erros não geram observation — auto_report ignora completion None.)
    finish = completion.finish_reason
    status = "INCOMPLETE" if finish == "length" else "OK"

    obs: dict[str, Any] = {
        "provider": completion.provider,
        "model": completion.model,
        "name": name,
        "input": input,
        "output": completion.text if output is None else output,
        "promptTokens": usage.get("input_tokens"),
        "completionTokens": usage.get("output_tokens"),
        "usageSource": usage.get("source"),
        "usageEstimated": usage.get("estimated"),
        "costUsd": completion.cost,
        "latencyMs": latency_ms,
        "status": status,
        "finishReason": finish,
        "startedAt": inicio.isoformat(),
        "tools": tools,
        "capabilities": caps or None,
    }
    prompt = _current_prompt.get()
    if prompt:
        obs["promptName"] = prompt["name"]
        obs["promptVersion"] = prompt["version"]
    return {k: v for k, v in obs.items() if v is not None or k == "status"}


# Envios ainda em voo. O envio roda numa thread daemon (não bloqueia a app),
# mas o interpretador mata daemons ao sair — se o processo encerra logo após a
# última chamada, o POST morre no meio e o trace some silenciosamente. Rastreamos
# as threads e esperamos por elas num handler `atexit` (que roda ANTES de os
# daemons serem mortos), com prazo total para não travar o encerramento.
_inflight: set[threading.Thread] = set()
_inflight_lock = threading.Lock()
_atexit_registered = False

# Prazo total (segundos) que o encerramento espera pelos envios pendentes.
FLUSH_TIMEOUT = 5.0


def flush(timeout: float | None = None) -> None:
    """Espera os envios de trace em voo terminarem (best-effort, com prazo total).

    Registrado automaticamente via `atexit`, então normalmente você não precisa
    chamar — serve para garantir que o ÚLTIMO trace não se perca quando o processo
    encerra logo depois da última chamada de LLM. Chame manualmente se quiser
    esperar num ponto específico (ex.: antes de um `sys.exit` abrupto). Nunca
    levanta; ao esgotar o prazo, desiste dos envios restantes.
    """
    deadline = time.monotonic() + (FLUSH_TIMEOUT if timeout is None else timeout)
    with _inflight_lock:
        pendentes = list(_inflight)
    for t in pendentes:
        restante = deadline - time.monotonic()
        if restante <= 0:
            break
        t.join(restante)


def auto_report(
    completion: Completion | None,
    *,
    latency_ms: int | None = None,
    capabilities: list[str] | None = None,
    name: str | None = None,
    input: Any = None,
    output: Any = None,
) -> None:
    """Envia (em background) um trace com a observation desta chamada.

    Não faz nada se o modo automático estiver desligado. Se houver um
    `observability_session` ativo, a observation entra no lote daquele escopo
    (mesmo trace id); senão, vira um trace próprio — nomeado pelo script de
    entrada (ex.: `02_multi`) e, na falta dele, pelo método (`complete`/`parse`/…),
    para nunca aparecer "(sem nome)" no dashboard. Nunca bloqueia nem propaga
    erro — o envio roda numa thread daemon. Um handler `atexit` (ver `flush`)
    espera os envios pendentes no encerramento para não perder o último trace.
    """
    global _atexit_registered
    client = auto_observability()
    if client is None or completion is None:
        return

    group = _current_group.get()
    trace: dict[str, Any] = {
        "id": group["id"] if group else str(uuid.uuid4()),
        "startedAt": datetime.now(timezone.utc).isoformat(),
    }
    if group:
        for src, dst in (("name", "name"), ("userId", "userId"), ("sessionId", "sessionId"), ("metadata", "metadata")):
            if group.get(src):
                trace[dst] = group[src]

    # Sem session (ou session sem nome): nomeia o trace pelo script de entrada
    # (distingue script 02 de 04 no dashboard) e, na falta dele, pelo método
    # (complete/parse/...) — nunca cai em "(sem nome)".
    if not trace.get("name"):
        default = _default_trace_name(name)
        if default:
            trace["name"] = default

    payload = {
        "trace": trace,
        "observations": [
            _build_observation(
                completion, latency_ms, capabilities, name, input, output
            )
        ],
    }

    def _go() -> None:
        try:
            client.send(payload)
        except Exception:  # pragma: no cover - best-effort
            pass
        finally:
            with _inflight_lock:
                _inflight.discard(t)

    t = threading.Thread(target=_go, name="jangada-obs", daemon=True)
    with _inflight_lock:
        _inflight.add(t)
        if not _atexit_registered:
            atexit.register(flush)
            _atexit_registered = True
    t.start()
