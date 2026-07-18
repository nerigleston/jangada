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
"""
from __future__ import annotations

import json
import os
import threading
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
    (mesmo trace id); senão, vira um trace próprio. Nunca bloqueia nem propaga
    erro — o envio roda numa thread daemon.
    """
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

    threading.Thread(target=_go, daemon=True).start()
