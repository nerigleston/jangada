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
Os envios entram numa fila limitada (`QUEUE_MAXSIZE`) consumida por poucas
threads daemon (no máximo `MAX_WORKERS`), então não bloqueiam a app nem abrem uma
thread por chamada. Com a fila cheia (endpoint lento/fora do ar sob rajada), o
evento é descartado e contado em `dropped_count()` — a chamada do usuário nunca
espera. Para o último trace não se perder quando o processo encerra logo após a
última chamada (o interpretador mataria as threads daemon no meio do POST), um
handler `atexit` espera a fila esvaziar com prazo total (`FLUSH_TIMEOUT`). Se
precisar esperar num ponto específico — antes de um `os._exit`/`sys.exit`
abrupto, por exemplo — chame `flush_observability()`.

Segurança: o endpoint precisa ser `https://` (ou `http://localhost` para dev) —
com outro esquema a observabilidade fica desligada, para a chave e os prompts não
trafegarem em claro. Falhas de envio nunca propagam; saem em `logging` (logger
`jangada_ai`, nível DEBUG).
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from typing import Any

from .message import Completion

_log = logging.getLogger("jangada_ai")

DEFAULT_ENDPOINT = "https://api.jangada.dev.br"

# Tamanho máximo de texto enviado em `input`/`output`/`error` (o client já corta o
# input em 20k; aqui vale para o output e para o que chegar de outros caminhos).
OUTPUT_MAX_CHARS = 20_000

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

# Credenciais do escopo — quando ativas (via `observability_session(api_key=...)`),
# valem no lugar das variáveis de ambiente. Permite uma chave por tenant no mesmo
# processo (ex.: SaaS multiempresa), sem mexer em `os.environ`.
_current_creds: ContextVar[dict[str, str] | None] = ContextVar(
    "jangada_obs_creds", default=None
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
    api_key: str | None = None,
    endpoint: str | None = None,
) -> Iterator[str]:
    """Agrupa as chamadas de LLM feitas dentro do `with` num mesmo trace (lote).

    Gera (ou reutiliza, via `id`) um identificador de lote; cada chamada continua
    sendo enviada na hora, mas todas compartilham esse id e o backend as agrupa.
    Devolve o id do lote.

    `api_key` (e, opcional, `endpoint`) trocam as credenciais só dentro do `with`:
    as chamadas vão para o projeto dessa chave, mesmo sem
    ``JANGADA_OBSERVABILITY=true`` no ambiente — passar a chave já é a intenção de
    enviar. É o caminho para multi-tenant (uma chave por empresa no mesmo
    processo); vale para threads/tasks que herdam o contexto. Sem `api_key`, um
    `with` interno herda as credenciais do externo. `endpoint` sem `api_key` é
    ignorado.
    """
    group = {
        "id": id or str(uuid.uuid4()),
        "name": name,
        "userId": user_id,
        "sessionId": session_id,
        "metadata": metadata,
    }
    creds_token = None
    if api_key:
        creds: dict[str, str] = {"api_key": api_key}
        if endpoint:
            creds["endpoint"] = endpoint
        creds_token = _current_creds.set(creds)
    token = _current_group.set(group)
    try:
        yield group["id"]
    finally:
        _current_group.reset(token)
        if creds_token is not None:
            _current_creds.reset(creds_token)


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


def _endpoint_seguro(endpoint: str) -> bool:
    """`https://` com host — ou `http://` só para localhost (dev)."""
    try:
        u = urllib.parse.urlparse(endpoint)
    except Exception:
        return False
    if u.scheme == "https":
        return bool(u.hostname)
    return u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1", "::1")


_avisou_endpoint: set[str] = set()


def _endpoint_configurado(override: str | None = None) -> str | None:
    """Endpoint do escopo/env (ou o padrão), ou `None` se o esquema não for seguro."""
    endpoint = (
        override or os.getenv("JANGADA_OBSERVABILITY_ENDPOINT") or DEFAULT_ENDPOINT
    ).strip()
    if _endpoint_seguro(endpoint):
        return endpoint.rstrip("/")
    if endpoint not in _avisou_endpoint:
        _avisou_endpoint.add(endpoint)
        _log.warning(
            "[jangada.observability] endpoint %r recusado: use "
            "https:// (http:// só para localhost). Observabilidade desligada.", endpoint,
        )
    return None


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
    vem de ``JANGADA_OBSERVABILITY_ENDPOINT`` (padrão da plataforma) e precisa ser
    ``https://`` (``http://`` só em localhost) — senão fica desligado. Lido a cada
    chamada (barato) para refletir mudanças no ambiente. Dentro de um
    ``observability_session(api_key=...)`` valem as credenciais do escopo.
    """
    creds = _current_creds.get()
    if creds:  # observability_session(api_key=...) vence o ambiente
        endpoint = _endpoint_configurado(creds.get("endpoint"))
        return _Reporter(creds["api_key"], endpoint) if endpoint else None
    flag = os.getenv("JANGADA_OBSERVABILITY", "").strip().lower()
    token = os.getenv("JANGADA_OBSERVABILITY_API_KEY") or os.getenv("JANGADA_OBSERVABILITY_TOKEN")
    if flag not in _TRUTHY or not token:
        return None
    endpoint = _endpoint_configurado()
    if endpoint is None:
        return None
    return _Reporter(token, endpoint)


def feedback(
    trace_id: str,
    value: float,
    *,
    name: str = "thumbs",
    comment: str | None = None,
    timeout: float = 5.0,
    api_key: str | None = None,
    endpoint: str | None = None,
) -> bool:
    """Envia feedback de produção para um trace. Best-effort (nunca levanta).

    Use o id do trace no SDK — o devolvido por ``observability_session`` (ou o id
    do lote). 👍/👎 em escala numérica: ``value=1`` (positivo) / ``value=-1`` ou
    ``0`` (negativo). Usa `api_key`/`endpoint` se passados; senão as credenciais
    do ``observability_session`` ativo; senão ``JANGADA_OBSERVABILITY_API_KEY``.
    Devolve ``True`` se enviou, ``False`` se faltou chave/deu erro de rede (não
    derruba a app). Em multi-tenant, passe a chave do tenant dono do trace.

        with observability_session() as tid:
            resp = llm.complete("...")
        # mais tarde, quando o usuário avaliar:
        feedback(tid, 1, comment="resolveu meu problema")
    """
    creds = _current_creds.get() or {}
    if api_key:
        creds = {"api_key": api_key, **({"endpoint": endpoint} if endpoint else {})}
    token = (
        creds.get("api_key")
        or os.getenv("JANGADA_OBSERVABILITY_API_KEY")
        or os.getenv("JANGADA_OBSERVABILITY_TOKEN")
    )
    if not token:
        return False
    url = _endpoint_configurado(creds.get("endpoint"))
    if url is None:
        return False
    payload: dict[str, Any] = {"traceId": trace_id, "name": name, "value": float(value)}
    if comment:
        payload["comment"] = comment
    req = urllib.request.Request(
        f"{url}/v1/feedback",
        data=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json", "x-api-key": token},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
        return True
    except Exception as e:  # best-effort
        _log.debug("[jangada.observability] falha ao enviar feedback: %s", type(e).__name__)
        return False


def _truncate(value: Any, limit: int = OUTPUT_MAX_CHARS) -> Any:
    """Corta textos grandes; estruturas grandes viram um resumo (nunca MBs no POST)."""
    if value is None:
        return None
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…(truncado)"
    try:
        raw = json.dumps(value, default=str, ensure_ascii=False)
    except Exception:
        raw = str(value)
        return raw if len(raw) <= limit else raw[:limit] + "…(truncado)"
    if len(raw) <= limit:
        return value
    return {"truncated": True, "preview": raw[:limit] + "…(truncado)", "chars": len(raw)}


def _inicio(started_at: Any, latency_ms: int | None) -> datetime:
    """Início real da chamada: `started_at` (epoch s ou datetime) se vier; senão
    deriva de agora − latência."""
    if isinstance(started_at, datetime):
        return started_at if started_at.tzinfo else started_at.replace(tzinfo=timezone.utc)
    if isinstance(started_at, (int, float)) and started_at > 0:
        return datetime.fromtimestamp(float(started_at), tz=timezone.utc)
    now = datetime.now(timezone.utc)
    return now - timedelta(milliseconds=latency_ms) if latency_ms else now


def _int_tokens(v: Any) -> int | None:
    try:
        n = int(v)
    except (TypeError, ValueError):
        return None
    return n if n >= 0 else None


def _server_tool_requests(v: Any) -> dict[str, int] | None:
    """`{tool: n}` só com contagens inteiras positivas; None se não sobrar nada."""
    if not isinstance(v, dict):
        return None
    out: dict[str, int] = {}
    for k, n in v.items():
        n = _int_tokens(n)
        if n:
            out[str(k)[:64]] = n
    return out or None


def _norm_caps(capabilities: list[str] | None) -> list[str]:
    caps: list[str] = []
    for c in capabilities or []:
        c = str(c).strip().lower()[:40]
        if c and c not in caps:
            caps.append(c)
    return caps[:20]


def _build_observation(
    completion: Completion,
    latency_ms: int | None,
    capabilities: list[str] | None,
    name: str | None,
    input: Any = None,
    output: Any = None,
    started_at: Any = None,
) -> dict[str, Any]:
    """Monta o dict de uma observation a partir do Completion (campos não-nulos)."""
    usage = completion.usage or {}
    inicio = _inicio(started_at, latency_ms)

    tool_calls = completion.tool_calls or []
    tools = (
        [{"id": tc.id, "name": tc.name, "args": tc.args} for tc in tool_calls] or None
    )

    # capacidades: normaliza (minúsculas/dedupe) e deriva "tools" das tool calls
    # e "cache" de um hit de cache (Completion.cached).
    caps = _norm_caps(capabilities)
    if tool_calls and "tools" not in caps:
        caps.append("tools")
    if getattr(completion, "cached", False) and "cache" not in caps:
        caps.append("cache")

    # status: resposta truncada (finish_reason "length") vira INCOMPLETE; o resto
    # é OK. Erros viram observation com status ERROR via `auto_report_error`.
    finish = completion.finish_reason
    status = "INCOMPLETE" if finish == "length" else "OK"

    obs: dict[str, Any] = {
        "provider": completion.provider,
        "model": completion.model,
        "name": name,
        "input": _truncate(input),
        "output": _truncate(completion.text if output is None else output),
        "promptTokens": _int_tokens(usage.get("input_tokens")),
        "completionTokens": _int_tokens(usage.get("output_tokens")),
        # detalhamento para o servidor recalcular o custo com o catálogo atual:
        # reasoning é subconjunto de completionTokens; cache, de promptTokens.
        "reasoningTokens": _int_tokens(usage.get("reasoning_tokens")),
        "cacheReadTokens": _int_tokens(usage.get("cache_read_tokens")),
        "cacheWriteTokens": _int_tokens(usage.get("cache_write_tokens")),
        "serverToolRequests": _server_tool_requests(usage.get("server_tool_requests")),
        "usageSource": usage.get("source"),
        "usageEstimated": usage.get("estimated"),
        "costUsd": completion.cost if (completion.cost or 0) >= 0 else None,
        "latencyMs": latency_ms if (latency_ms or 0) >= 0 else None,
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


# Fila de envio. Antes era uma thread por chamada (rajada de 5 mil chamadas com o
# endpoint lento = 5 mil threads). Agora: fila LIMITADA + poucas threads daemon
# (criadas sob demanda, até MAX_WORKERS). Fila cheia → descarta e conta. Um
# handler `atexit` (roda ANTES de os daemons serem mortos) espera a fila esvaziar,
# com prazo total para não travar o encerramento.
QUEUE_MAXSIZE = 1000
MAX_WORKERS = 4

# Prazo total (segundos) que o encerramento espera pelos envios pendentes.
FLUSH_TIMEOUT = 5.0

_queue: "queue.Queue[tuple[Any, dict[str, Any]]]" = queue.Queue(maxsize=QUEUE_MAXSIZE)
_state_lock = threading.Condition()
_workers = 0        # threads vivas
_busy = 0           # threads no meio de um envio
_pending = 0        # itens enfileirados ainda não concluídos (fila + em voo)
_dropped = 0        # eventos descartados por fila cheia
_atexit_registered = False


def dropped_count() -> int:
    """Quantos eventos de observabilidade foram descartados por fila cheia."""
    return _dropped


def _worker() -> None:
    global _workers, _busy, _pending
    while True:
        try:
            client, payload = _queue.get(timeout=30.0)
        except queue.Empty:
            with _state_lock:
                if _queue.empty():  # ocioso: encerra (recria sob demanda)
                    _workers -= 1
                    _state_lock.notify_all()
                    return
            continue
        with _state_lock:
            _busy += 1
        try:
            client.send(payload)
        except Exception as e:  # best-effort: nunca derruba nada
            _log.debug("[jangada.observability] falha ao enviar trace: %s: %s",
                       type(e).__name__, str(e)[:200])
        finally:
            with _state_lock:
                _busy -= 1
                _pending -= 1
                _state_lock.notify_all()
            _queue.task_done()


def _enqueue(client: Any, payload: dict[str, Any]) -> bool:
    """Põe o envio na fila (não bloqueia). Devolve False se descartou."""
    global _workers, _pending, _dropped, _atexit_registered
    with _state_lock:
        try:
            _queue.put_nowait((client, payload))
        except queue.Full:
            _dropped += 1
            if _dropped == 1 or _dropped % 100 == 0:
                _log.warning("[jangada.observability] fila cheia: %d evento(s) descartado(s)", _dropped)
            return False
        _pending += 1
        if not _atexit_registered:
            atexit.register(flush)
            _atexit_registered = True
        livres = _workers - _busy
        precisa = _workers < MAX_WORKERS and (livres <= 0 or _queue.qsize() > livres)
        if precisa:
            _workers += 1
    if precisa:
        threading.Thread(target=_worker, name="jangada-obs", daemon=True).start()
    return True


def flush(timeout: float | None = None) -> None:
    """Espera os envios de trace pendentes terminarem (best-effort, com prazo total).

    Registrado automaticamente via `atexit`, então normalmente você não precisa
    chamar — serve para garantir que o ÚLTIMO trace não se perca quando o processo
    encerra logo depois da última chamada de LLM. Chame manualmente se quiser
    esperar num ponto específico (ex.: antes de um `sys.exit` abrupto). Nunca
    levanta; ao esgotar o prazo, desiste dos envios restantes.
    """
    deadline = time.monotonic() + (FLUSH_TIMEOUT if timeout is None else timeout)
    with _state_lock:
        while _pending > 0:
            restante = deadline - time.monotonic()
            if restante <= 0:
                break
            _state_lock.wait(restante)


def _trace_payload(name: str | None, inicio: datetime) -> dict[str, Any]:
    group = _current_group.get()
    trace: dict[str, Any] = {
        "id": group["id"] if group else str(uuid.uuid4()),
        "startedAt": inicio.isoformat(),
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
    return trace


def auto_report(
    completion: Completion | None,
    *,
    latency_ms: int | None = None,
    capabilities: list[str] | None = None,
    name: str | None = None,
    input: Any = None,
    output: Any = None,
    started_at: Any = None,
) -> None:
    """Envia (em background) um trace com a observation desta chamada.

    Não faz nada se o modo automático estiver desligado. Se houver um
    `observability_session` ativo, a observation entra no lote daquele escopo
    (mesmo trace id); senão, vira um trace próprio — nomeado pelo script de
    entrada (ex.: `02_multi`) e, na falta dele, pelo método (`complete`/`parse`/…),
    para nunca aparecer "(sem nome)" no dashboard. `started_at` (epoch em segundos,
    ex. `time.time()` antes da chamada, ou `datetime`) marca o início real; sem ele,
    o início é estimado como agora − `latency_ms`. Nunca bloqueia nem propaga erro —
    o envio entra numa fila consumida em background (ver `flush`).
    """
    client = auto_observability()
    if client is None or completion is None:
        return
    try:
        obs = _build_observation(
            completion, latency_ms, capabilities, name, input, output, started_at
        )
        payload = {"trace": _trace_payload(name, _inicio(started_at, latency_ms)),
                   "observations": [obs]}
    except Exception as e:  # nunca derruba a chamada do usuário
        _log.debug("[jangada.observability] falha ao montar trace: %s", type(e).__name__)
        return
    _enqueue(client, payload)


def auto_report_error(
    error: BaseException | str,
    *,
    provider: str | None = None,
    model: str | None = None,
    latency_ms: int | None = None,
    capabilities: list[str] | None = None,
    name: str | None = None,
    input: Any = None,
    started_at: Any = None,
) -> None:
    """Envia (em background) uma observation com `status="ERROR"` para uma chamada
    que FALHOU (depois de esgotar retry/fallback). Mesmo agrupamento/nomeação de
    `auto_report`. O texto do erro vai no campo `error` (tipo + mensagem, truncado);
    nunca inclui a chave de API do provider. No-op com a observabilidade desligada;
    nunca levanta.
    """
    client = auto_observability()
    if client is None:
        return
    try:
        if isinstance(error, BaseException):
            texto = f"{type(error).__name__}: {error}"
            provider = provider or getattr(error, "provider", None)
        else:
            texto = str(error)
        inicio = _inicio(started_at, latency_ms)
        obs: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "name": name,
            "input": _truncate(input),
            "latencyMs": latency_ms if (latency_ms or 0) >= 0 else None,
            "status": "ERROR",
            "error": _truncate(texto, 4000),
            "startedAt": inicio.isoformat(),
            "capabilities": _norm_caps(capabilities) or None,
        }
        prompt = _current_prompt.get()
        if prompt:
            obs["promptName"] = prompt["name"]
            obs["promptVersion"] = prompt["version"]
        obs = {k: v for k, v in obs.items() if v is not None}
        payload = {"trace": _trace_payload(name, inicio), "observations": [obs]}
    except Exception as e:
        _log.debug("[jangada.observability] falha ao montar trace de erro: %s", type(e).__name__)
        return
    _enqueue(client, payload)
