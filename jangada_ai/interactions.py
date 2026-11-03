"""Interactions API e agentes gerenciados do Gemini (Deep Research, Antigravity).

Camada fina e **específica do Gemini** sobre `client.interactions` do SDK
`google-genai` (>= 2.3). A Interactions API é stateful no servidor: cada chamada
devolve um `id`, e a próxima continua a conversa com `previous_interaction_id`
(sem reenviar o histórico). É também o único caminho para os **agentes
gerenciados** (`agent="deep-research-preview-04-2026"`, `"antigravity-…"`), que
rodam em background por minutos.

    from jangada_ai import GeminiInteractions, web_search

    gi = GeminiInteractions(model="gemini-3.8-flash")
    r = gi.create("Quem ganhou a Copa de 2002?", tools=[{"type": "google_search"}])
    print(r.text, r.citations)

    # function calling com execução local (loop automático)
    def clima(cidade: str) -> str: ...
    r = gi.run("Como está o tempo em Recife?", tools=[clima])

    # Deep Research (background + polling)
    rel = gi.deep_research("Panorama do mercado de LLMs no Brasil em 2026")
    print(rel.text)

Tipos na fronteira: `InteractionResult` (texto, steps normalizados em dict,
citações, function calls pendentes, usage no contrato da lib, custo) e
`InteractionEvent` (stream). Objetos nativos do SDK ficam em `.raw`.

Imports do SDK são preguiçosos: `import jangada_ai` não carrega `google.genai`.
Todo erro do SDK passa por `errors.classify(e, "gemini")`.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Iterator

from .errors import APITimeoutError, OutputValidationError, UnsupportedError, classify
from .tools import Tool, coerce_args, to_tool

__all__ = [
    "GeminiInteractions",
    "InteractionResult",
    "InteractionEvent",
    "InteractionFunctionCall",
    "DEEP_RESEARCH_AGENT",
]

_log = logging.getLogger("jangada_ai")

_PROVIDER = "gemini"
DEEP_RESEARCH_AGENT = "deep-research-preview-04-2026"
#: estados em que a interação ainda está rodando (background/agentes).
PENDING_STATUSES = frozenset({"queued", "in_progress"})
#: estados finais — `wait` para neles.
TERMINAL_STATUSES = frozenset(
    {"completed", "failed", "cancelled", "incomplete", "budget_exceeded", "requires_action"}
)


# --------------------------------------------------------------------------- #
# tipos na fronteira
# --------------------------------------------------------------------------- #
@dataclass
class InteractionFunctionCall:
    """Pedido de função do modelo (step `function_call`)."""

    id: str
    name: str
    args: dict[str, Any]

    def result(self, output: Any, *, is_error: bool = False) -> dict[str, Any]:
        """Monta o input `function_result` para responder a esta chamada."""
        text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, default=str)
        out: dict[str, Any] = {
            "type": "function_result",
            "name": self.name,
            "call_id": self.id,
            # texto simples: a lista de partes conta como resposta "multimodal",
            # que o gemini-2.5-flash recusa (400 "Multimodal function responses...")
            "result": text,
        }
        if is_error:
            out["is_error"] = True
        return out


@dataclass
class InteractionResult:
    """Resultado normalizado de uma interação."""

    id: str | None
    status: str | None
    text: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    function_calls: list[InteractionFunctionCall] = field(default_factory=list)
    usage: dict[str, Any] | None = None
    cost: float | None = None
    model: str | None = None
    agent: str | None = None
    errors: list[dict[str, Any]] = field(default_factory=list)
    parsed: Any = None
    raw: Any = None
    # preenchidos pelo loop `run`/`arun`
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    iterations: int = 0
    stopped_by_limit: bool = False
    usage_total: dict[str, Any] | None = None
    cost_total: float | None = None
    cost_complete: bool = True

    @property
    def done(self) -> bool:
        """True quando a interação não está mais rodando."""
        return (self.status or "") not in PENDING_STATUSES

    @property
    def requires_action(self) -> bool:
        """True quando o modelo espera resultados de função."""
        return self.status == "requires_action" or bool(self.function_calls)

    def raise_for_status(self) -> "InteractionResult":
        """Levanta `ProviderError` se a interação terminou em falha/cancelamento."""
        from .errors import ProviderError

        if self.status in ("failed", "cancelled", "budget_exceeded"):
            detalhe = "; ".join(e.get("message") or str(e) for e in self.errors) or "sem detalhe"
            raise ProviderError(
                f"[{_PROVIDER}] interação {self.id} terminou com status {self.status}: {detalhe}",
                provider=_PROVIDER,
            )
        return self


@dataclass
class InteractionEvent:
    """Evento normalizado do stream (SSE) de uma interação.

    `type`: `created` | `status` | `step_start` | `text` | `thought` | `delta` |
    `step_stop` | `completed` | `error`. Em `text`/`thought`, `text` traz o
    pedaço. Em `completed`, `result` traz o `InteractionResult` final.
    """

    type: str
    text: str | None = None
    status: str | None = None
    index: int | None = None
    step: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    interaction_id: str | None = None
    event_id: str | None = None
    result: InteractionResult | None = None
    raw: Any = None


# --------------------------------------------------------------------------- #
# helpers de normalização (sem SDK)
# --------------------------------------------------------------------------- #
def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _dump(obj: Any) -> Any:
    """Objeto do SDK (pydantic) → estruturas Python puras."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _dump(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_dump(v) for v in obj]
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        try:
            return dump(mode="json", by_alias=True, exclude_none=True)
        except Exception:  # pragma: no cover - fallback defensivo
            return dump()
    if hasattr(obj, "__dict__"):
        return {k: _dump(v) for k, v in vars(obj).items() if not k.startswith("_")}
    return obj


def _step_type(step: Any) -> str | None:
    t = _get(step, "type")
    return str(t) if t is not None else None


def _text_from_steps(steps: list[Any]) -> str:
    """Texto final = sequência de textos do(s) último(s) `model_output` (espelha
    `Interaction.output_text` do SDK, que não vem nos eventos de stream)."""
    parts: list[str] = []
    collecting = False
    for step in reversed(steps or []):
        st = _step_type(step)
        if st == "user_input":
            break
        if st != "model_output":
            if collecting:
                break
            continue
        stop = False
        for item in reversed(_get(step, "content") or []):
            if _get(item, "type") == "text":
                collecting = True
                parts.append(_get(item, "text") or "")
            elif collecting:
                stop = True
                break
        if stop:
            break
    return "".join(reversed(parts))


def _citations(steps: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    vistos: set[tuple] = set()
    for step in steps or []:
        if _step_type(step) != "model_output":
            continue
        for item in _get(step, "content") or []:
            for ann in _get(item, "annotations") or []:
                kind = _get(ann, "type")
                if kind == "url_citation":
                    c = {"type": "url", "url": _get(ann, "url"), "title": _get(ann, "title")}
                elif kind == "file_citation":
                    c = {
                        "type": "file",
                        "url": _get(ann, "document_uri"),
                        "title": _get(ann, "file_name"),
                        "page": _get(ann, "page_number"),
                    }
                elif kind == "place_citation":
                    c = {
                        "type": "place",
                        "url": _get(ann, "url"),
                        "title": _get(ann, "name"),
                        "place_id": _get(ann, "place_id"),
                    }
                else:
                    continue
                c["start"] = _get(ann, "start_index")
                c["end"] = _get(ann, "end_index")
                chave = (c["type"], c["url"], c["title"], c["start"], c["end"])
                if chave not in vistos:
                    vistos.add(chave)
                    out.append(c)
    return out


def _pending_function_calls(steps: list[Any]) -> list[InteractionFunctionCall]:
    """function_call steps ainda sem function_result correspondente."""
    respondidos = {
        _get(s, "call_id") for s in steps or [] if _step_type(s) == "function_result"
    }
    calls = []
    for s in steps or []:
        if _step_type(s) != "function_call":
            continue
        cid = _get(s, "id")
        if cid in respondidos:
            continue
        args = _get(s, "arguments") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                _log.debug("interactions: argumentos de função não são JSON: %r", args)
                args = {}
        calls.append(InteractionFunctionCall(id=str(cid), name=str(_get(s, "name")), args=dict(args)))
    return calls


def _normalize_usage(u: Any) -> dict[str, Any] | None:
    """Usage da Interactions API → contrato da lib.

    `input_tokens` inclui os tokens de resultado de tool (cobrados como input);
    `output_tokens` inclui os de raciocínio (`reasoning_tokens` é só informativo);
    `cache_read_tokens` é subconjunto do input."""
    if u is None:
        return None
    inp = int(_get(u, "total_input_tokens") or 0)
    tool_use = int(_get(u, "total_tool_use_tokens") or 0)
    out = int(_get(u, "total_output_tokens") or 0)
    thought = int(_get(u, "total_thought_tokens") or 0)
    cached = int(_get(u, "total_cached_tokens") or 0)
    usage: dict[str, Any] = {
        "input_tokens": inp + tool_use,
        "output_tokens": out + thought,
    }
    if thought:
        usage["reasoning_tokens"] = thought
    if cached:
        usage["cache_read_tokens"] = cached
    if tool_use:
        usage["tool_use_tokens"] = tool_use
    requests: dict[str, int] = {}
    for g in _get(u, "grounding_tool_count") or []:
        kind, n = _get(g, "type"), _get(g, "count")
        if kind and n:
            requests[str(kind)] = requests.get(str(kind), 0) + int(n)
    if requests:
        usage["server_tool_requests"] = requests
    total = _get(u, "total_tokens")
    if total is not None:
        usage["total_tokens"] = int(total)
    return usage


def _merge_usage(total: dict[str, Any], u: dict[str, Any] | None) -> None:
    for k, v in (u or {}).items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            total[k] = total.get(k, 0) + v
        elif isinstance(v, dict):
            sub = total.setdefault(k, {})
            for kk, vv in v.items():
                sub[kk] = sub.get(kk, 0) + vv


def _compute_cost(model: str | None, usage: dict[str, Any] | None) -> float | None:
    if not model or not usage:
        return None
    try:
        from .pricing import compute_cost

        return compute_cost(model, usage)
    except Exception:  # custo nunca derruba a chamada
        _log.debug("interactions: falha ao calcular custo", exc_info=True)
        return None


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #
def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    try:
        from .providers.gemini import GeminiProvider

        return GeminiProvider._clean_schema(schema)
    except Exception:  # pragma: no cover
        return schema


# nome canônico → type da Interactions API
_NATIVE_TYPES = {
    "web_search": "google_search",
    "google_search": "google_search",
    "url_context": "url_context",
    "web_fetch": "url_context",
    "code_execution": "code_execution",
    "file_search": "file_search",
    "google_maps": "google_maps",
    "maps": "google_maps",
    "mcp_server": "mcp_server",
    "computer_use": "computer_use",
    "retrieval": "retrieval",
}
# opções aceitas por type (as demais são descartadas com log de debug)
_NATIVE_OPTS: dict[str, dict[str, str]] = {
    "google_search": {"search_types": "search_types"},
    "url_context": {},
    "code_execution": {},
    "file_search": {
        "file_search_store_names": "file_search_store_names",
        "stores": "file_search_store_names",
        "store_names": "file_search_store_names",
        "top_k": "top_k",
        "metadata_filter": "metadata_filter",
        "filter": "metadata_filter",
    },
    "google_maps": {
        "latitude": "latitude",
        "longitude": "longitude",
        "lat": "latitude",
        "lng": "longitude",
        "enable_widget": "enable_widget",
    },
    "mcp_server": {"url": "url", "name": "name", "headers": "headers", "allowed_tools": "allowed_tools"},
    "computer_use": {
        "environment": "environment",
        "excluded_predefined_functions": "excluded_predefined_functions",
    },
    "retrieval": {},
}


def native_to_interactions(kind: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Converte uma tool nativa canônica (`web_search`, `url_context`, ...) no
    dict da Interactions API. Levanta `UnsupportedError` para tipo desconhecido."""
    tipo = _NATIVE_TYPES.get(str(kind).lower())
    if tipo is None:
        raise UnsupportedError(
            f"[{_PROVIDER}] tool nativa {kind!r} não existe na Interactions API. "
            f"Suportadas: {sorted(set(_NATIVE_TYPES))}.",
            provider=_PROVIDER,
        )
    out: dict[str, Any] = {"type": tipo}
    mapa = _NATIVE_OPTS.get(tipo, {})
    for k, v in (options or {}).items():
        if v is None:
            continue
        if tipo == "retrieval":
            out[k] = v
        elif k in mapa:
            out[mapa[k]] = v
        else:
            _log.debug("interactions: opção %r de %s não existe na Interactions API; ignorada", k, kind)
    if tipo == "file_search" and isinstance(out.get("file_search_store_names"), str):
        out["file_search_store_names"] = [out["file_search_store_names"]]
    return out


def _native_obj(t: Any) -> dict[str, Any] | None:
    """Tool nativa vinda de `jangada_ai.native_tools` (import tolerante: o módulo
    pode não existir). Aceita um `to_interactions()` explícito ou um objeto com
    `kind`/`type`/`name` + `options`/`config`/`params`."""
    conv = getattr(t, "to_interactions", None)
    if callable(conv):
        return conv()
    mod = type(t).__module__ or ""
    if not mod.startswith("jangada_ai.native_tools"):
        return None
    kind = getattr(t, "kind", None) or getattr(t, "type", None)
    if kind == "native":  # escape hatch `native_tool(provider, spec)`
        prov = str(getattr(t, "provider", "") or "").lower()
        if prov not in ("gemini", "vertex", "gemini_interactions", "interactions"):
            raise UnsupportedError(
                f"[{_PROVIDER}] native_tool({prov!r}, ...) não vale na Interactions API do Gemini.",
                provider=_PROVIDER,
            )
        spec = getattr(t, "spec", None)
        return dict(spec) if isinstance(spec, dict) else _dump(spec)
    opts_for = getattr(t, "opts_for", None)
    if callable(opts_for):  # contrato do `NativeTool` (opções + overrides por provider)
        opts = {**opts_for("gemini"), **opts_for("gemini_interactions")}
        return native_to_interactions(str(kind), opts) if kind else None
    opts = getattr(t, "options", None) or getattr(t, "config", None) or getattr(t, "params", None)
    if opts is None:
        try:
            import dataclasses

            if dataclasses.is_dataclass(t):
                opts = {
                    f.name: getattr(t, f.name)
                    for f in dataclasses.fields(t)
                    if f.name not in ("kind", "type", "name")
                }
        except Exception:  # pragma: no cover
            opts = None
    if kind is None:
        return None
    return native_to_interactions(str(kind), dict(opts or {}))


def _prepare_tools(tools: Any) -> tuple[list[dict[str, Any]] | None, dict[str, Callable[..., Any]]]:
    """Normaliza `tools=` → (lista para a API, mapa nome→callable para execução local)."""
    if not tools:
        return None, {}
    api: list[dict[str, Any]] = []
    funcs: dict[str, Callable[..., Any]] = {}
    for t in tools:
        if isinstance(t, dict) and "type" in t:
            api.append(dict(t))  # dict nativo / function já no formato da API
            continue
        nat = _native_obj(t)
        if nat is not None:
            api.append(nat)
            continue
        tool: Tool = to_tool(t)
        api.append(
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": _clean_schema(tool.parameters),
            }
        )
        fn = tool.func if tool.func is not None else (t if callable(t) and not isinstance(t, type) else None)
        if fn is not None:
            funcs[tool.name] = fn
    return api, funcs


def _tool_choice(choice: Any) -> Any:
    if choice is None:
        return None
    if isinstance(choice, dict):
        return choice
    c = str(choice)
    if c in ("auto", "none", "validated"):
        return c
    if c in ("required", "any"):
        return "any"
    # nome de uma função específica
    return {"allowed_tools": {"mode": "any", "tools": [c]}}


def _response_format(fmt: Any) -> tuple[Any, Any]:
    """(payload, schema_pydantic_ou_None)."""
    if fmt is None:
        return None, None
    if isinstance(fmt, type) and hasattr(fmt, "model_json_schema"):
        return {"type": "text", "mime_type": "application/json", "schema": fmt.model_json_schema()}, fmt
    return fmt, None


def _build_result(
    interaction: Any, *, model: str | None, agent: str | None, schema: Any = None
) -> InteractionResult:
    steps_raw = _get(interaction, "steps") or []
    text = _get(interaction, "output_text")
    if not isinstance(text, str) or (not text and steps_raw):
        text = _text_from_steps(steps_raw) if steps_raw else (text or "")
    usage = _normalize_usage(_get(interaction, "usage"))
    model = _get(interaction, "model") or model
    agent = _get(interaction, "agent") or agent
    status = _get(interaction, "status")
    errors = [e if isinstance(e, dict) else _dump(e) for e in (_get(interaction, "errors") or [])]
    err = _get(interaction, "error")
    if err and not errors:
        errors = [err if isinstance(err, dict) else {"message": str(_get(err, "message") or err)}]
    res = InteractionResult(
        id=_get(interaction, "id"),
        status=str(status) if status is not None else None,
        text=text or "",
        steps=[_dump(s) for s in steps_raw],
        citations=_citations(steps_raw),
        function_calls=_pending_function_calls(steps_raw),
        usage=usage,
        cost=_compute_cost(str(model) if model and not agent else None, usage),
        model=str(model) if model else None,
        agent=str(agent) if agent else None,
        errors=errors,
        raw=interaction,
    )
    if schema is not None and res.text and res.status == "completed":
        try:
            res.parsed = schema.model_validate_json(res.text)
        except Exception as e:
            raise OutputValidationError(
                f"[{_PROVIDER}] saída da interação não casa com o schema: {e}",
                provider=_PROVIDER,
                original=e,
            ) from e
    return res


def _event(ev: Any, *, model: str | None, agent: str | None) -> InteractionEvent:
    et = str(_get(ev, "event_type") or "")
    eid = _get(ev, "event_id")
    if et == "interaction.created":
        it = _get(ev, "interaction")
        return InteractionEvent("created", status=_get(it, "status"), interaction_id=_get(it, "id"), event_id=eid, raw=ev)
    if et == "interaction.status_update":
        return InteractionEvent(
            "status", status=_get(ev, "status"), interaction_id=_get(ev, "interaction_id"), event_id=eid, raw=ev
        )
    if et == "step.start":
        step = _get(ev, "step")
        return InteractionEvent("step_start", index=_get(ev, "index"), step=_dump(step), event_id=eid, raw=ev)
    if et == "step.delta":
        delta = _get(ev, "delta")
        dt = _get(delta, "type")
        if dt == "text":
            return InteractionEvent("text", text=_get(delta, "text") or "", index=_get(ev, "index"), event_id=eid, raw=ev)
        if dt == "thought_summary":
            content = _get(delta, "content")
            return InteractionEvent(
                "thought", text=_get(content, "text") or "", index=_get(ev, "index"), event_id=eid, raw=ev
            )
        return InteractionEvent("delta", index=_get(ev, "index"), step=_dump(delta), event_id=eid, raw=ev)
    if et == "step.stop":
        return InteractionEvent(
            "step_stop",
            index=_get(ev, "index"),
            usage=_normalize_usage(_get(ev, "usage") or _get(ev, "step_usage")),
            event_id=eid,
            raw=ev,
        )
    if et == "interaction.completed":
        it = _get(ev, "interaction")
        res = _build_result(it, model=model, agent=agent)
        return InteractionEvent(
            "completed", status=res.status, interaction_id=res.id, usage=res.usage, result=res, event_id=eid, raw=ev
        )
    if et == "error":
        err = _get(ev, "error")
        return InteractionEvent("error", text=_get(err, "message") or str(err), status=_get(err, "code"), event_id=eid, raw=ev)
    return InteractionEvent(et or "unknown", event_id=eid, raw=ev)


def _stream_error(ev: InteractionEvent):
    from .errors import ProviderError

    return ProviderError(f"[{_PROVIDER}] erro no stream da interação: {ev.text}", provider=_PROVIDER)


# --------------------------------------------------------------------------- #
# cliente
# --------------------------------------------------------------------------- #
class GeminiInteractions:
    """Cliente da Interactions API / agentes gerenciados do Gemini.

    `model=` é o default de `create`; passe `agent=` por chamada para usar um
    agente gerenciado (os dois são mutuamente exclusivos). `vertexai=True` usa
    o `VertexProvider` (`project=`/`location=` em `client_kwargs`) — o suporte
    da Interactions API no Vertex depende da região/projeto (preview).
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        vertexai: bool = False,
        **client_kwargs: Any,
    ) -> None:
        from .providers.gemini import GeminiProvider, VertexProvider

        cls = VertexProvider if vertexai else GeminiProvider
        self.model = model
        self._provider = cls(model or "", api_key, **client_kwargs)

    # --- acesso ao SDK (preguiçoso) ---
    @staticmethod
    def _require(client: Any) -> Any:
        api = getattr(client, "interactions", None)
        if api is None:
            raise UnsupportedError(
                "a Interactions API exige google-genai>=2.3 — atualize com "
                '`pip install -U "google-genai>=2.3"`.'
            )
        return api

    @property
    def _api(self) -> Any:
        return self._require(self._provider.client)

    @property
    def _aapi(self) -> Any:
        return self._require(self._provider.aclient)

    def close(self) -> None:
        fn = getattr(self._provider, "close", None)
        if callable(fn):
            fn()

    async def aclose(self) -> None:
        fn = getattr(self._provider, "aclose", None)
        if callable(fn):
            await fn()

    # --- montagem do request ---
    def _body(
        self,
        input: Any,
        *,
        model: str | None,
        agent: str | None,
        agent_config: Any,
        tools: Any,
        system: str | None,
        previous_interaction_id: str | None,
        store: bool | None,
        background: bool,
        response_format: Any,
        tool_choice: Any,
        params: dict[str, Any],
        extra: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Callable[..., Any]], Any, str | None, str | None]:
        if model and agent:
            raise ValueError("Passe `model=` OU `agent=`, não os dois.")
        if not agent:
            model = model or self.model
            if not model:
                raise ValueError("Informe `model=` (no construtor ou na chamada) ou `agent=`.")
        body: dict[str, Any] = {"input": input}
        if agent:
            body["agent"] = agent
            if agent_config is not None:
                body["agent_config"] = agent_config
        else:
            body["model"] = model
        api_tools, funcs = _prepare_tools(tools)
        if api_tools:
            body["tools"] = api_tools
        if system:
            body["system_instruction"] = system
        if previous_interaction_id:
            body["previous_interaction_id"] = previous_interaction_id
        if background:
            body["background"] = True
            # a doc exige store=True para execução em background
            body["store"] = True if store is None else store
        elif store is not None:
            body["store"] = store
        fmt, schema = _response_format(response_format)
        if fmt is not None:
            body["response_format"] = fmt
        gen = dict(extra.pop("generation_config", None) or {})
        for k, v in params.items():
            if v is None:
                continue
            if k == "max_tokens":
                gen["max_output_tokens"] = v
            elif k == "stop":
                gen["stop_sequences"] = [v] if isinstance(v, str) else list(v)
            elif k in ("seed", "thinking_level", "thinking_summaries", "max_output_tokens", "stop_sequences"):
                gen[k] = v
            else:
                _log.debug("interactions: parâmetro %r não existe no generation_config da Interactions API; ignorado", k)
        tc = _tool_choice(tool_choice)
        if tc is not None:
            gen["tool_choice"] = tc
        if gen:
            body["generation_config"] = gen
        body.update(extra)
        return body, funcs, schema, (None if agent else model), agent

    # --- create ---
    def create(
        self,
        input: Any,
        *,
        model: str | None = None,
        agent: str | None = None,
        agent_config: Any = None,
        tools: Any = None,
        system: str | None = None,
        previous_interaction_id: str | None = None,
        store: bool | None = None,
        background: bool = False,
        response_format: Any = None,
        tool_choice: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        stop: Any = None,
        thinking_level: str | None = None,
        **extra: Any,
    ) -> InteractionResult:
        """Cria uma interação (ou dispara um agente). `response_format=Modelo`
        (Pydantic) pede JSON e preenche `result.parsed`. Params canônicos
        (`max_tokens`, `stop`, `seed`, `thinking_level`) vão no `generation_config`;
        `temperature` não existe na Interactions API e é ignorado (log debug)."""
        params = dict(temperature=temperature, max_tokens=max_tokens, seed=seed, stop=stop, thinking_level=thinking_level)
        body, _, schema, model, agent = self._body(
            input, model=model, agent=agent, agent_config=agent_config, tools=tools, system=system,
            previous_interaction_id=previous_interaction_id, store=store, background=background,
            response_format=response_format, tool_choice=tool_choice, params=params, extra=extra,
        )
        try:
            it = self._api.create(**body)
        except Exception as e:
            raise classify(e, _PROVIDER, request=True) from e
        return _build_result(it, model=model, agent=agent, schema=schema)

    async def acreate(
        self,
        input: Any,
        *,
        model: str | None = None,
        agent: str | None = None,
        agent_config: Any = None,
        tools: Any = None,
        system: str | None = None,
        previous_interaction_id: str | None = None,
        store: bool | None = None,
        background: bool = False,
        response_format: Any = None,
        tool_choice: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        stop: Any = None,
        thinking_level: str | None = None,
        **extra: Any,
    ) -> InteractionResult:
        """Versão async de `create`."""
        params = dict(temperature=temperature, max_tokens=max_tokens, seed=seed, stop=stop, thinking_level=thinking_level)
        body, _, schema, model, agent = self._body(
            input, model=model, agent=agent, agent_config=agent_config, tools=tools, system=system,
            previous_interaction_id=previous_interaction_id, store=store, background=background,
            response_format=response_format, tool_choice=tool_choice, params=params, extra=extra,
        )
        try:
            it = await self._aapi.create(**body)
        except Exception as e:
            raise classify(e, _PROVIDER, request=True) from e
        return _build_result(it, model=model, agent=agent, schema=schema)

    # --- stream ---
    def stream(self, input: Any, *, model: str | None = None, agent: str | None = None, **kw: Any) -> Iterator[InteractionEvent]:
        """Cria a interação com `stream=True` e produz `InteractionEvent`s. O
        último evento é `completed` (com `.result`). Erro no stream → `ProviderError`."""
        tools, system = kw.pop("tools", None), kw.pop("system", None)
        params = {k: kw.pop(k, None) for k in ("temperature", "max_tokens", "seed", "stop", "thinking_level")}
        body, _, _, model, agent = self._body(
            input, model=model, agent=agent, agent_config=kw.pop("agent_config", None), tools=tools,
            system=system, previous_interaction_id=kw.pop("previous_interaction_id", None),
            store=kw.pop("store", None), background=kw.pop("background", False),
            response_format=kw.pop("response_format", None), tool_choice=kw.pop("tool_choice", None),
            params=params, extra=kw,
        )
        body["stream"] = True
        try:
            st = self._api.create(**body)
        except Exception as e:
            raise classify(e, _PROVIDER, request=True) from e
        yield from self._iter_stream(st, model=model, agent=agent)

    async def astream(
        self, input: Any, *, model: str | None = None, agent: str | None = None, **kw: Any
    ) -> AsyncIterator[InteractionEvent]:
        """Versão async de `stream`."""
        tools, system = kw.pop("tools", None), kw.pop("system", None)
        params = {k: kw.pop(k, None) for k in ("temperature", "max_tokens", "seed", "stop", "thinking_level")}
        body, _, _, model, agent = self._body(
            input, model=model, agent=agent, agent_config=kw.pop("agent_config", None), tools=tools,
            system=system, previous_interaction_id=kw.pop("previous_interaction_id", None),
            store=kw.pop("store", None), background=kw.pop("background", False),
            response_format=kw.pop("response_format", None), tool_choice=kw.pop("tool_choice", None),
            params=params, extra=kw,
        )
        body["stream"] = True
        try:
            st = await self._aapi.create(**body)
        except Exception as e:
            raise classify(e, _PROVIDER, request=True) from e
        async for ev in self._aiter_stream(st, model=model, agent=agent):
            yield ev

    def resume_stream(self, interaction_id: str, *, last_event_id: str | None = None) -> Iterator[InteractionEvent]:
        """Retoma o stream de uma interação (ex.: Deep Research após queda de conexão)."""
        try:
            st = self._api.get(interaction_id, stream=True, last_event_id=last_event_id)
        except Exception as e:
            raise classify(e, _PROVIDER) from e
        yield from self._iter_stream(st, model=None, agent=None)

    async def aresume_stream(
        self, interaction_id: str, *, last_event_id: str | None = None
    ) -> AsyncIterator[InteractionEvent]:
        """Versão async de `resume_stream`."""
        try:
            st = await self._aapi.get(interaction_id, stream=True, last_event_id=last_event_id)
        except Exception as e:
            raise classify(e, _PROVIDER) from e
        async for ev in self._aiter_stream(st, model=None, agent=None):
            yield ev

    def _iter_stream(self, st: Any, *, model: str | None, agent: str | None) -> Iterator[InteractionEvent]:
        try:
            for raw in st:
                ev = _event(raw, model=model, agent=agent)
                yield ev
                if ev.type == "error":
                    raise _stream_error(ev)
        except Exception as e:
            raise classify(e, _PROVIDER) from e
        finally:
            close = getattr(st, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pragma: no cover
                    pass

    async def _aiter_stream(self, st: Any, *, model: str | None, agent: str | None) -> AsyncIterator[InteractionEvent]:
        try:
            async for raw in st:
                ev = _event(raw, model=model, agent=agent)
                yield ev
                if ev.type == "error":
                    raise _stream_error(ev)
        except Exception as e:
            raise classify(e, _PROVIDER) from e
        finally:
            close = getattr(st, "close", None)
            if callable(close):
                try:
                    r = close()
                    if inspect.isawaitable(r):
                        await r
                except Exception:  # pragma: no cover
                    pass

    # --- get / cancel / delete ---
    def get(self, interaction_id: str) -> InteractionResult:
        try:
            it = self._api.get(interaction_id)
        except Exception as e:
            raise classify(e, _PROVIDER) from e
        return _build_result(it, model=None, agent=None)

    async def aget(self, interaction_id: str) -> InteractionResult:
        try:
            it = await self._aapi.get(interaction_id)
        except Exception as e:
            raise classify(e, _PROVIDER) from e
        return _build_result(it, model=None, agent=None)

    def cancel(self, interaction_id: str) -> InteractionResult:
        try:
            it = self._api.cancel(interaction_id)
        except Exception as e:
            raise classify(e, _PROVIDER) from e
        return _build_result(it, model=None, agent=None)

    async def acancel(self, interaction_id: str) -> InteractionResult:
        try:
            it = await self._aapi.cancel(interaction_id)
        except Exception as e:
            raise classify(e, _PROVIDER) from e
        return _build_result(it, model=None, agent=None)

    def delete(self, interaction_id: str) -> None:
        try:
            self._api.delete(interaction_id)
        except Exception as e:
            raise classify(e, _PROVIDER) from e

    async def adelete(self, interaction_id: str) -> None:
        try:
            await self._aapi.delete(interaction_id)
        except Exception as e:
            raise classify(e, _PROVIDER) from e

    # --- wait (background / agentes) ---
    @staticmethod
    def _id_of(target: Any) -> str:
        return target.id if isinstance(target, InteractionResult) else str(target)

    def wait(
        self,
        target: InteractionResult | str,
        *,
        poll_interval: float = 10.0,
        timeout: float | None = None,
        on_update: Callable[[InteractionResult], Any] | None = None,
    ) -> InteractionResult:
        """Faz polling com `get` até sair de `queued`/`in_progress`. Estouro de
        `timeout` (segundos) → `APITimeoutError` (a interação segue rodando no servidor)."""
        if isinstance(target, InteractionResult) and target.done:
            return target
        iid = self._id_of(target)
        inicio = time.monotonic()
        while True:
            res = self.get(iid)
            if on_update is not None:
                on_update(res)
            if res.done:
                return res
            if timeout is not None and time.monotonic() - inicio + poll_interval > timeout:
                raise APITimeoutError(
                    f"[{_PROVIDER}] interação {iid} ainda em {res.status} após {timeout}s "
                    "(continua rodando no servidor; chame wait() de novo ou cancel()).",
                    provider=_PROVIDER,
                )
            time.sleep(poll_interval)

    async def await_(
        self,
        target: InteractionResult | str,
        *,
        poll_interval: float = 10.0,
        timeout: float | None = None,
        on_update: Callable[[InteractionResult], Any] | None = None,
    ) -> InteractionResult:
        """Versão async de `wait` (o nome `await` é palavra reservada)."""
        if isinstance(target, InteractionResult) and target.done:
            return target
        iid = self._id_of(target)
        inicio = time.monotonic()
        while True:
            res = await self.aget(iid)
            if on_update is not None:
                r = on_update(res)
                if inspect.isawaitable(r):
                    await r
            if res.done:
                return res
            if timeout is not None and time.monotonic() - inicio + poll_interval > timeout:
                raise APITimeoutError(
                    f"[{_PROVIDER}] interação {iid} ainda em {res.status} após {timeout}s "
                    "(continua rodando no servidor; chame await_() de novo ou acancel()).",
                    provider=_PROVIDER,
                )
            await asyncio.sleep(poll_interval)

    await_result = await_  # alias legível

    # --- loop de function calling ---
    @staticmethod
    def _exec_sync(fn: Callable[..., Any] | None, call: InteractionFunctionCall) -> tuple[Any, bool]:
        if fn is None:
            return f"função {call.name!r} não tem implementação local", True
        if inspect.iscoroutinefunction(fn):
            return f"função {call.name!r} é async — use arun()", True
        try:
            return fn(**coerce_args(fn, call.args)), False
        except Exception as e:  # erro da tool vira resultado de erro, não derruba o loop
            return f"{type(e).__name__}: {e}", True

    @staticmethod
    async def _exec_async(fn: Callable[..., Any] | None, call: InteractionFunctionCall) -> tuple[Any, bool]:
        if fn is None:
            return f"função {call.name!r} não tem implementação local", True
        try:
            args = coerce_args(fn, call.args)
            if inspect.iscoroutinefunction(fn):
                return await fn(**args), False
            return await asyncio.to_thread(fn, **args), False
        except Exception as e:
            return f"{type(e).__name__}: {e}", True

    @staticmethod
    def _finish(res: InteractionResult, trace, it, limit, usage_total, cost_total, complete) -> InteractionResult:
        res.tool_trace = trace
        res.iterations = it
        res.stopped_by_limit = limit
        res.usage_total = usage_total or None
        res.cost_total = cost_total
        res.cost_complete = complete
        return res

    def run(
        self,
        input: Any,
        *,
        tools: Any = None,
        max_iterations: int = 10,
        on_tool_call: Callable[[InteractionFunctionCall], Any] | None = None,
        on_tool_result: Callable[[InteractionFunctionCall, Any], Any] | None = None,
        poll_interval: float = 10.0,
        **create_kw: Any,
    ) -> InteractionResult:
        """Cria a interação e resolve as function calls localmente (encadeando
        com `previous_interaction_id`) até a resposta final ou `max_iterations`.
        `on_tool_call(call)` devolvendo `False` veta a execução."""
        _, funcs = _prepare_tools(tools)
        trace: list[dict[str, Any]] = []
        usage_total: dict[str, Any] = {}
        cost_total, complete = 0.0, True
        res = self.create(input, tools=tools, **create_kw)
        if not res.done:
            res = self.wait(res, poll_interval=poll_interval)
        it = 0
        while True:
            _merge_usage(usage_total, res.usage)
            if res.cost is None:
                complete = False
            cost_total += res.cost or 0.0
            if not res.function_calls or res.status in ("failed", "cancelled"):
                return self._finish(res, trace, it, False, usage_total, cost_total, complete)
            if it >= max_iterations:
                return self._finish(res, trace, it, True, usage_total, cost_total, complete)
            it += 1
            outs = []
            for call in res.function_calls:
                if on_tool_call is not None and on_tool_call(call) is False:
                    out, err = "chamada de função vetada por on_tool_call", True
                else:
                    out, err = self._exec_sync(funcs.get(call.name), call)
                if on_tool_result is not None:
                    on_tool_result(call, out)
                trace.append({"id": call.id, "name": call.name, "args": call.args, "result": out, "is_error": err})
                outs.append(call.result(out, is_error=err))
            kw = {k: v for k, v in create_kw.items() if k not in ("system", "previous_interaction_id")}
            res = self.create(outs, tools=tools, previous_interaction_id=res.id, **kw)
            if not res.done:
                res = self.wait(res, poll_interval=poll_interval)

    async def arun(
        self,
        input: Any,
        *,
        tools: Any = None,
        max_iterations: int = 10,
        on_tool_call: Callable[[InteractionFunctionCall], Any] | None = None,
        on_tool_result: Callable[[InteractionFunctionCall, Any], Any] | None = None,
        poll_interval: float = 10.0,
        **create_kw: Any,
    ) -> InteractionResult:
        """Versão async de `run` (tools async são aguardadas; sync rodam em thread)."""
        _, funcs = _prepare_tools(tools)
        trace: list[dict[str, Any]] = []
        usage_total: dict[str, Any] = {}
        cost_total, complete = 0.0, True
        res = await self.acreate(input, tools=tools, **create_kw)
        if not res.done:
            res = await self.await_(res, poll_interval=poll_interval)
        it = 0
        while True:
            _merge_usage(usage_total, res.usage)
            if res.cost is None:
                complete = False
            cost_total += res.cost or 0.0
            if not res.function_calls or res.status in ("failed", "cancelled"):
                return self._finish(res, trace, it, False, usage_total, cost_total, complete)
            if it >= max_iterations:
                return self._finish(res, trace, it, True, usage_total, cost_total, complete)
            it += 1
            outs = []
            for call in res.function_calls:
                veto = None
                if on_tool_call is not None:
                    veto = on_tool_call(call)
                    if inspect.isawaitable(veto):
                        veto = await veto
                if veto is False:
                    out, err = "chamada de função vetada por on_tool_call", True
                else:
                    out, err = await self._exec_async(funcs.get(call.name), call)
                if on_tool_result is not None:
                    r = on_tool_result(call, out)
                    if inspect.isawaitable(r):
                        await r
                trace.append({"id": call.id, "name": call.name, "args": call.args, "result": out, "is_error": err})
                outs.append(call.result(out, is_error=err))
            kw = {k: v for k, v in create_kw.items() if k not in ("system", "previous_interaction_id")}
            res = await self.acreate(outs, tools=tools, previous_interaction_id=res.id, **kw)
            if not res.done:
                res = await self.await_(res, poll_interval=poll_interval)

    # --- Deep Research ---
    def deep_research(
        self,
        prompt: Any,
        *,
        agent: str = DEEP_RESEARCH_AGENT,
        agent_config: Any = None,
        wait: bool = True,
        poll_interval: float = 10.0,
        timeout: float | None = None,
        on_update: Callable[[InteractionResult], Any] | None = None,
        **kw: Any,
    ) -> InteractionResult:
        """Dispara o agente Deep Research em background (`store=True`). Com
        `wait=True` (padrão) faz polling até terminar; senão devolve o resultado
        inicial (`status="in_progress"`) para você chamar `wait()` depois."""
        res = self.create(prompt, agent=agent, agent_config=agent_config, background=True, **kw)
        if wait:
            res = self.wait(res, poll_interval=poll_interval, timeout=timeout, on_update=on_update)
        return res

    async def adeep_research(
        self,
        prompt: Any,
        *,
        agent: str = DEEP_RESEARCH_AGENT,
        agent_config: Any = None,
        wait: bool = True,
        poll_interval: float = 10.0,
        timeout: float | None = None,
        on_update: Callable[[InteractionResult], Any] | None = None,
        **kw: Any,
    ) -> InteractionResult:
        """Versão async de `deep_research`."""
        res = await self.acreate(prompt, agent=agent, agent_config=agent_config, background=True, **kw)
        if wait:
            res = await self.await_(res, poll_interval=poll_interval, timeout=timeout, on_update=on_update)
        return res
