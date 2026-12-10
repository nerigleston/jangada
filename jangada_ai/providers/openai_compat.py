"""Providers que falam o dialeto ``chat.completions`` da OpenAI (OpenAI e Groq).

Diferenças tratadas por flag:
- OpenAI tem o helper ``chat.completions.parse(response_format=Modelo)``.
- Groq não tem ``.parse``; usa ``response_format={"type":"json_schema",...}``.
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

import json
import logging

from ..errors import (
    LLMError,
    OutputValidationError,
    ServerError,
    TruncatedError,
    UnsupportedError,
    classify,
)
from ..message import (
    AudioPart,
    Citation,
    Completion,
    EmbeddingResult,
    ImagePart,
    Message,
    ServerToolCall,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
    StreamEvent,
)
from ..profiles import apply_profile
from .base import Provider

_log = logging.getLogger("jangada_ai")

# Lote padrão de embeddings: a OpenAI aceita até 2048 inputs/req, mas também
# limita ~300 mil tokens por requisição — 256 mantém folga para chunks grandes.
_EMBED_BATCH = 256
_EMBED_MAX_BATCH = 2048


def _get(obj: Any, key: str) -> Any:
    """Lê `key` de objeto OU dict (providers compatíveis devolvem os dois shapes)."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def _int(v: Any) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _log_profile(avisos: list[str]) -> None:
    for a in avisos or ():
        _log.debug("profile: %s", a)


_OUTPUT_KEY = "openai_output"  # output items crus da Responses API (Message.metadata)
_CONTAINER_KEY = "openai_container"  # container do code_interpreter


def _dump(obj: Any) -> Any:
    if isinstance(obj, dict):
        return obj
    dump = getattr(obj, "model_dump", None)
    if dump is not None:
        return dump(mode="json", exclude_none=True)
    return {k: v for k, v in vars(obj).items() if v is not None} if hasattr(obj, "__dict__") else obj


def _ignora(provider: str, kind: str, opts: dict, chaves: tuple[str, ...]) -> None:
    """Opções que são só DICA (não restringem nada) e o provider não tem: loga e segue."""
    for k in chaves:
        if opts.get(k) is not None:
            _log.debug("%s: opção %r de %s ignorada (sem equivalente nativo)", provider, k, kind)


def _has_native(params) -> bool:
    from ..native_tools import NativeTool

    return any(isinstance(t, NativeTool) for t in params.get("tools") or [])


# Modelos que recusaram function tools no chat.completions e pediram a
# Responses API. Aprendido em runtime (a lista da OpenAI muda sem aviso);
# vale para o processo inteiro.
_TOOLS_VIA_RESPONSES: set[str] = set()


class _OpenAICompatible(Provider):
    sdk_module = "openai"
    sync_class = "OpenAI"
    async_class = "AsyncOpenAI"
    install_hint = 'pip install "jangada-ai[openai]"'
    supports_parse_helper = True  # OpenAI sim; Groq não
    # `strict` na definição da function tool (OpenAI, Azure, OpenRouter). Groq,
    # DeepSeek (só no endpoint beta) e OmniRoute descartam.
    supports_tool_strict = True
    # tools nativas: `native_tool(<provider>, spec)` entra cru na lista `tools` do
    # chat.completions (ex.: {"type": "browser_search"} no Groq). Tipos canônicos
    # ficam vazios aqui — cada subclasse declara os seus.
    native_tool_passthrough = True
    # True = tools nativas vão pela Responses API (OpenAI/Azure: é o único endpoint
    # com web_search/file_search/code_interpreter/image_generation/computer).
    native_via_responses = False
    # `stream_options={"include_usage": True}`: documentado na OpenAI/Azure e no
    # DeepSeek. Groq/OpenRouter ficam de fora (na dúvida, não arrisca um 400).
    supports_stream_usage = False
    # Último stream concluído: {"usage": {...}|None, "finish_reason": str|None}.
    # O stream só devolve texto; isto expõe usage/finish_reason a quem precisar.
    last_stream: dict[str, Any] | None = None

    # --- construção dos clientes ---
    def _import(self, class_name: str) -> Any:
        try:
            module = __import__(self.sdk_module, fromlist=[class_name])
            return getattr(module, class_name)
        except ImportError as exc:  # pragma: no cover
            raise ImportError(f"Instale: {self.install_hint}") from exc

    def _build_client(self) -> Any:
        return self._import(self.sync_class)(api_key=self._resolve_api_key(), **self.client_kwargs)

    def _build_async_client(self) -> Any:
        return self._import(self.async_class)(api_key=self._resolve_api_key(), **self.client_kwargs)

    # --- tradução de mensagens (com vision e tools) ---
    def _msgs(self, messages) -> list[dict[str, Any]]:
        """Traduz a lista de mensagens, expandindo resultados de ferramenta
        (OpenAI exige uma mensagem role='tool' por tool_call_id)."""
        out: list[dict[str, Any]] = []
        for m in messages:
            if isinstance(m.content, str):
                out.append({"role": m.role, "content": m.content})
                continue
            # mensagens de resultado de ferramenta viram N mensagens role='tool'
            if any(isinstance(p, ToolResultPart) for p in m.content):
                for p in m.content:
                    if isinstance(p, ToolResultPart):
                        out.append({"role": "tool", "tool_call_id": p.tool_call_id,
                                    "content": p.content})
                continue
            # assistant com tool calls (e texto opcional)
            tool_calls = [p for p in m.content if isinstance(p, ToolCallPart)]
            if tool_calls:
                texto = "".join(p.text for p in m.content if isinstance(p, TextPart))
                out.append({
                    "role": "assistant",
                    "content": texto or None,
                    "tool_calls": [
                        {"id": tc.id, "type": "function",
                         "function": {"name": tc.name, "arguments": json.dumps(tc.args, ensure_ascii=False)}}
                        for tc in tool_calls
                    ],
                })
                continue
            # conteúdo multimodal (texto + imagem)
            parts: list[dict[str, Any]] = []
            for p in m.content:
                if isinstance(p, TextPart):
                    parts.append({"type": "text", "text": p.text})
                elif isinstance(p, ImagePart):
                    parts.append({"type": "image_url", "image_url": {"url": p.data_uri}})
            out.append({"role": m.role, "content": parts})
        return out

    def _format_tools(self, tools) -> list[dict[str, Any]]:
        from ..tools import split_tools

        funcs, natives = split_tools(tools)
        out: list[dict[str, Any]] = [
            {"type": "function", "function": self._function_spec(t)} for t in funcs
        ]
        out.extend(self._chat_native_tool(nt) for nt in natives)
        return out

    def _chat_native_tool(self, nt: Any) -> Any:
        """Tool nativa no chat.completions. Base: só o passthrough cru
        (`native_tool(...)`); subclasses (Groq, OpenRouter...) traduzem os tipos
        canônicos que declaram em `native_tool_kinds`."""
        if nt.kind == "native":
            return nt.spec
        raise UnsupportedError(f"tool nativa '{nt.kind}' não suportada em '{self.name}'",
                               provider=self.name)

    def _use_responses(self, params) -> bool:
        return (
            bool(params.get("mcp_servers"))
            or (self.native_via_responses and _has_native(params))
            or (self.native_via_responses and bool(params.get("tools")) and self.model in _TOOLS_VIA_RESPONSES)
        )

    def _pede_responses(self, e: Exception, params) -> bool:
        """A API recusou function tools no chat.completions e mandou usar a
        Responses API (ex.: gpt-5.6-luna: "Function tools with reasoning_effort
        are not supported ... use /v1/responses"). Só vale para quem tem a
        Responses API (OpenAI/Azure) e quando há tools na chamada."""
        return (
            self.native_via_responses
            and bool(params.get("tools"))
            and "/v1/responses" in str(e)
        )

    def _lembra_responses(self) -> None:
        # Lembra o modelo: as próximas chamadas com tools já vão direto.
        _TOOLS_VIA_RESPONSES.add(self.model)
        _log.info("%s: %s exige a Responses API para function tools — usando dela em diante",
                  self.name, self.model)

    # canonical -> nativo. top_k não existe no chat.completions da OpenAI/Groq.
    # tools/tool_choice são extraídos aqui (não passam pelo _translate).
    def _translate(self, params) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k in ("top_k", "tools", "tool_choice", "parallel_tool_calls",
                                  "mcp_servers"):
                continue
            out[k] = v
        return out

    def _kwargs(self, messages, params) -> dict[str, Any]:
        native = self._translate(params)
        native, avisos = apply_profile(self.name, self.model, native, profile_model=getattr(self, "profile_model", None))
        _log_profile(avisos)
        kw: dict[str, Any] = {
            "model": self.model,
            "messages": self._msgs(messages),
            **native,
        }
        if params.get("tools"):
            kw["tools"] = self._format_tools(params["tools"])
            if params.get("tool_choice") is not None:
                tc = params["tool_choice"]
                kw["tool_choice"] = (
                    {"type": "function", "function": {"name": tc}}
                    if tc not in ("auto", "none", "required") else tc
                )
            if params.get("parallel_tool_calls") is not None:
                kw["parallel_tool_calls"] = params["parallel_tool_calls"]
        return kw

    @staticmethod
    def _usage(u: Any) -> dict[str, Any] | None:
        """Normaliza o usage do dialeto chat.completions.

        Contrato: `input_tokens` = TOTAL de input (cache incluso);
        `cache_read_tokens` ⊂ input; `reasoning_tokens` ⊂ output."""
        if not u:
            return None
        usage: dict[str, Any] = {
            "input_tokens": _get(u, "prompt_tokens"),
            "output_tokens": _get(u, "completion_tokens"),
        }
        cached = _int(_get(_get(u, "prompt_tokens_details"), "cached_tokens"))
        if cached is None:  # DeepSeek
            cached = _int(_get(u, "prompt_cache_hit_tokens"))
        if cached:
            usage["cache_read_tokens"] = cached
        reasoning = _int(_get(_get(u, "completion_tokens_details"), "reasoning_tokens"))
        if reasoning:
            usage["reasoning_tokens"] = reasoning
        return usage

    @staticmethod
    def _tool_call(tc: Any) -> ToolCall:
        """Converte um tool_call nativo. Args com JSON inválido NÃO viram `{}` em
        silêncio: o bruto fica em `metadata` para o chamador decidir."""
        fn = _get(tc, "function")
        raw = _get(fn, "arguments")
        meta: dict[str, Any] = {}
        if isinstance(raw, dict):
            args = raw
        else:
            try:
                args = json.loads(raw or "{}")
                if not isinstance(args, dict):
                    raise TypeError("arguments não é um objeto JSON")
            except (json.JSONDecodeError, TypeError) as exc:
                _log.debug("tool_call %r com arguments inválido: %r (%s)",
                           _get(fn, "name"), raw, exc)
                args = {}
                meta = {"raw_arguments": raw, "args_error": True}
        return ToolCall(id=_get(tc, "id"), name=_get(fn, "name"), args=args, metadata=meta)

    def _completion(self, resp, parsed=None) -> Completion:
        try:
            return self._build_completion(resp, parsed)
        except LLMError:
            raise
        except Exception as e:  # shape inesperado nunca escapa cru
            raise classify(e, self.name) from e

    def _build_completion(self, resp, parsed=None) -> Completion:
        choices = getattr(resp, "choices", None)
        if not choices or getattr(choices[0], "message", None) is None:
            # Gateways (ex.: OpenRouter) às vezes devolvem erro com HTTP 200.
            err = getattr(resp, "error", None)
            detalhe = f": {_get(err, 'message') or err}" if err else ""
            raise ServerError(
                f"[{self.name}] resposta sem choices/mensagem{detalhe}",
                provider=self.name,
            )
        choice = choices[0]
        msg = choice.message
        usage = self._usage(getattr(resp, "usage", None))
        tool_calls = [self._tool_call(tc) for tc in getattr(msg, "tool_calls", None) or []]
        texto = msg.content or ""
        citations, server_calls, meta, reqs = self._chat_native_outputs(msg, texto)
        if reqs and usage is not None:
            usage["server_tool_requests"] = reqs
        return Completion(
            text=texto,
            model=self.model,
            provider=self.name,
            raw=resp,
            usage=usage,
            parsed=parsed,
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None),  # "stop"/"length"/...
            citations=citations,
            server_tool_calls=server_calls,
            metadata=meta,
        )

    def _chat_native_outputs(self, msg: Any, texto: str):
        """Saídas de busca nativa no chat.completions -> (citations, server_tool_calls,
        metadata, server_tool_requests). Base: `message.annotations` do tipo
        `url_citation` (OpenAI search models, OpenRouter plugin web). Subclasses
        (Groq: `executed_tools`) estendem."""
        citations: list[Citation] = []
        for a in _get(msg, "annotations") or []:
            if _get(a, "type") != "url_citation":
                continue
            uc = _get(a, "url_citation") or a
            ini, fim = _int(_get(uc, "start_index")), _int(_get(uc, "end_index"))
            citations.append(Citation(
                url=_get(uc, "url"), title=_get(uc, "title"),
                cited_text=_get(uc, "content") or (
                    texto[ini:fim] if ini is not None and fim is not None else None),
                start=ini, end=fim, source="web"))
        return citations, [], {}, {}

    def _function_spec(self, t: Any) -> dict[str, Any]:
        """`{name, description, parameters[, strict]}` de uma function tool.

        `Tool.strict=True` vira `strict: true` com o schema no formato strict
        (additionalProperties false e todas as propriedades em `required`).
        Provider sem o campo (`supports_tool_strict=False`) descarta."""
        from ..tools import description_with_examples

        spec: dict[str, Any] = {"name": t.name, "description": description_with_examples(t),
                                "parameters": t.parameters}
        strict = getattr(t, "strict", None)
        if strict is None:
            return spec
        if not self.supports_tool_strict:
            _log.debug("%s: strict tool use não suportado — descartado (tool %s)",
                       self.name, t.name)
            return spec
        spec["strict"] = bool(strict)
        if strict:
            from ..tools import strict_schema

            spec["parameters"] = strict_schema(t.parameters, all_required=True)
        return spec

    @staticmethod
    def _strict_json_schema(node: Any) -> Any:
        """json_schema em modo strict exige `additionalProperties: false` em
        TODO objeto (Groq llama-4 / OpenAI). O Pydantic não adiciona — fazemos
        recursivamente (inclui `$defs` de modelos aninhados) e completamos
        `required` com todas as propriedades (outra exigência do strict)."""
        if isinstance(node, dict):
            out = {k: _OpenAICompatible._strict_json_schema(v) for k, v in node.items()}
            if out.get("type") == "object" and "additionalProperties" not in out:
                out["additionalProperties"] = False
            # strict exige TODAS as propriedades em `required` (campo com default
            # do Pydantic fica fora e dá 400). O default continua no schema.
            props = out.get("properties")
            if isinstance(props, dict) and props:
                out["required"] = list(props)
            return out
        if isinstance(node, list):
            return [_OpenAICompatible._strict_json_schema(x) for x in node]
        return node

    def _json_schema_format(self, schema) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": self._strict_json_schema(schema.model_json_schema()),
            },
        }

    @staticmethod
    def _json_schema_unsupported(e: Exception) -> bool:
        """True se o erro for 'este modelo não suporta json_schema' (ex.: Groq
        llama-3.3-70b) — sinal para cair no JSON Object mode."""
        status = getattr(e, "status_code", None)
        if status is not None and status not in (400, 404, 422):
            return False
        msg = str(getattr(e, "message", "") or e).lower()
        alvo = any(s in msg for s in ("json_schema", "response_format", "json schema",
                                       "structured output", "schema"))
        sinal = any(s in msg for s in ("support", "not available", "unavailable",
                                        "invalid", "not allowed", "unknown", "unrecognized"))
        return alvo and sinal

    def _json_object_kwargs(self, messages, schema, params) -> dict[str, Any]:
        """kwargs para JSON Object mode: injeta o schema como instrução e pede um
        objeto JSON válido. Funciona em QUALQUER modelo (sem json_schema nativo)."""
        esquema = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        instrucao = Message(
            "system",
            "Responda APENAS com um objeto JSON válido que satisfaça este JSON "
            f"Schema, sem texto extra nem markdown:\n{esquema}",
        )
        kw = self._kwargs([instrucao, *messages], params)
        kw["response_format"] = {"type": "json_object"}
        return kw

    # --- MCP remoto via Responses API (server-side) ---
    # Params do chat.completions que NÃO existem em `responses.create`.
    _RESPONSES_DROP = ("stop", "seed", "n", "presence_penalty", "frequency_penalty",
                       "logit_bias", "logprobs", "response_format", "stream_options")

    def _responses_input(self, messages) -> list[dict[str, Any]]:
        """Traduz o histórico para os `input` items da Responses API (texto,
        imagem, function_call e function_call_output)."""
        items: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                continue
            brutos = (getattr(m, "metadata", None) or {}).get(_OUTPUT_KEY)
            if m.role == "assistant" and brutos:
                # turno com tools nativas: reenvia os output items como vieram
                # (web_search_call, code_interpreter_call, message com annotations...)
                items.extend(brutos)
                continue
            if isinstance(m.content, str):
                items.append({"role": m.role, "content": m.content})
                continue
            parts: list[dict[str, Any]] = []
            text_type = "output_text" if m.role == "assistant" else "input_text"
            pendentes: list[dict[str, Any]] = []
            for p in m.content:
                if isinstance(p, TextPart):
                    parts.append({"type": text_type, "text": p.text})
                elif isinstance(p, ImagePart):
                    parts.append({"type": "input_image", "image_url": p.data_uri})
                elif isinstance(p, ToolCallPart):
                    pendentes.append({
                        "type": "function_call", "call_id": p.id, "name": p.name,
                        "arguments": json.dumps(p.args, ensure_ascii=False)})
                elif isinstance(p, ToolResultPart):
                    pendentes.append({
                        "type": "function_call_output", "call_id": p.tool_call_id,
                        "output": p.content})
            if parts:
                role = "user" if m.role == "tool" else m.role
                items.append({"role": role, "content": parts})
            items.extend(pendentes)
        return items

    def _responses_kwargs(self, messages, params) -> dict[str, Any]:
        from ..mcp import split_mcp

        remote, sessions = split_mcp(params.get("mcp_servers") or [])
        if sessions:
            raise UnsupportedError(
                f"{self.name} só aceita MCP remoto por URL (passe MCPServer); "
                "sessão client-side é do Gemini.", provider=self.name)
        instructions = "\n\n".join(
            t for t in (self._system_text(m) for m in messages if m.role == "system") if t
        ) or None
        tools: list[dict[str, Any]] = [
            {"type": "mcp", "server_label": s.name, "server_url": s.url,
             "require_approval": s.require_approval,
             **({"headers": {"Authorization": f"Bearer {s.authorization_token}"}}
                if s.authorization_token else {}),
             **({"allowed_tools": s.allowed_tools} if s.allowed_tools else {})}
            for s in remote
        ]
        # tools do usuário convivem com o MCP e as nativas (shape "flat" da Responses API)
        from ..tools import split_tools

        funcs, natives = split_tools(params.get("tools") or [])
        for t in funcs:
            tools.append({"type": "function", **self._function_spec(t)})
        include: list[str] = []
        container = self._container_from(messages, natives)
        for nt in natives:
            spec, inc = self._responses_native_tool(nt, container)
            tools.append(spec)
            include.extend(i for i in inc if i not in include)
        native = self._translate({k: v for k, v in params.items() if k != "mcp_servers"})
        native, avisos = apply_profile(self.name, self.model, native, profile_model=getattr(self, "profile_model", None))
        _log_profile(avisos)
        for k in self._RESPONSES_DROP:
            if native.pop(k, None) is not None:
                _log.debug("responses: param '%s' não existe na Responses API — descartado", k)
        for old in ("max_completion_tokens", "max_tokens"):
            if old in native:
                native.setdefault("max_output_tokens", native.pop(old))
                native.pop(old, None)
        kw: dict[str, Any] = {"model": self.model, "input": self._responses_input(messages),
                              "tools": tools, **native}
        tc = params.get("tool_choice")
        if tc is not None and params.get("tools"):
            kw["tool_choice"] = (tc if tc in ("auto", "none", "required")
                                 else {"type": "function", "name": tc})
        if params.get("parallel_tool_calls") is not None and params.get("tools"):
            kw["parallel_tool_calls"] = params["parallel_tool_calls"]
        if include:
            kw["include"] = [*kw.get("include", []), *include]
        if instructions:
            kw["instructions"] = instructions
        return kw

    @staticmethod
    def _container_from(messages, natives) -> str | None:
        """Container do code_interpreter: explícito ou o último do histórico."""
        for t in natives:
            if t.kind == "code_execution":
                if t.options.get("container"):
                    return t.options["container"]
                for m in reversed(messages):
                    cid = (getattr(m, "metadata", None) or {}).get(_CONTAINER_KEY)
                    if cid:
                        return cid
        return None

    def _responses_native_tool(self, nt: Any, container: str | None) -> tuple[Any, list[str]]:
        """NativeTool canônica -> (tool da Responses API, itens de `include`)."""
        if nt.kind == "native":
            return nt.spec, []
        o = nt.opts_for(self.name)

        def ignora(*chaves: str) -> None:
            for k in chaves:
                if o.pop(k, None) is not None:
                    _log.debug("%s: opção '%s' de %s não existe na Responses API — ignorada",
                               self.name, k, nt.kind)

        def recusa(*chaves: str) -> None:
            for k in chaves:
                if o.get(k) is not None:
                    raise UnsupportedError(
                        f"{nt.kind}({k}=...) não é suportado em '{self.name}'. Remova a "
                        f"opção ou use native_tool({self.name!r}, {{...}}).", provider=self.name)

        if nt.kind == "web_search":
            recusa("blocked_domains")
            ignora("max_uses")
            spec: dict[str, Any] = {"type": "web_search"}
            allowed = o.pop("allowed_domains", None)
            if allowed:
                spec["filters"] = {"allowed_domains": list(allowed)}
            loc = o.pop("user_location", None)
            if loc:
                spec["user_location"] = {"type": "approximate", **loc}
            fontes = o.pop("include_sources", True)
            spec.update(o)
            return spec, (["web_search_call.action.sources"] if fontes else [])
        if nt.kind == "file_search":
            stores = o.pop("stores", None)
            if not stores:
                raise UnsupportedError(
                    "file_search() na OpenAI exige stores=[...] (vector_store_ids).",
                    provider=self.name)
            spec = {"type": "file_search", "vector_store_ids": list(stores)}
            if o.get("top_k") is not None:
                spec["max_num_results"] = o.pop("top_k")
            o.pop("top_k", None)
            if o.get("filter") is not None:
                spec["filters"] = o.pop("filter")
            o.pop("filter", None)
            spec.update(o)
            return spec, ["file_search_call.results"]
        if nt.kind == "code_execution":
            files = o.pop("files", None)
            o.pop("container", None)
            cont: Any = container or {"type": "auto", **({"file_ids": list(files)} if files else {})}
            spec = {"type": "code_interpreter", "container": cont, **o}
            return spec, ["code_interpreter_call.outputs"]
        if nt.kind == "image_generation":
            return {"type": "image_generation", **o}, []
        if nt.kind == "computer_use":
            ignora("environment", "display_width", "display_height")
            return {"type": "computer", **o}, []
        raise UnsupportedError(f"tool nativa '{nt.kind}' não suportada em '{self.name}'",
                               provider=self.name)

    @staticmethod
    def _system_text(m) -> str:
        if isinstance(m.content, str):
            return m.content
        return "".join(p.text for p in m.content if isinstance(p, TextPart))

    def _responses_completion(self, resp) -> Completion:
        try:
            return self._build_responses_completion(resp)
        except LLMError:
            raise
        except Exception as e:
            raise classify(e, self.name) from e

    def _build_responses_completion(self, resp) -> Completion:
        usage = None
        u = getattr(resp, "usage", None)
        if u is not None:
            usage = {"input_tokens": _get(u, "input_tokens"),
                     "output_tokens": _get(u, "output_tokens")}
            cached = _int(_get(_get(u, "input_tokens_details"), "cached_tokens"))
            if cached:
                usage["cache_read_tokens"] = cached
            reasoning = _int(_get(_get(u, "output_tokens_details"), "reasoning_tokens"))
            if reasoning:
                usage["reasoning_tokens"] = reasoning
        tool_calls: list[ToolCall] = []
        output = getattr(resp, "output", None)
        for item in (output if isinstance(output, (list, tuple)) else []):
            if _get(item, "type") != "function_call":
                continue
            raw = _get(item, "arguments")
            meta: dict[str, Any] = {}
            try:
                args = json.loads(raw or "{}")
                if not isinstance(args, dict):
                    raise TypeError("arguments não é um objeto JSON")
            except (json.JSONDecodeError, TypeError):
                args, meta = {}, {"raw_arguments": raw, "args_error": True}
            tool_calls.append(ToolCall(id=_get(item, "call_id") or _get(item, "id"),
                                       name=_get(item, "name"), args=args, metadata=meta))
        finish = None
        status = getattr(resp, "status", None)
        if isinstance(status, str):
            if status == "incomplete":
                motivo = _get(getattr(resp, "incomplete_details", None), "reason")
                finish = "length" if motivo == "max_output_tokens" else (motivo or status)
            elif tool_calls:
                finish = "tool_calls"
            elif status == "completed":
                finish = "stop"
            else:
                finish = status
        texto = getattr(resp, "output_text", "")
        texto = texto if isinstance(texto, str) else ""
        citations, server_calls, meta, reqs = self._responses_native_outputs(output, texto)
        if reqs and usage is not None:
            usage["server_tool_requests"] = reqs
        return Completion(text=texto, model=self.model,
                          provider=self.name, raw=resp, usage=usage,
                          tool_calls=tool_calls, finish_reason=finish,
                          citations=citations, server_tool_calls=server_calls, metadata=meta)

    # output items que são execução de tool nativa (e o nome canônico da contagem)
    _NATIVE_ITEMS = {
        "web_search_call": "web_search", "file_search_call": "file_search",
        "code_interpreter_call": "code_execution", "image_generation_call": "image_generation",
        "computer_call": "computer_use", "mcp_call": None, "mcp_list_tools": None,
        "mcp_approval_request": None,
    }

    def _responses_native_outputs(self, output, texto: str):
        """Output items de tools nativas -> `ServerToolCall`; annotations de
        `output_text` -> `Citation` (offsets do texto final). Se houver item
        nativo, TODOS os items vão em `metadata["openai_output"]` para voltarem no
        histórico (e o container do code_interpreter em `openai_container`)."""
        citations: list[Citation] = []
        calls: list[ServerToolCall] = []
        meta: dict[str, Any] = {}
        reqs: dict[str, int] = {}
        itens = output if isinstance(output, (list, tuple)) else []
        nativo = False
        base = 0  # offset do bloco de texto dentro de output_text (concatenação)
        for item in itens:
            tipo = _get(item, "type")
            if tipo == "message":
                for parte in _get(item, "content") or []:
                    if _get(parte, "type") != "output_text":
                        continue
                    for a in _get(parte, "annotations") or []:
                        at = _get(a, "type")
                        if at == "url_citation":
                            ini, fim = _int(_get(a, "start_index")), _int(_get(a, "end_index"))
                            citations.append(Citation(
                                url=_get(a, "url"), title=_get(a, "title"),
                                cited_text=texto[base + ini: base + fim] if ini is not None and fim is not None else None,
                                start=base + ini if ini is not None else None,
                                end=base + fim if fim is not None else None, source="web"))
                        elif at in ("file_citation", "container_file_citation"):
                            nativo = True
                            citations.append(Citation(
                                url=_get(a, "file_id"), title=_get(a, "filename"),
                                start=_int(_get(a, "index")), source="file"))
                    base += len(_get(parte, "text") or "")
                continue
            if tipo not in self._NATIVE_ITEMS:
                continue
            nativo = True
            canon = self._NATIVE_ITEMS[tipo]
            if canon:
                reqs[canon] = reqs.get(canon, 0) + 1
            d = _dump(item)
            if tipo == "web_search_call":
                calls.append(ServerToolCall(type="web_search", input=d.get("action"),
                                            output=(d.get("action") or {}).get("sources"),
                                            id=d.get("id")))
            elif tipo == "file_search_call":
                calls.append(ServerToolCall(type="file_search", input=d.get("queries"),
                                            output=d.get("results"), id=d.get("id")))
            elif tipo == "code_interpreter_call":
                if d.get("container_id"):
                    meta[_CONTAINER_KEY] = d["container_id"]
                calls.append(ServerToolCall(type="code_execution", input={"code": d.get("code")},
                                            output=d.get("outputs"), id=d.get("id")))
            elif tipo == "image_generation_call":
                calls.append(ServerToolCall(type="image_generation",
                                            input={"revised_prompt": d.get("revised_prompt")},
                                            output=d.get("result"), id=d.get("id")))
            elif tipo == "computer_call":
                calls.append(ServerToolCall(type="computer_use",
                                            input=d.get("actions") or d.get("action"),
                                            id=d.get("call_id") or d.get("id")))
        if nativo:
            meta[_OUTPUT_KEY] = [_dump(i) for i in itens]
        return citations, calls, meta, reqs

    # --- ciclo de vida: fecha o client extra da Responses API (Groq/Azure) ---
    def close(self) -> None:
        if getattr(self, "_resp_client", None) is not None:
            try:
                self._resp_client.close()
            except Exception:  # pragma: no cover
                pass
            self._resp_client = None
        parent = getattr(super(), "close", None)
        if callable(parent):
            parent()

    async def aclose(self) -> None:
        if getattr(self, "_aresp_client", None) is not None:
            try:
                await self._aresp_client.close()
            except Exception:  # pragma: no cover
                pass
            self._aresp_client = None
        parent = getattr(super(), "aclose", None)
        if callable(parent):
            await parent()

    # Cliente da Responses API. OpenAI usa o próprio; Groq sobrescreve (o SDK
    # nativo do Groq tem suporte limitado — usa o client OpenAI no base_url do Groq).
    def _responses_client(self) -> Any:
        return self.client

    def _aresponses_client(self) -> Any:
        return self.aclient

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        if self._use_responses(params):
            kw = self._responses_kwargs(messages, params)
            try:
                resp = self._responses_client().responses.create(**kw)
            except Exception as e:
                raise classify(e, self.name) from e
            return self._responses_completion(resp)
        kw = self._kwargs(messages, params)
        try:
            resp = self.client.chat.completions.create(**kw)
        except Exception as e:
            if self._pede_responses(e, params):
                self._lembra_responses()
                return self.complete(messages, **params)
            raise classify(e, self.name) from e
        return self._completion(resp)

    async def acomplete(self, messages, **params) -> Completion:
        if self._use_responses(params):
            kw = self._responses_kwargs(messages, params)
            try:
                resp = await self._aresponses_client().responses.create(**kw)
            except Exception as e:
                raise classify(e, self.name) from e
            return self._responses_completion(resp)
        kw = self._kwargs(messages, params)
        try:
            resp = await self.aclient.chat.completions.create(**kw)
        except Exception as e:
            if self._pede_responses(e, params):
                self._lembra_responses()
                return await self.acomplete(messages, **params)
            raise classify(e, self.name) from e
        return self._completion(resp)

    # --- structured ---
    def _parse_error(self, e: Exception) -> LLMError:
        """Erros do helper `.parse`: `LengthFinishReasonError` (cortado por
        max_tokens) vira `TruncatedError` — sem isso virava `ProviderError` e o
        usuário nunca via a dica de aumentar max_tokens."""
        if type(e).__name__ == "LengthFinishReasonError":
            out = _get(_get(getattr(e, "completion", None), "usage"), "completion_tokens")
            onde = f" em {out} tokens de saída" if _int(out) else ""
            err = TruncatedError(
                f"resposta truncada{onde}: o modelo atingiu max_tokens antes de "
                "fechar o JSON. Aumente max_tokens (ex.: params={'max_tokens': 8192}).",
                provider=self.name,
            )
            err.original = e
            return err
        return classify(e, self.name)

    def _finish_helper_parse(self, resp, schema) -> Completion:
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        msg = resp.choices[0].message
        recusa = getattr(msg, "refusal", None)
        if isinstance(recusa, str) and recusa:
            raise OutputValidationError(
                f"[{self.name}] o modelo recusou gerar a saída estruturada: {recusa}",
                provider=self.name)
        comp.parsed = getattr(msg, "parsed", None)
        if comp.parsed is None and not comp.text and not comp.tool_calls:
            raise OutputValidationError(
                f"[{self.name}] parse devolveu resposta vazia (sem JSON, "
                f"finish_reason={comp.finish_reason!r}).", provider=self.name)
        return comp

    def _finish_json_parse(self, resp, schema) -> Completion:
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        comp.parsed = schema.model_validate_json(comp.text)
        return comp

    def parse(self, messages, schema, **params) -> Completion:
        if self.supports_parse_helper:
            kw = self._kwargs(messages, params)
            try:
                kw["response_format"] = schema
                resp = self.client.chat.completions.parse(**kw)
            except Exception as e:
                raise self._parse_error(e) from e
            return self._finish_helper_parse(resp, schema)
        # sem helper (Groq): json_schema; se o modelo não suportar -> JSON Object mode
        kw = self._kwargs(messages, params)
        kw["response_format"] = self._json_schema_format(schema)
        try:
            resp = self.client.chat.completions.create(**kw)
        except Exception as e:
            if not self._json_schema_unsupported(e):
                raise classify(e, self.name) from e
            try:
                resp = self.client.chat.completions.create(
                    **self._json_object_kwargs(messages, schema, params))
            except Exception as e2:
                raise classify(e2, self.name) from e2
        return self._finish_json_parse(resp, schema)

    async def aparse(self, messages, schema, **params) -> Completion:
        if self.supports_parse_helper:
            kw = self._kwargs(messages, params)
            try:
                kw["response_format"] = schema
                resp = await self.aclient.chat.completions.parse(**kw)
            except Exception as e:
                raise self._parse_error(e) from e
            return self._finish_helper_parse(resp, schema)
        kw = self._kwargs(messages, params)
        kw["response_format"] = self._json_schema_format(schema)
        try:
            resp = await self.aclient.chat.completions.create(**kw)
        except Exception as e:
            if not self._json_schema_unsupported(e):
                raise classify(e, self.name) from e
            try:
                resp = await self.aclient.chat.completions.create(
                    **self._json_object_kwargs(messages, schema, params))
            except Exception as e2:
                raise classify(e2, self.name) from e2
        return self._finish_json_parse(resp, schema)

    # --- streaming com a Completion final (texto + tool_calls + usage) ---
    # O helper `chat.completions.stream()` do SDK exige tools `strict`; aqui o
    # stream é o cru (`create(stream=True)`) e quem remonta a resposta final é o
    # `ChatCompletionStreamState` do próprio SDK (sem essa exigência), que vira
    # Completion pelo mesmo `_completion` do `complete`. Só vale onde o stream
    # devolve usage (`supports_stream_usage`): sem usage, custo e cota sumiriam —
    # nesses (e na Responses API) fica o padrão da base (chamada normal).
    def _streams_completion(self, params) -> bool:
        return self.supports_stream_usage and not self._use_responses(params)

    def stream_events(self, messages, **params) -> Iterator[StreamEvent]:
        if not self._streams_completion(params):
            yield from super().stream_events(messages, **params)
            return
        from openai.lib.streaming.chat import ChatCompletionStreamState

        kw = self._stream_kwargs(messages, params)
        state = ChatCompletionStreamState()
        note: dict[str, Any] = {"usage": None, "finish_reason": None}
        resp = None
        try:
            try:
                resp = self.client.chat.completions.create(**kw)
            except Exception as e:
                if self._pede_responses(e, params):
                    self._lembra_responses()
                    yield from super().stream_events(messages, **params)
                    return
                raise
            for chunk in resp:
                state.handle_chunk(chunk)
                delta = self._stream_note(chunk, note)
                if delta:
                    yield StreamEvent("text", text=delta)
            final = state.get_final_completion()
        except Exception as e:
            raise classify(e, self.name) from e
        finally:
            close = getattr(resp, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pragma: no cover
                    pass
        yield StreamEvent("done", completion=self._completion(final))

    async def astream_events(self, messages, **params) -> AsyncIterator[StreamEvent]:
        if not self._streams_completion(params):
            async for ev in super().astream_events(messages, **params):
                yield ev
            return
        from openai.lib.streaming.chat import ChatCompletionStreamState

        kw = self._stream_kwargs(messages, params)
        state = ChatCompletionStreamState()
        note: dict[str, Any] = {"usage": None, "finish_reason": None}
        resp = None
        fallback = False
        try:
            try:
                resp = await self.aclient.chat.completions.create(**kw)
            except Exception as e:
                if not self._pede_responses(e, params):
                    raise
                self._lembra_responses()
                fallback = True
            if not fallback:
                async for chunk in resp:
                    state.handle_chunk(chunk)
                    delta = self._stream_note(chunk, note)
                    if delta:
                        yield StreamEvent("text", text=delta)
                final = state.get_final_completion()
        except Exception as e:
            raise classify(e, self.name) from e
        finally:
            close = getattr(resp, "close", None) or getattr(resp, "aclose", None)
            if callable(close):
                try:
                    r = close()
                    if hasattr(r, "__await__"):
                        await r
                except Exception:  # pragma: no cover
                    pass
        if fallback:
            async for ev in super().astream_events(messages, **params):
                yield ev
            return
        yield StreamEvent("done", completion=self._completion(final))

    # --- streaming ---
    def _stream_kwargs(self, messages, params) -> dict[str, Any]:
        kw = self._kwargs(messages, params)
        kw["stream"] = True
        if self.supports_stream_usage:
            kw.setdefault("stream_options", {"include_usage": True})
        return kw

    def _stream_note(self, chunk, state: dict[str, Any]) -> str | None:
        """Registra usage/finish_reason do chunk em `state` e devolve o delta de
        texto (ou None). Chunks com `choices=[]` são normais: o 1º do Azure
        (content filter) e o último com `include_usage`."""
        u = getattr(chunk, "usage", None)
        if u:
            state["usage"] = self._usage(u)
        choices = getattr(chunk, "choices", None)
        if not choices:
            return None
        fr = getattr(choices[0], "finish_reason", None)
        if fr:
            state["finish_reason"] = fr
        return _get(getattr(choices[0], "delta", None), "content") or None

    def stream(self, messages, **params) -> Iterator[str]:
        kw = self._stream_kwargs(messages, params)
        state: dict[str, Any] = {"usage": None, "finish_reason": None}
        resp = None
        try:
            resp = self.client.chat.completions.create(**kw)
            for chunk in resp:
                delta = self._stream_note(chunk, state)
                if delta:
                    yield delta
        except Exception as e:
            raise classify(e, self.name) from e
        finally:
            self.last_stream = state
            close = getattr(resp, "close", None)
            if callable(close):  # consumidor abandonou a iteração: libera a conexão
                try:
                    close()
                except Exception:  # pragma: no cover
                    pass

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        kw = self._stream_kwargs(messages, params)
        state: dict[str, Any] = {"usage": None, "finish_reason": None}
        resp = None
        try:
            resp = await self.aclient.chat.completions.create(**kw)
            async for chunk in resp:
                delta = self._stream_note(chunk, state)
                if delta:
                    yield delta
        except Exception as e:
            raise classify(e, self.name) from e
        finally:
            self.last_stream = state
            close = getattr(resp, "close", None) or getattr(resp, "aclose", None)
            if callable(close):
                try:
                    r = close()
                    if hasattr(r, "__await__"):
                        await r
                except Exception:  # pragma: no cover
                    pass

    # --- embeddings em lotes (compartilhado por OpenAI/OpenRouter/Azure) ---
    @staticmethod
    def _embed_batch_size(batch_size: int | None) -> int:
        if batch_size is None:
            return _EMBED_BATCH
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(f"batch_size deve ser um inteiro >= 1 (recebido: {batch_size!r}).")
        return min(batch_size, _EMBED_MAX_BATCH)

    @staticmethod
    def _embed_result(vectors, tokens: int, responses: list) -> EmbeddingResult:
        usage = {"input_tokens": tokens} if tokens else None
        raw = responses[0] if len(responses) == 1 else responses
        return EmbeddingResult(vectors, usage=usage, raw=raw)

    @staticmethod
    def _embed_tokens(resp) -> int:
        u = getattr(resp, "usage", None)
        return _int(_get(u, "prompt_tokens")) or _int(_get(u, "total_tokens")) or 0

    def _embed(self, texts: list[str], batch_size: int | None, opts: dict) -> EmbeddingResult:
        size = self._embed_batch_size(batch_size)
        vectors: list[list[float]] = []
        tokens = 0
        responses = []
        for i in range(0, len(texts), size):
            try:
                resp = self.client.embeddings.create(
                    input=texts[i : i + size], model=self.model, **opts)
                vectors.extend(d.embedding for d in resp.data)
            except Exception as e:
                raise classify(e, self.name) from e
            tokens += self._embed_tokens(resp)
            responses.append(resp)
        return self._embed_result(vectors, tokens, responses)

    async def _aembed(self, texts: list[str], batch_size: int | None, opts: dict) -> EmbeddingResult:
        size = self._embed_batch_size(batch_size)
        vectors: list[list[float]] = []
        tokens = 0
        responses = []
        for i in range(0, len(texts), size):
            try:
                resp = await self.aclient.embeddings.create(
                    input=texts[i : i + size], model=self.model, **opts)
                vectors.extend(d.embedding for d in resp.data)
            except Exception as e:
                raise classify(e, self.name) from e
            tokens += self._embed_tokens(resp)
            responses.append(resp)
        return self._embed_result(vectors, tokens, responses)

    # --- transcrição de áudio (endpoint dedicado audio.transcriptions) ---
    def _audio_completion(self, resp, audio: AudioPart | None = None) -> Completion:
        usage = None
        u = getattr(resp, "usage", None)
        if u is not None:  # gpt-4o-transcribe traz usage; whisper-1 não
            usage = {
                "input_tokens": getattr(u, "input_tokens", None) or getattr(u, "prompt_tokens", None),
                "output_tokens": getattr(u, "output_tokens", None) or getattr(u, "completion_tokens", None),
            }
        # Duração do áudio -> custo por minuto. Vem do response com
        # response_format="verbose_json"; senão, usa a duração informada no AudioPart.
        dur = getattr(resp, "duration", None)
        if dur is None and audio is not None:
            dur = audio.duration
        if dur is not None:
            usage = {**(usage or {}), "audio_seconds": float(dur)}
        text = resp if isinstance(resp, str) else getattr(resp, "text", "") or ""
        return Completion(text=text, model=self.model, provider=self.name, raw=resp, usage=usage)

    def transcribe(self, audio: AudioPart, **opts) -> Completion:
        try:
            resp = self.client.audio.transcriptions.create(
                model=self.model,
                file=(audio.name, audio.data, audio.mime_type),
                **opts,
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._audio_completion(resp, audio)

    async def atranscribe(self, audio: AudioPart, **opts) -> Completion:
        try:
            resp = await self.aclient.audio.transcriptions.create(
                model=self.model,
                file=(audio.name, audio.data, audio.mime_type),
                **opts,
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._audio_completion(resp, audio)


class OpenAIProvider(_OpenAICompatible):
    name = "openai"
    native_tool_kinds = frozenset({
        "web_search", "file_search", "code_execution", "image_generation", "computer_use",
    })
    native_via_responses = True
    env_key = "OPENAI_API_KEY"
    sdk_module = "openai"
    sync_class = "OpenAI"
    async_class = "AsyncOpenAI"
    install_hint = 'pip install "jangada-ai[openai]"'
    supports_parse_helper = True
    supports_stream_usage = True

    # --- embeddings (só OpenAI; Groq não tem endpoint de embeddings) ---
    # `task` é ignorado (a OpenAI não tem task_type); `batch_size` fatia em lotes
    # (padrão 256, teto 2048 inputs/req da API); `dimensions` via opts.
    def embed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        return self._embed(texts, batch_size, opts)

    async def aembed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        return await self._aembed(texts, batch_size, opts)


class GroqProvider(_OpenAICompatible):
    name = "groq"
    env_key = "GROQ_API_KEY"
    sdk_module = "groq"
    sync_class = "Groq"
    async_class = "AsyncGroq"
    install_hint = 'pip install "jangada-ai[groq]"'
    supports_tool_strict = False
    supports_parse_helper = False

    # --- tools nativas (server-side) do Groq ---
    # Dois mundos (doc: console.groq.com/docs/compound, /browser-search, /code-execution):
    # - `groq/compound*`: as tools são EMBUTIDAS no sistema; escolhemos quais ficam
    #   ligadas via `compound_custom.tools.enabled_tools` + `search_settings`. O
    #   compound NÃO aceita function tools do usuário.
    # - `openai/gpt-oss-*`: tools no array `tools` — `{"type": "browser_search"}` e
    #   `{"type": "code_interpreter"}` (browser_search não combina com structured output).
    native_tool_kinds = frozenset({"web_search", "web_fetch", "code_execution"})
    _COMPOUND_TOOL = {"web_search": "web_search", "web_fetch": "visit_website",
                      "code_execution": "code_interpreter"}
    _OSS_BROWSER = ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "openai/gpt-oss-safeguard-20b")
    _OSS_CODE = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")

    def _is_compound(self) -> bool:
        return self.model.lower().startswith("groq/compound")

    def _chat_native_tool(self, nt: Any) -> Any:
        if nt.kind == "native":
            return nt.spec
        opts = nt.opts_for(self.name)
        modelo = self.model.lower()
        if nt.kind == "web_search":
            if modelo not in self._OSS_BROWSER:
                raise UnsupportedError(
                    f"web_search no Groq só existe em {', '.join(self._OSS_BROWSER)} "
                    "(browser_search) ou nos sistemas groq/compound*.", provider=self.name)
            recusa = [k for k in ("allowed_domains", "blocked_domains") if opts.get(k)]
            if recusa:
                raise UnsupportedError(
                    f"browser_search do Groq não aceita {', '.join(recusa)}; use "
                    "groq/compound (search_settings) ou native_tool('groq', {...}).",
                    provider=self.name)
            _ignora(self.name, nt.kind, opts, ("max_uses", "user_location"))
            return {"type": "browser_search"}
        if nt.kind == "code_execution":
            if modelo not in self._OSS_CODE:
                raise UnsupportedError(
                    f"code_execution no Groq só existe em {', '.join(self._OSS_CODE)} "
                    "(code_interpreter) ou nos sistemas groq/compound*.", provider=self.name)
            if opts.get("container") or opts.get("files"):
                raise UnsupportedError(
                    "code_interpreter do Groq roda num sandbox novo por requisição: "
                    "sem container/files.", provider=self.name)
            return {"type": "code_interpreter"}
        raise UnsupportedError(
            f"tool nativa '{nt.kind}' no Groq só existe nos sistemas groq/compound* "
            "(visit_website).", provider=self.name)

    def _kwargs(self, messages, params) -> dict[str, Any]:
        from ..tools import split_tools

        if not self._is_compound():
            return super()._kwargs(messages, params)
        funcs, natives = split_tools(params.get("tools") or [])
        canon = [n for n in natives if n.kind != "native"]
        if not canon:
            return super()._kwargs(messages, params)
        if funcs:
            raise UnsupportedError(
                "groq/compound não aceita function tools do usuário junto com as tools "
                "embutidas (doc do Groq). Use openai/gpt-oss-* ou separe as chamadas.",
                provider=self.name)
        passthrough = [n for n in natives if n.kind == "native"]
        kw = super()._kwargs(messages, {**params, "tools": passthrough or None})
        enabled: list[str] = []
        search: dict[str, Any] = {}
        for nt in canon:
            nome = self._COMPOUND_TOOL[nt.kind]
            if nome not in enabled:
                enabled.append(nome)
            opts = nt.opts_for(self.name)
            if nt.kind == "web_search":
                if opts.get("allowed_domains"):
                    search["include_domains"] = list(opts["allowed_domains"])
                if opts.get("blocked_domains"):
                    search["exclude_domains"] = list(opts["blocked_domains"])
                pais = opts.get("country") or (opts.get("user_location") or {}).get("country")
                if pais:
                    search["country"] = pais
                _ignora(self.name, nt.kind, opts, ("max_uses",))
        custom = dict(kw.get("compound_custom") or {})
        tools_cfg = dict(custom.get("tools") or {})
        tools_cfg.setdefault("enabled_tools", enabled)
        custom["tools"] = tools_cfg
        kw["compound_custom"] = custom
        if search:
            kw["search_settings"] = {**search, **(kw.get("search_settings") or {})}
        return kw

    # executed_tools[].type -> tool canônica (para server_tool_requests/traces)
    @staticmethod
    def _canon_executed(tipo: str) -> str:
        t = (tipo or "").lower()
        if "search" in t:
            return "web_search"
        if "visit" in t or "open" in t or "fetch" in t:
            return "web_fetch"
        if "python" in t or "code" in t:
            return "code_execution"
        return t or "tool"

    def _chat_native_outputs(self, msg: Any, texto: str):
        citations, calls, meta, reqs = super()._chat_native_outputs(msg, texto)
        vistos = {c.url for c in citations}
        for et in _get(msg, "executed_tools") or []:
            canon = self._canon_executed(_get(et, "type") or "")
            reqs[canon] = reqs.get(canon, 0) + 1
            sr = _get(et, "search_results")
            resultados = _get(sr, "results") or []
            for r in resultados:
                url = _get(r, "url")
                if url and url not in vistos:
                    vistos.add(url)
                    citations.append(Citation(url=url, title=_get(r, "title"),
                                              cited_text=_get(r, "content"), source="web"))
            for b in _get(et, "browser_results") or []:
                url = _get(b, "url")
                if url and url not in vistos:
                    vistos.add(url)
                    citations.append(Citation(url=url, title=_get(b, "title"),
                                              cited_text=_get(b, "content"), source="web"))
            saida = _get(et, "output")
            if saida is None and resultados:
                saida = [_dump(r) for r in resultados]
            code = _get(et, "code_results")
            if saida is None and code:
                saida = [_dump(c) for c in code]
            calls.append(ServerToolCall(type=canon, input=_get(et, "arguments"),
                                        output=saida, id=str(_get(et, "index"))
                                        if _get(et, "index") is not None else None))
        raciocinio = _get(msg, "reasoning")
        if raciocinio:
            meta["groq_reasoning"] = raciocinio
        return citations, calls, meta, reqs

    # A Responses API (usada no MCP) no SDK nativo do Groq tem suporte limitado;
    # o caminho confiável é o client OpenAI apontando para o endpoint do Groq.
    GROQ_BASE_URL = "https://api.groq.com/openai/v1"
    _resp_client: Any = None
    _aresp_client: Any = None

    def _openai_class(self, name: str) -> Any:
        try:
            module = __import__("openai", fromlist=[name])
            return getattr(module, name)
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'MCP no Groq usa a Responses API via client OpenAI: pip install "jangada-ai[openai]"'
            ) from exc

    def _responses_client(self) -> Any:
        if self._resp_client is None:
            self._resp_client = self._openai_class("OpenAI")(
                api_key=self._resolve_api_key(), **self._resp_kwargs())
        return self._resp_client

    def _aresponses_client(self) -> Any:
        self._check_loop()
        if self._aresp_client is None:
            self._aresp_client = self._openai_class("AsyncOpenAI")(
                api_key=self._resolve_api_key(), **self._resp_kwargs())
        return self._aresp_client

    def _resp_kwargs(self) -> dict[str, Any]:
        """kwargs do client OpenAI da Responses API: respeita `client_kwargs`
        (timeout, max_retries, default_headers...). `http_client` fica de fora:
        é uma instância amarrada ao SDK do Groq/sync-vs-async."""
        kw = {k: v for k, v in self.client_kwargs.items() if k != "http_client"}
        kw.setdefault("base_url", self.GROQ_BASE_URL)
        return kw


class OpenRouterProvider(_OpenAICompatible):
    """OpenRouter (https://openrouter.ai): gateway para centenas de modelos
    (OpenAI, Anthropic, Google, Meta, ...) que fala o dialeto ``chat.completions``
    da OpenAI. Por isso reusa o SDK ``openai`` apontando para o ``base_url`` do
    OpenRouter — só muda a URL e a chave.

    Modelos são qualificados por provedor: ``openai/gpt-4o``,
    ``anthropic/claude-sonnet-4.6``, ``google/gemini-2.5-flash``, etc.

    Cabeçalhos opcionais de ranking (``HTTP-Referer``/``X-Title``) vão via
    ``default_headers=`` (kwargs do cliente). Argumentos exclusivos do OpenRouter
    (ex.: ``models=[...]`` para roteamento) vão via ``extra=``/``extra_body=``.
    """
    name = "openrouter"
    env_key = "OPENROUTER_API_KEY"
    sdk_module = "openai"
    sync_class = "OpenAI"
    async_class = "AsyncOpenAI"
    install_hint = 'pip install "jangada-ai[openai]"'
    # Modelos são heterogêneos (cada um com suas quirks): o caminho confiável de
    # structured output é json_schema com fallback automático p/ JSON Object mode
    # (mesmo do Groq), em vez do helper .parse (que força strict json_schema).
    supports_parse_helper = False

    BASE_URL = "https://openrouter.ai/api/v1"

    # --- busca na web (plugin `web` do OpenRouter; doc: /docs/guides/features/plugins/web-search) ---
    # `web_search()` vira `plugins=[{"id": "web", ...}]` (no extra_body: o SDK da
    # OpenAI não conhece `plugins`). Opções: `max_results`, `engine` (native|exa|
    # firecrawl|parallel|perplexity), `search_prompt`, `mode`; `allowed_domains`/
    # `blocked_domains` -> include/exclude_domains. Citações voltam como
    # annotations `url_citation`. O custo do plugin é cobrado pelo OpenRouter por
    # engine e NÃO entra no `Completion.cost` (varia por engine/resultado).
    native_tool_kinds = frozenset({"web_search"})
    _PLUGIN_KEYS = ("max_results", "engine", "search_prompt", "mode")

    def _kwargs(self, messages, params) -> dict[str, Any]:
        from ..tools import split_tools

        funcs, natives = split_tools(params.get("tools") or [])
        canon = [n for n in natives if n.kind != "native"]
        resto = [*funcs, *(n for n in natives if n.kind == "native")]
        kw = super()._kwargs(messages, {**params, "tools": resto or None})
        # `plugins` passado via extra= não existe no SDK da OpenAI: vai no extra_body
        plugins = list(kw.pop("plugins", None) or [])
        for nt in canon:
            opts = nt.opts_for(self.name)
            plugin: dict[str, Any] = {"id": "web"}
            for k in self._PLUGIN_KEYS:
                if opts.get(k) is not None:
                    plugin[k] = opts[k]
            if opts.get("allowed_domains"):
                plugin["include_domains"] = list(opts["allowed_domains"])
            if opts.get("blocked_domains"):
                plugin["exclude_domains"] = list(opts["blocked_domains"])
            _ignora(self.name, nt.kind, opts, ("max_uses", "user_location"))
            plugins.append(plugin)
        if plugins:
            kw["extra_body"] = {**(kw.get("extra_body") or {}), "plugins": plugins}
        return kw

    def _build_client(self) -> Any:
        kwargs = {"base_url": self.BASE_URL, **self.client_kwargs}
        return self._import(self.sync_class)(api_key=self._resolve_api_key(), **kwargs)

    def _build_async_client(self) -> Any:
        kwargs = {"base_url": self.BASE_URL, **self.client_kwargs}
        return self._import(self.async_class)(api_key=self._resolve_api_key(), **kwargs)

    # OpenRouter fala chat.completions, mas NÃO tem a Responses API da OpenAI
    # (caminho do MCP server-side) — só esse recurso é bloqueado. Transcrição de
    # áudio (audio.transcriptions, herdado) e embeddings (abaixo) funcionam: o
    # OpenRouter expõe esses endpoints e lista modelos de ambos (whisper-*,
    # gpt-4o-transcribe, text-embedding-3-*, gemini-embedding-001, ...).
    def _responses_client(self) -> Any:
        raise UnsupportedError(
            "OpenRouter não tem Responses API: MCP server-side não é suportado.",
            provider=self.name)

    _aresponses_client = _responses_client

    # --- embeddings (OpenRouter expõe /embeddings; modelo qualificado por provedor) ---
    # `task` ignorado (sem task_type no dialeto OpenAI); `batch_size` fatia em
    # lotes (padrão 256); `dimensions` via opts.
    def embed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        return self._embed(texts, batch_size, opts)

    async def aembed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        return await self._aembed(texts, batch_size, opts)


class OmniRouteProvider(_OpenAICompatible):
    """OmniRoute / JangadaRouter (gateway self-hosted, repo ``jangada-router``):
    um servidor seu que recebe o dialeto ``chat.completions`` da OpenAI e repassa
    para os providers cadastrados no painel dele (com fallback, combos, cache e
    custo por chave). Reusa o SDK ``openai`` apontando para o endereço do router.

    Endereço: ``base_url=`` no construtor, ou ``OMNIROUTE_BASE_URL``, ou o padrão
    local ``http://localhost:20128/v1``. Chave: ``OMNIROUTE_API_KEY`` (uma API key
    criada no painel do router). Sem chave, manda um marcador: com
    ``REQUIRE_API_KEY=false`` (padrão do router local) ele ignora a chave.

    Modelos são os ids do catálogo do router: ``<provider>/<modelo>``
    (``openai/gpt-5.5``, ``anthropic/claude-sonnet-5-5``), alias curtos ou o nome
    de um combo. ``GET /v1/models`` do router lista o que a chave enxerga.

    Como cada modelo de destino tem suas quirks, structured output vai por
    json_schema com fallback para JSON Object mode (mesmo caminho do OpenRouter).
    Embeddings e transcrição usam os endpoints ``/v1/embeddings`` e
    ``/v1/audio/transcriptions`` do router.
    """
    name = "omniroute"
    env_key = "OMNIROUTE_API_KEY"
    sdk_module = "openai"
    sync_class = "OpenAI"
    async_class = "AsyncOpenAI"
    install_hint = 'pip install "jangada-ai[openai]"'
    supports_tool_strict = False
    supports_parse_helper = False
    # o router repassa o chunk final de usage (choices: []) do include_usage
    supports_stream_usage = True

    DEFAULT_BASE_URL = "http://localhost:20128/v1"
    # Marcador enviado quando não há chave: o SDK da OpenAI exige uma, e o router
    # com REQUIRE_API_KEY=false ignora chave inválida.
    NO_KEY = "omniroute-sem-chave"

    def _router_kwargs(self) -> dict[str, Any]:
        import os

        kwargs = dict(self.client_kwargs)
        base = kwargs.pop("base_url", None) or os.environ.get("OMNIROUTE_BASE_URL") or self.DEFAULT_BASE_URL
        kwargs["base_url"] = str(base).rstrip("/")
        kwargs["api_key"] = self._resolve_api_key() or self.NO_KEY
        return kwargs

    def _build_client(self) -> Any:
        return self._import(self.sync_class)(**self._router_kwargs())

    def _build_async_client(self) -> Any:
        return self._import(self.async_class)(**self._router_kwargs())

    # --- embeddings (/v1/embeddings do router; modelo `provider/modelo`) ---
    def embed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        return self._embed(texts, batch_size, opts)

    async def aembed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        return await self._aembed(texts, batch_size, opts)


class AzureOpenAIProvider(_OpenAICompatible):
    """Azure OpenAI Service: a mesma API ``chat.completions``/``responses`` da
    OpenAI, mas servida pela Azure. Reusa todo o adapter `_OpenAICompatible` — só
    troca o cliente nativo (``AzureOpenAI``/``AsyncAzureOpenAI`` do SDK ``openai``).

    O ``model`` da jangada é o **nome do deployment** na Azure (não o nome do
    modelo base). Config por env: ``AZURE_OPENAI_ENDPOINT``,
    ``AZURE_OPENAI_API_KEY`` e ``OPENAI_API_VERSION`` (ou ``api_version=`` no
    construtor). Ex.: ``LLM("azure", "meu-deploy-gpt4o")``.
    """
    name = "azure"
    native_tool_kinds = frozenset({
        "web_search", "file_search", "code_execution", "image_generation", "computer_use",
    })
    native_tool_aliases = ("openai",)
    native_via_responses = True
    env_key = "AZURE_OPENAI_API_KEY"
    sdk_module = "openai"
    sync_class = "AzureOpenAI"
    async_class = "AsyncAzureOpenAI"
    install_hint = 'pip install "jangada-ai[openai]"'
    supports_parse_helper = True
    supports_stream_usage = True

    # Última versão GA *datada* do chat.completions; sobrescreva via
    # api_version=/OPENAI_API_VERSION. A Responses API (MCP) NÃO usa isto: vai
    # pela API v1 da Azure (`/openai/v1/`, GA, sem api_version) — ver abaixo.
    DEFAULT_API_VERSION = "2024-10-21"
    _resp_client: Any = None
    _aresp_client: Any = None

    def _v1_kwargs(self) -> dict[str, Any]:
        """Client `OpenAI` apontado para `<endpoint>/openai/v1/` (API v1 GA da
        Azure): é onde a Responses API vive; as versões datadas não a têm."""
        import os

        kwargs = dict(self.client_kwargs)
        endpoint = kwargs.pop("azure_endpoint", None) or os.environ.get("AZURE_OPENAI_ENDPOINT")
        token_provider = kwargs.pop("azure_ad_token_provider", None)
        for k in ("api_version", "azure_deployment", "azure_ad_token", "http_client"):
            kwargs.pop(k, None)
        if not endpoint and "base_url" not in kwargs:
            raise UnsupportedError(
                "Azure: defina AZURE_OPENAI_ENDPOINT (ou azure_endpoint=) para usar "
                "MCP via Responses API.", provider=self.name)
        kwargs.setdefault("base_url", f"{str(endpoint).rstrip('/')}/openai/v1/")
        kwargs["api_key"] = self._resolve_api_key() or token_provider
        return kwargs

    def _responses_client(self) -> Any:
        if self._resp_client is None:
            self._resp_client = self._import("OpenAI")(**self._v1_kwargs())
        return self._resp_client

    def _aresponses_client(self) -> Any:
        self._check_loop()
        if self._aresp_client is None:
            self._aresp_client = self._import("AsyncOpenAI")(**self._v1_kwargs())
        return self._aresp_client

    def _azure_kwargs(self) -> dict[str, Any]:
        import os

        kwargs = dict(self.client_kwargs)
        endpoint = kwargs.pop("azure_endpoint", None) or os.environ.get("AZURE_OPENAI_ENDPOINT")
        api_version = (
            kwargs.pop("api_version", None)
            or os.environ.get("OPENAI_API_VERSION")
            or self.DEFAULT_API_VERSION
        )
        out: dict[str, Any] = {
            "api_key": self._resolve_api_key(),
            "api_version": api_version,
            **kwargs,
        }
        if endpoint:
            out["azure_endpoint"] = endpoint
        return out

    def _build_client(self) -> Any:
        return self._import(self.sync_class)(**self._azure_kwargs())

    def _build_async_client(self) -> Any:
        return self._import(self.async_class)(**self._azure_kwargs())

    # Azure também expõe embeddings (deployment de text-embedding-*).
    # `task` ignorado (específico do Gemini); `batch_size` fatia em lotes (padrão 256).
    def embed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        return self._embed(texts, batch_size, opts)

    async def aembed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        return await self._aembed(texts, batch_size, opts)


class DeepSeekProvider(_OpenAICompatible):
    """DeepSeek (https://api-docs.deepseek.com): fala o dialeto ``chat.completions``
    da OpenAI num ``base_url`` próprio — mesma receita do OpenRouter, reusa o SDK
    ``openai`` (só troca a URL e a chave).

    Modelos atuais: ``deepseek-v4-flash``, ``deepseek-v4-pro`` (raciocínio) e
    ``deepseek-v4-flash-vision-exp`` (vision — usa o mesmo caminho de
    ``ImagePart`` do resto do `_OpenAICompatible`, nada especial aqui).

    Quirks tratadas:

    - **Sem JSON Schema estrito** (a doc diz que não há modo baseado em schema):
      `parse`/`aparse` vão direto pro JSON Object mode — mesmo path do fallback
      do Groq, sem tentar `json_schema` primeiro.
    - **Sem Responses API com MCP remoto** e **sem tools nativas**: a doc da
      Responses API do DeepSeek diz que só ``function`` é suportado e que
      ``web_search``/``file_search``/``code_interpreter``/``computer_use``/``mcp``
      são IGNORADOS — por isso `web_search()` & cia. levantam `UnsupportedError`
      (e `native_tool("deepseek", ...)` também: seria ignorado em silêncio).
    - **Sem endpoint de transcrição** (não documentado): bloqueado.
    - **Modo `thinking`** (`deepseek-v4-pro`/`-flash`) é campo fora do schema
      típado do SDK oficial da OpenAI — o SDK exige `extra_body` pra ele passar.
      Passe `extra={"thinking": {"type": "enabled", "reasoning_effort": "high"}}`
      (`reasoning_effort`: ``low``/``high``/``max``, aninhado em `thinking` na
      referência oficial da API) — o adapter empacota em `extra_body` sozinho.
      Nesse modo a API rejeita `temperature`/`top_p`/`presence_penalty`/
      `frequency_penalty` — não passe esses params junto.
    """
    name = "deepseek"
    env_key = "DEEPSEEK_API_KEY"
    sdk_module = "openai"
    sync_class = "OpenAI"
    async_class = "AsyncOpenAI"
    install_hint = 'pip install "jangada-ai[openai]"'
    supports_tool_strict = False
    supports_parse_helper = False
    supports_stream_usage = True  # doc do DeepSeek: stream_options.include_usage
    native_tool_passthrough = False  # built-ins são ignorados pela API (ver docstring)

    BASE_URL = "https://api.deepseek.com"

    def _build_client(self) -> Any:
        kwargs = {"base_url": self.BASE_URL, **self.client_kwargs}
        return self._import(self.sync_class)(api_key=self._resolve_api_key(), **kwargs)

    def _build_async_client(self) -> Any:
        kwargs = {"base_url": self.BASE_URL, **self.client_kwargs}
        return self._import(self.async_class)(api_key=self._resolve_api_key(), **kwargs)

    # `thinking` não faz parte do schema típado do SDK oficial da OpenAI — sem
    # isto, `client.chat.completions.create(thinking=...)` levanta TypeError.
    # O usuário só passa `extra={"thinking": {...}}` normalmente; reembalamos.
    def _kwargs(self, messages, params) -> dict[str, Any]:
        kw = super()._kwargs(messages, params)
        thinking = kw.pop("thinking", None)
        if thinking is not None:
            kw["extra_body"] = {**kw.get("extra_body", {}), "thinking": thinking}
        return kw

    # A doc do Responses API do DeepSeek lista "mcp" (e todos os built-ins) entre
    # os tipos de tool IGNORADOS (só `function` é suportado) — sem MCP server-side.
    def _responses_client(self) -> Any:
        raise UnsupportedError(
            "DeepSeek não tem Responses API com MCP remoto (só function tools).",
            provider=self.name,
        )

    _aresponses_client = _responses_client

    # Sem endpoint de transcrição documentado.
    def transcribe(self, audio: AudioPart, **opts) -> Completion:
        raise UnsupportedError("DeepSeek não tem endpoint de transcrição.", provider=self.name)

    async def atranscribe(self, audio: AudioPart, **opts) -> Completion:
        raise UnsupportedError("DeepSeek não tem endpoint de transcrição.", provider=self.name)

    # Sem JSON Schema estrito (a doc é explícita: "does not offer a schema-based
    # mode") — vai direto pro JSON Object mode, sem tentar json_schema primeiro
    # (evita um round-trip de erro que o fallback do Groq faz por precisar
    # detectar "não suportado" na mensagem de erro).
    def parse(self, messages, schema, **params) -> Completion:
        kw = self._json_object_kwargs(messages, schema, params)
        try:
            resp = self.client.chat.completions.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._finish_json_parse(resp, schema)

    async def aparse(self, messages, schema, **params) -> Completion:
        kw = self._json_object_kwargs(messages, schema, params)
        try:
            resp = await self.aclient.chat.completions.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._finish_json_parse(resp, schema)
