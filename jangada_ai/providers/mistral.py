"""Provider Mistral (SDK oficial ``mistralai``): texto, vision, streaming,
structured output (helper ``chat.parse``), function calling e embeddings.

O ``mistralai`` tem um único cliente ``Mistral`` que expõe tanto os métodos
síncronos (``chat.complete``/``chat.stream``/``embeddings.create``) quanto os
assíncronos (``chat.complete_async``/``chat.stream_async``) — por isso o cliente
async reusa a mesma instância (espelha a abordagem do Gemini com ``client.aio``).

A API de mensagens segue o dialeto da OpenAI (``role``/``content``, ``tool_calls``
com ``function.arguments`` em JSON-string), mas usamos o SDK nativo em vez do
``openai`` apontado para o ``base_url`` da Mistral.
"""
from __future__ import annotations

import base64
import json
import logging
import mimetypes
import pathlib
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import LLMError, ServerError, UnsupportedError, classify
from ..message import (
    AudioPart,
    Citation,
    Completion,
    EmbeddingResult,
    ImagePart,
    Message,
    OCRImage,
    OCRPage,
    OCRResult,
    ServerToolCall,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
)
from ..profiles import apply_profile
from .base import Provider

_log = logging.getLogger("jangada_ai")


# tools nativas (conectores) -> tipo nativo na Conversations API
_CONV_TOOL = {"web_search": "web_search", "code_execution": "code_interpreter",
              "image_generation": "image_generation", "file_search": "document_library"}
# nome do conector na resposta (tool.execution.name / usage.connectors) -> canônico
_CONV_CANON = {"web_search": "web_search", "web_search_premium": "web_search_premium",
               "code_interpreter": "code_execution", "image_generation": "image_generation",
               "document_library": "file_search"}
# chaves aceitas em `completion_args` (CompletionArgs do SDK); o resto é descartado
_COMPLETION_ARGS = ("stop", "presence_penalty", "frequency_penalty", "temperature",
                    "top_p", "max_tokens", "random_seed", "prediction",
                    "response_format", "tool_choice", "reasoning_effort")
_CONV_ID_KEY = "mistral_conversation_id"


def _function_spec(t: Any) -> dict[str, Any]:
    """`function` de uma tool no shape da Mistral. `Tool.strict=True` vira
    `strict: true` (campo do `Function` do SDK) com o schema no formato strict."""
    from ..tools import description_with_examples

    spec: dict[str, Any] = {"name": t.name, "description": description_with_examples(t),
                            "parameters": t.parameters}
    strict = getattr(t, "strict", None)
    if strict is not None:
        spec["strict"] = bool(strict)
        if strict:
            from ..tools import strict_schema

            spec["parameters"] = strict_schema(t.parameters, all_required=True)
    return spec


class MistralProvider(Provider):
    name = "mistral"
    env_key = "MISTRAL_API_KEY"

    # Tools nativas (conectores da Mistral): web_search (`premium=True` ->
    # web_search_premium), code_execution (code_interpreter), image_generation e
    # file_search (document_library, `stores` = library_ids). A doc é explícita: os
    # conectores NÃO funcionam no Chat Completions — só na Conversations/Agents API.
    # Com qualquer tool nativa, a chamada vai por `beta.conversations.start`.
    native_tool_kinds = frozenset(_CONV_TOOL)
    native_tool_passthrough = True

    # --- construção do cliente (lazy, import dentro do método) ---
    @staticmethod
    def _mistral_class() -> Any:
        # mistralai>=2 expõe `from mistralai.client import Mistral`; a v1 (e o
        # re-export da v2) expõem `from mistralai import Mistral`. Tentamos o
        # caminho compatível com as duas versões primeiro.
        try:
            from mistralai import Mistral

            return Mistral
        except ImportError:
            try:
                from mistralai.client import Mistral  # mistralai>=2

                return Mistral
            except ImportError as exc:  # pragma: no cover
                raise ImportError('Instale: pip install "jangada-ai[mistral]"') from exc

    def _build_client(self) -> Any:
        return self._mistral_class()(api_key=self._resolve_api_key(), **self.client_kwargs)

    # O SDK da Mistral tem um único client com métodos sync e *_async — reusa.
    def _build_async_client(self) -> Any:
        return self.client

    @property
    def aclient(self) -> Any:
        # respeita um cliente async injetado (testes / cliente customizado)
        if self._aclient is not None:
            return self._aclient
        self._check_loop()
        return self.client

    def _drop_loop_clients(self) -> None:
        # o async deste SDK mora no client sync: refaz os dois se fomos nós que criamos
        super()._drop_loop_clients()
        if self.__dict__.get("_client_owned"):
            self._client = None
            self.__dict__["_client_owned"] = False

    # --- tradução de mensagens (com vision e tools) ---
    def _msgs(self, messages) -> list[dict[str, Any]]:
        """Traduz a lista de mensagens para o formato chat da Mistral (dialeto
        OpenAI): resultado de ferramenta vira N mensagens ``role='tool'``."""
        out: list[dict[str, Any]] = []
        for m in messages:
            if isinstance(m.content, str):
                out.append({"role": m.role, "content": m.content})
                continue
            # resultados de ferramenta -> uma msg role='tool' por tool_call_id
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
                    "content": texto or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function",
                         "function": {"name": tc.name,
                                      "arguments": json.dumps(tc.args, ensure_ascii=False)}}
                        for tc in tool_calls
                    ],
                })
                continue
            # conteúdo multimodal (texto + imagem). Mistral (Pixtral) usa
            # chunks {"type": "image_url", "image_url": "<data uri>"}.
            parts: list[dict[str, Any]] = []
            for p in m.content:
                if isinstance(p, TextPart):
                    parts.append({"type": "text", "text": p.text})
                elif isinstance(p, ImagePart):
                    parts.append({"type": "image_url", "image_url": p.data_uri})
            out.append({"role": m.role, "content": parts})
        return out

    def _format_tools(self, tools) -> list[dict[str, Any]]:
        from ..tools import split_tools

        funcs, natives = split_tools(tools)
        if natives:
            raise UnsupportedError(
                "tools nativas da Mistral só funcionam em complete/acomplete (vão pela "
                "Conversations API; sem streaming nem parse aqui).", provider=self.name)
        return [{"type": "function", "function": _function_spec(t)} for t in funcs]

    # canonical -> nativo. Mistral não tem top_k; usa `random_seed` (não `seed`).
    def _translate(self, params) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k in ("top_k", "tools", "tool_choice", "parallel_tool_calls",
                                  "mcp_servers"):
                continue
            if k == "seed":
                out["random_seed"] = v
            else:
                out[k] = v  # temperature, max_tokens, top_p, stop passam direto
        return out

    def _kwargs(self, messages, params) -> dict[str, Any]:
        native = self._translate(params)
        native, avisos = apply_profile(self.name, self.model, native, profile_model=getattr(self, "profile_model", None))
        for aviso in avisos:
            _log.debug("profile: %s", aviso)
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
                    if tc not in ("auto", "none", "any", "required") else tc
                )
            if params.get("parallel_tool_calls") is not None:
                kw["parallel_tool_calls"] = params["parallel_tool_calls"]
        return kw

    def _guard_mcp(self, params) -> None:
        if params.get("mcp_servers"):
            raise UnsupportedError(
                "MCP server-side não é suportado no provider 'mistral'. Use os "
                "conectores nativos da Mistral diretamente, ou Anthropic/OpenAI/Groq "
                "para MCP remoto por URL.", provider=self.name)

    @staticmethod
    def _text_of(content: Any) -> str:
        """content pode ser str ou lista de chunks; extrai o texto."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            partes = []
            for c in content:
                t = getattr(c, "text", None)
                if t is None and isinstance(c, dict):
                    t = c.get("text")
                if t:
                    partes.append(t)
            return "".join(partes)
        return content or ""

    def _completion(self, resp, parsed=None) -> Completion:
        try:
            return self._build_completion(resp, parsed)
        except LLMError:
            raise
        except Exception as e:  # shape inesperado nunca escapa cru
            raise classify(e, self.name, request=True) from e

    def _build_completion(self, resp, parsed=None) -> Completion:
        choices = getattr(resp, "choices", None)
        if not choices or getattr(choices[0], "message", None) is None:
            raise ServerError(
                f"[{self.name}] resposta sem choices/mensagem", provider=self.name)
        choice = choices[0]
        msg = choice.message
        usage = None
        u = getattr(resp, "usage", None)
        if u is not None:
            usage = {
                "input_tokens": getattr(u, "prompt_tokens", None),
                "output_tokens": getattr(u, "completion_tokens", None),
            }
        tool_calls = []
        for tc in getattr(msg, "tool_calls", None) or []:
            raw_args = tc.function.arguments
            meta: dict[str, Any] = {}
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args or "{}")
                    if not isinstance(args, dict):
                        raise TypeError("arguments não é um objeto JSON")
                except (json.JSONDecodeError, TypeError) as exc:
                    # não vira {} em silêncio: o bruto fica no metadata
                    _log.debug("tool_call %r com arguments inválido: %r (%s)",
                               tc.function.name, raw_args, exc)
                    args, meta = {}, {"raw_arguments": raw_args, "args_error": True}
            else:
                args = raw_args or {}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args, metadata=meta))
        return Completion(
            text=self._text_of(getattr(msg, "content", "")),
            model=self.model,
            provider=self.name,
            raw=resp,
            usage=usage,
            parsed=parsed,
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None),  # "stop"/"length"/"tool_calls"
        )

    def _finish_parse(self, resp) -> Completion:
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        comp.parsed = getattr(resp.choices[0].message, "parsed", None)
        return comp

    # --- Conversations API (tools nativas / conectores) ---
    @staticmethod
    def _has_native(params) -> bool:
        from ..native_tools import NativeTool

        return any(isinstance(t, NativeTool) for t in params.get("tools") or [])

    def _conv_tool(self, nt: Any) -> Any:
        if nt.kind == "native":
            return nt.spec
        opts = nt.opts_for(self.name)
        recusa = [k for k in ("allowed_domains", "blocked_domains", "container", "files")
                  if opts.get(k)]
        if recusa:
            raise UnsupportedError(
                f"conector '{nt.kind}' da Mistral não aceita {', '.join(recusa)}. Use "
                "native_tool('mistral', {...}) com tool_configuration se precisar.",
                provider=self.name)
        for k in ("max_uses", "user_location", "top_k", "filter"):
            if opts.get(k) is not None:
                _log.debug("mistral: opção %r de %s ignorada (sem equivalente)", k, nt.kind)
        tipo = _CONV_TOOL[nt.kind]
        if nt.kind == "web_search" and opts.get("premium"):
            tipo = "web_search_premium"
        spec: dict[str, Any] = {"type": tipo}
        if nt.kind == "file_search":
            if not opts.get("stores"):
                raise UnsupportedError(
                    "file_search na Mistral (document_library) exige stores=[library_id, ...].",
                    provider=self.name)
            spec["library_ids"] = list(opts["stores"])
        if opts.get("tool_configuration") is not None:
            spec["tool_configuration"] = opts["tool_configuration"]
        return spec

    def _conv_entries(self, messages) -> tuple[str, list[dict[str, Any]], str | None]:
        """Histórico da jangada -> (instructions, entries, conversation_id).

        Se o último assistant carrega `mistral_conversation_id` (turno anterior feito
        com `store=True`), devolve só as entradas NOVAS depois dele + o id (append)."""
        system = "\n".join(
            t for m in messages if m.role == "system"
            for t in [m.content if isinstance(m.content, str) else "".join(
                p.text for p in m.content if isinstance(p, TextPart))] if t)
        convo = [m for m in messages if m.role != "system"]
        conv_id = None
        inicio = 0
        for i in range(len(convo) - 1, -1, -1):
            m = convo[i]
            cid = (getattr(m, "metadata", None) or {}).get(_CONV_ID_KEY)
            if m.role == "assistant" and cid:
                conv_id, inicio = cid, i + 1
                break
        entries: list[dict[str, Any]] = []
        for m in convo[inicio:]:
            if isinstance(m.content, str):
                entries.append({"type": "message.input", "role":
                                "assistant" if m.role == "assistant" else "user",
                                "content": m.content})
                continue
            results = [p for p in m.content if isinstance(p, ToolResultPart)]
            if results:
                for p in results:
                    entries.append({"type": "function.result", "tool_call_id": p.tool_call_id,
                                    "result": f"[erro] {p.content}" if p.is_error else p.content})
                continue
            texto = "".join(p.text for p in m.content if isinstance(p, TextPart))
            calls = [p for p in m.content if isinstance(p, ToolCallPart)]
            if m.role == "assistant":
                if texto:
                    entries.append({"type": "message.input", "role": "assistant",
                                    "content": texto})
                for c in calls:
                    entries.append({"type": "function.call", "tool_call_id": c.id,
                                    "name": c.name,
                                    "arguments": json.dumps(c.args, ensure_ascii=False)})
                continue
            chunks: list[dict[str, Any]] = []
            for p in m.content:
                if isinstance(p, TextPart):
                    chunks.append({"type": "text", "text": p.text})
                elif isinstance(p, ImagePart):
                    chunks.append({"type": "image_url", "image_url": p.data_uri})
            entries.append({"type": "message.input", "role": "user", "content": chunks})
        return system, entries, conv_id

    def _conv_kwargs(self, messages, params) -> tuple[dict[str, Any], str | None]:
        from ..tools import split_tools

        funcs, natives = split_tools(params.get("tools") or [])
        native = self._translate(params)
        native, avisos = apply_profile(self.name, self.model, native,
                                       profile_model=getattr(self, "profile_model", None))
        for aviso in avisos:
            _log.debug("profile: %s", aviso)
        system, entries, conv_id = self._conv_entries(messages)
        tools: list[Any] = [{"type": "function", "function": _function_spec(t)} for t in funcs]
        tools.extend(self._conv_tool(nt) for nt in natives)
        args = {k: native.pop(k) for k in list(native) if k in _COMPLETION_ARGS}
        tc = params.get("tool_choice")
        if tc is not None:
            args["tool_choice"] = tc if tc in ("auto", "none", "any", "required") else {
                "type": "function", "function": {"name": tc}}
        if params.get("parallel_tool_calls") is not None:
            # CompletionArgs da Conversations API não tem o campo: descartado
            _log.debug("mistral (conversations): parallel_tool_calls não suportado — descartado")
        store = native.pop("store", False)
        kw: dict[str, Any] = {"inputs": entries, "store": store, "tools": tools}
        for k in ("handoff_execution", "guardrails", "metadata", "name", "description"):
            if k in native:
                kw[k] = native.pop(k)
        if native:
            _log.debug("mistral (conversations): params ignorados %s", sorted(native))
        if args:
            kw["completion_args"] = args
        if conv_id and store:
            kw["conversation_id"] = conv_id
            kw.pop("tools")  # append herda tools/instructions da conversa
            return kw, conv_id
        kw["model"] = self.model
        if system:
            kw["instructions"] = system
        return kw, None

    def _conv_completion(self, resp, store: bool) -> Completion:
        try:
            return self._build_conv_completion(resp, store)
        except LLMError:
            raise
        except Exception as e:
            raise classify(e, self.name, request=True) from e

    def _build_conv_completion(self, resp, store: bool) -> Completion:
        outputs = getattr(resp, "outputs", None)
        if outputs is None:
            raise ServerError(f"[{self.name}] resposta da Conversations API sem outputs",
                              provider=self.name)
        partes: list[str] = []
        citations: list[Citation] = []
        server_calls: list[ServerToolCall] = []
        tool_calls: list[ToolCall] = []
        reqs: dict[str, int] = {}
        vistos: set[str] = set()
        for out in outputs:
            tipo = getattr(out, "type", None)
            if tipo == "tool.execution":
                bruto = getattr(out, "name", "") or ""
                nome = str(getattr(bruto, "value", bruto))
                canon = _CONV_CANON.get(nome, nome)
                reqs[canon] = reqs.get(canon, 0) + 1
                raw_args = getattr(out, "arguments", None)
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args else raw_args
                except json.JSONDecodeError:
                    args = raw_args
                server_calls.append(ServerToolCall(type=canon, input=args,
                                                   output=getattr(out, "info", None),
                                                   id=getattr(out, "id", None)))
            elif tipo == "function.call":
                raw = getattr(out, "arguments", None)
                meta: dict[str, Any] = {}
                if isinstance(raw, str):
                    try:
                        args = json.loads(raw or "{}")
                        if not isinstance(args, dict):
                            raise TypeError("arguments não é um objeto JSON")
                    except (json.JSONDecodeError, TypeError):
                        args, meta = {}, {"raw_arguments": raw, "args_error": True}
                else:
                    args = dict(raw or {})
                tool_calls.append(ToolCall(id=out.tool_call_id, name=out.name, args=args,
                                           metadata=meta))
            elif tipo == "message.output":
                content = getattr(out, "content", None)
                if isinstance(content, str):
                    partes.append(content)
                    continue
                for ch in content or []:
                    ct = getattr(ch, "type", None)
                    if ct == "text":
                        partes.append(getattr(ch, "text", "") or "")
                    elif ct == "tool_reference":
                        url = getattr(ch, "url", None)
                        chave = url or getattr(ch, "title", None) or ""
                        if chave in vistos:
                            continue
                        vistos.add(chave)
                        ferramenta = getattr(ch, "tool", None)
                        citations.append(Citation(
                            url=url, title=getattr(ch, "title", None),
                            cited_text=getattr(ch, "description", None),
                            source=str(getattr(ferramenta, "value", ferramenta) or "web")))
                    elif ct == "tool_file":
                        server_calls.append(ServerToolCall(
                            type=_CONV_CANON.get(str(getattr(getattr(ch, "tool", ""), "value",
                                                              getattr(ch, "tool", ""))), "file"),
                            output={"file_id": getattr(ch, "file_id", None),
                                    "file_name": getattr(ch, "file_name", None),
                                    "file_type": getattr(ch, "file_type", None)}))
        usage = None
        u = getattr(resp, "usage", None)
        if u is not None:
            usage = {"input_tokens": getattr(u, "prompt_tokens", None),
                     "output_tokens": getattr(u, "completion_tokens", None)}
            conn_tokens = getattr(u, "connector_tokens", None)
            if isinstance(conn_tokens, int) and conn_tokens:
                usage["connector_tokens"] = conn_tokens
            connectors = getattr(u, "connectors", None)
            if isinstance(connectors, dict) and connectors:
                # contagem oficial por conector (prevalece sobre a contagem das saídas)
                reqs = {_CONV_CANON.get(k, k): int(v) for k, v in connectors.items()
                        if isinstance(v, (int, float)) and v}
            if reqs:
                usage["server_tool_requests"] = reqs
        meta: dict[str, Any] = {}
        cid = getattr(resp, "conversation_id", None)
        if store and cid:
            meta[_CONV_ID_KEY] = cid
        return Completion(
            text="".join(partes), model=self.model, provider=self.name, raw=resp,
            usage=usage, tool_calls=tool_calls,
            finish_reason="tool_calls" if tool_calls else "stop",
            citations=citations, server_tool_calls=server_calls, metadata=meta)

    def _conv_complete(self, messages, params) -> Completion:
        kw, conv_id = self._conv_kwargs(messages, params)
        conv = self.client.beta.conversations
        try:
            resp = conv.append(**kw) if conv_id else conv.start(**kw)
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._conv_completion(resp, bool(kw.get("store")))

    async def _aconv_complete(self, messages, params) -> Completion:
        kw, conv_id = self._conv_kwargs(messages, params)
        conv = self.aclient.beta.conversations
        try:
            resp = await (conv.append_async(**kw) if conv_id else conv.start_async(**kw))
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._conv_completion(resp, bool(kw.get("store")))

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        self._guard_mcp(params)
        if self._has_native(params):
            return self._conv_complete(messages, params)
        try:
            resp = self.client.chat.complete(**self._kwargs(messages, params))
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._completion(resp)

    async def acomplete(self, messages, **params) -> Completion:
        self._guard_mcp(params)
        if self._has_native(params):
            return await self._aconv_complete(messages, params)
        try:
            resp = await self.aclient.chat.complete_async(**self._kwargs(messages, params))
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._completion(resp)

    # --- structured (helper nativo chat.parse, aceita Pydantic direto) ---
    def parse(self, messages, schema, **params) -> Completion:
        try:
            resp = self.client.chat.parse(response_format=schema, **self._kwargs(messages, params))
        except Exception as e:
            raise classify(e, self.name) from e
        return self._finish_parse(resp)

    async def aparse(self, messages, schema, **params) -> Completion:
        try:
            resp = await self.aclient.chat.parse_async(
                response_format=schema, **self._kwargs(messages, params))
        except Exception as e:
            raise classify(e, self.name) from e
        return self._finish_parse(resp)

    # --- streaming (chat.stream -> eventos com .data.choices[0].delta.content) ---
    def _delta(self, event) -> str | None:
        choices = getattr(getattr(event, "data", None), "choices", None)
        if not choices:  # chunk só de usage/keep-alive
            return None
        delta = getattr(getattr(choices[0], "delta", None), "content", None)
        return self._text_of(delta) if delta else None

    def stream(self, messages, **params) -> Iterator[str]:
        resp = None
        try:
            resp = self.client.chat.stream(**self._kwargs(messages, params))
            for event in resp:
                delta = self._delta(event)
                if delta:
                    yield delta
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        finally:
            close = getattr(resp, "close", None)
            if callable(close):  # consumidor abandonou a iteração: libera a conexão
                try:
                    close()
                except Exception:  # pragma: no cover
                    pass

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        resp = None
        try:
            resp = await self.aclient.chat.stream_async(**self._kwargs(messages, params))
            async for event in resp:
                delta = self._delta(event)
                if delta:
                    yield delta
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        finally:
            close = getattr(resp, "aclose", None) or getattr(resp, "close", None)
            if callable(close):
                try:
                    r = close()
                    if hasattr(r, "__await__"):
                        await r
                except Exception:  # pragma: no cover
                    pass

    # --- embeddings (mistral-embed; `task` é ignorado — sem task_type na Mistral) ---
    # `batch_size` fatia em lotes (padrão 128): a API limita inputs/tokens por req.
    _EMBED_BATCH = 128

    def _embed_size(self, batch_size: int | None) -> int:
        if batch_size is None:
            return self._EMBED_BATCH
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError(f"batch_size deve ser um inteiro >= 1 (recebido: {batch_size!r}).")
        return batch_size

    @staticmethod
    def _embed_out(vectors, tokens: int, responses: list) -> EmbeddingResult:
        usage = {"input_tokens": tokens} if tokens else None
        return EmbeddingResult(vectors, usage=usage,
                               raw=responses[0] if len(responses) == 1 else responses)

    @staticmethod
    def _embed_tokens(resp) -> int:
        u = getattr(resp, "usage", None)
        v = getattr(u, "prompt_tokens", None) or getattr(u, "total_tokens", None)
        return v if isinstance(v, int) else 0

    def embed(self, texts: list[str], *, task: str | None = None, batch_size: int | None = None, **opts) -> list[list[float]]:
        size = self._embed_size(batch_size)
        vectors: list[list[float]] = []
        tokens, responses = 0, []
        for i in range(0, len(texts), size):
            try:
                resp = self.client.embeddings.create(
                    model=self.model, inputs=texts[i : i + size], **opts)
                vectors.extend(d.embedding for d in resp.data)
            except Exception as e:
                raise classify(e, self.name, request=True) from e
            tokens += self._embed_tokens(resp)
            responses.append(resp)
        return self._embed_out(vectors, tokens, responses)

    async def aembed(self, texts: list[str], *, task: str | None = None, batch_size: int | None = None, **opts) -> list[list[float]]:
        size = self._embed_size(batch_size)
        vectors: list[list[float]] = []
        tokens, responses = 0, []
        for i in range(0, len(texts), size):
            try:
                resp = await self.aclient.embeddings.create_async(
                    model=self.model, inputs=texts[i : i + size], **opts)
                vectors.extend(d.embedding for d in resp.data)
            except Exception as e:
                raise classify(e, self.name, request=True) from e
            tokens += self._embed_tokens(resp)
            responses.append(resp)
        return self._embed_out(vectors, tokens, responses)

    # --- transcrição de áudio (Voxtral; endpoint audio.transcriptions) ---
    def _audio_completion(self, resp, audio: AudioPart) -> Completion:
        usage = None
        u = getattr(resp, "usage", None)
        secs = None
        if u is not None:
            secs = getattr(u, "audio_seconds", None) or getattr(u, "seconds", None)
        if secs is None:
            secs = audio.duration
        if secs is not None:
            usage = {"audio_seconds": float(secs)}
        text = resp if isinstance(resp, str) else getattr(resp, "text", "") or ""
        return Completion(text=text, model=self.model, provider=self.name, raw=resp, usage=usage)

    def transcribe(self, audio: AudioPart, **opts) -> Completion:
        try:
            resp = self.client.audio.transcriptions.complete(
                model=self.model,
                file={"file_name": audio.name, "content": audio.data},
                **opts,
            )
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._audio_completion(resp, audio)

    async def atranscribe(self, audio: AudioPart, **opts) -> Completion:
        try:
            resp = await self.aclient.audio.transcriptions.complete_async(
                model=self.model,
                file={"file_name": audio.name, "content": audio.data},
                **opts,
            )
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._audio_completion(resp, audio)

    # --- OCR / Document AI (ocr.process) ---
    @staticmethod
    def _ocr_from_bytes(data: bytes, mime: str, name: str) -> dict[str, Any]:
        uri = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        if mime.startswith("image/"):
            return {"type": "image_url", "image_url": uri}
        return {"type": "document_url", "document_url": uri, "document_name": name}

    def _ocr_document(self, source: Any) -> dict[str, Any]:
        """Resolve a fonte do OCR num objeto ``document`` da API.

        Aceita: dict pronto (escape hatch), URL (http/https), caminho de arquivo,
        bytes (PDF por padrão), ou um ``ImagePart`` da jangada.
        """
        if isinstance(source, dict):
            return source
        if isinstance(source, ImagePart):
            return {"type": "image_url", "image_url": source.data_uri}
        if isinstance(source, bytes):
            return self._ocr_from_bytes(source, "application/pdf", "document")
        if isinstance(source, (str, pathlib.Path)):
            s = str(source)
            if s.startswith(("http://", "https://")):
                return {"type": "document_url", "document_url": s}
            p = pathlib.Path(s)
            mime = mimetypes.guess_type(s)[0] or "application/pdf"
            return self._ocr_from_bytes(p.read_bytes(), mime, p.name)
        raise UnsupportedError(
            "Fonte de OCR inválida: passe URL, caminho, bytes, ImagePart ou um dict "
            "no formato `document` da API.", provider=self.name)

    def _ocr_kwargs(self, source, pages, include_images, opts) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "model": self.model,
            "document": self._ocr_document(source),
            "include_image_base64": include_images,
            **opts,
        }
        if pages is not None:
            kw["pages"] = pages
        return kw

    def _ocr_result(self, resp) -> OCRResult:
        pages: list[OCRPage] = []
        for pg in getattr(resp, "pages", None) or []:
            imgs = [
                OCRImage(
                    id=getattr(im, "id", ""),
                    top_left_x=getattr(im, "top_left_x", None),
                    top_left_y=getattr(im, "top_left_y", None),
                    bottom_right_x=getattr(im, "bottom_right_x", None),
                    bottom_right_y=getattr(im, "bottom_right_y", None),
                    base64=getattr(im, "image_base64", None),
                )
                for im in (getattr(pg, "images", None) or [])
            ]
            dim = getattr(pg, "dimensions", None)
            dimensions = None
            if dim is not None:
                dimensions = {
                    "dpi": getattr(dim, "dpi", None),
                    "height": getattr(dim, "height", None),
                    "width": getattr(dim, "width", None),
                }
            pages.append(OCRPage(
                index=getattr(pg, "index", len(pages)),
                markdown=getattr(pg, "markdown", "") or "",
                images=imgs,
                dimensions=dimensions,
            ))
        usage = None
        ui = getattr(resp, "usage_info", None)
        n = getattr(ui, "pages_processed", None) if ui is not None else None
        if n is None:
            n = len(pages)
        if n:
            usage = {"pages": n}
        return OCRResult(
            text="\n\n".join(p.markdown for p in pages),
            pages=pages,
            model=self.model,
            provider=self.name,
            raw=resp,
            usage=usage,
        )

    def ocr(self, source, *, pages=None, include_images=False, **opts) -> OCRResult:
        try:
            resp = self.client.ocr.process(
                **self._ocr_kwargs(source, pages, include_images, opts))
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._ocr_result(resp)

    async def aocr(self, source, *, pages=None, include_images=False, **opts) -> OCRResult:
        try:
            resp = await self.aclient.ocr.process_async(
                **self._ocr_kwargs(source, pages, include_images, opts))
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._ocr_result(resp)
