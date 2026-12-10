"""Provider AWS Bedrock (boto3 ``bedrock-runtime``) via Converse API.

A Converse API é a interface unificada do Bedrock para chat: mensagens
multi-turno, vision e *tool use* — funciona com Claude, Llama, Mistral, Nova
etc. sem mudar o shape do payload. O SDK (`boto3`) é **síncrono**; a paridade
async sai de ``asyncio.to_thread`` (não há cliente async oficial).

Credenciais: a cadeia padrão do boto3 (variáveis `AWS_ACCESS_KEY_ID`/
`AWS_SECRET_ACCESS_KEY`, perfil `~/.aws/credentials`, role da instância...).
Região via `AWS_REGION`/`AWS_DEFAULT_REGION` ou `region_name=` no construtor.
Structured output usa *tool-forcing* (mesma estratégia do Anthropic).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import (
    LLMError,
    OutputValidationError,
    ProviderError,
    ServerError,
    UnsupportedError,
    classify,
)
from ..message import (
    Citation,
    Completion,
    ImagePart,
    Message,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
    ServerToolCall,
)
from ..profiles import apply_profile
from .base import Provider

_log = logging.getLogger("jangada_ai")

# Campos de nível superior do Converse que o usuário pode passar via `extra=`
# (vão direto no payload, fora do inferenceConfig).
_CONVERSE_TOPLEVEL = (
    "additionalModelRequestFields", "additionalModelResponseFieldPaths",
    "guardrailConfig", "promptVariables", "requestMetadata", "performanceConfig",
    "serviceTier",
)


# Tools de SISTEMA do Amazon Nova (executadas pela AWS; doc: Nova user guide
# "Web Grounding" e "Code library > Built-in tool: Code Interpreter"). Canônico ->
# (nome do systemTool, regex dos modelos que suportam). Só perfis de inferência
# dos EUA (`us.amazon.nova-...`); permissão IAM `bedrock:InvokeTool`.
_SYSTEM_TOOLS = {
    "web_search": ("nova_grounding", re.compile(r"nova-(premier|2)", re.I)),
    "code_execution": ("nova_code_interpreter", re.compile(r"nova-2", re.I)),
}
_SYSTEM_TOOL_CANON = {nome: canon for canon, (nome, _) in _SYSTEM_TOOLS.items()}


def _system_text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.text for p in content or [] if isinstance(p, TextPart))


class BedrockProvider(Provider):
    name = "bedrock"
    env_key = None  # boto3 resolve credenciais pela cadeia padrão (env/perfil/role)
    # tools nativas: `nova_grounding` (web_search) e `nova_code_interpreter`
    # (code_execution), só nos modelos Amazon Nova; `native_tool("bedrock",
    # {"systemTool": {...}})` entra cru no toolConfig.
    native_tool_kinds = frozenset(_SYSTEM_TOOLS)
    native_tool_passthrough = True

    # --- clientes (boto3 é sync; o async reusa o mesmo client em to_thread) ---
    def _build_client(self) -> Any:
        try:
            import boto3
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[bedrock]"') from exc
        kwargs = dict(self.client_kwargs)
        kwargs.setdefault(
            "region_name",
            os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"),
        )
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return boto3.client("bedrock-runtime", **clean)

    def _build_async_client(self) -> Any:
        return self.client  # mesmo client; async via asyncio.to_thread

    # --- tradução de mensagens (Converse: system separado; blocos por tipo) ---
    def _content(self, content) -> list[dict[str, Any]]:
        if isinstance(content, str):
            # o Converse rejeita bloco {"text": ""}; um espaço mantém o turno válido
            return [{"text": content or " "}]
        blocks: list[dict[str, Any]] = []
        for p in content:
            if isinstance(p, TextPart):
                if p.text:
                    blocks.append({"text": p.text})
            elif isinstance(p, ImagePart):
                fmt = p.mime_type.split("/")[-1].lower()
                if fmt == "jpg":
                    fmt = "jpeg"
                blocks.append({"image": {"format": fmt, "source": {"bytes": p.data}}})
            elif isinstance(p, ToolCallPart):
                blocks.append({"toolUse": {"toolUseId": p.id, "name": p.name, "input": p.args}})
            elif isinstance(p, ToolResultPart):
                blocks.append({
                    "toolResult": {
                        "toolUseId": p.tool_call_id,
                        "content": [{"text": p.content or " "}],
                        **({"status": "error"} if p.is_error else {}),
                    }
                })
        return blocks

    def _split(self, messages) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        system = [
            {"text": t}
            for m in messages
            if m.role == "system" and (t := _system_text(m.content))
        ]
        # role 'tool' (resultados) vira mensagem 'user' com blocos toolResult
        convo = [
            {"role": "assistant" if m.role == "assistant" else "user",
             "content": self._content(m.content)}
            for m in messages
            if m.role != "system"
        ]
        return system, convo

    # canonical -> inferenceConfig. top_k/seed não existem no Converse padrão
    # (top_k vai por additionalModelRequestFields no extra=, se o modelo aceitar).
    _INFERENCE = {"max_tokens": "maxTokens", "temperature": "temperature",
                  "top_p": "topP", "stop": "stopSequences"}

    def _translate(self, params) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k not in self._INFERENCE:
                continue
            key = self._INFERENCE[k]
            out[key] = [v] if key == "stopSequences" and isinstance(v, str) else v
        return out

    def _system_tool(self, nt: Any) -> dict[str, Any]:
        if nt.kind == "native":
            return nt.spec
        nome, modelos = _SYSTEM_TOOLS[nt.kind]
        if not modelos.search(self.model):
            raise UnsupportedError(
                f"{nt.kind} no Bedrock é a tool de sistema '{nome}' do Amazon Nova "
                f"(modelos que casam {modelos.pattern!r}, perfis us.*); '{self.model}' "
                "não suporta. As server tools da Anthropic não existem no Bedrock.",
                provider=self.name)
        opts = nt.opts_for(self.name)
        recusa = [k for k in ("allowed_domains", "blocked_domains", "container", "files")
                  if opts.get(k)]
        if recusa:
            raise UnsupportedError(
                f"'{nome}' não aceita {', '.join(recusa)} (sem opções no Converse).",
                provider=self.name)
        for k in ("max_uses", "user_location"):
            if opts.get(k) is not None:
                _log.debug("bedrock: opção %r de %s ignorada (sem equivalente)", k, nt.kind)
        return {"systemTool": {"name": nome}}

    def _tool_config(self, tools, tool_choice) -> dict[str, Any]:
        from ..tools import description_with_examples, split_tools

        funcs, natives = split_tools(tools)
        specs: list[dict[str, Any]] = [
            {"toolSpec": {"name": t.name, "description": description_with_examples(t) or t.name,
                          "inputSchema": {"json": t.parameters}}}
            for t in funcs
        ]
        specs.extend(self._system_tool(nt) for nt in natives)
        cfg: dict[str, Any] = {"tools": specs}
        if tool_choice is not None:
            if tool_choice == "auto":
                cfg["toolChoice"] = {"auto": {}}
            elif tool_choice in ("required", "any"):
                cfg["toolChoice"] = {"any": {}}
            elif tool_choice != "none":  # nome de função (Converse não tem 'none')
                cfg["toolChoice"] = {"tool": {"name": tool_choice}}
        return cfg

    def _kwargs(self, messages, params) -> dict[str, Any]:
        system, convo = self._split(messages)
        native = self._translate(params)
        native, avisos = apply_profile(self.name, self.model, native, profile_model=getattr(self, "profile_model", None))
        for aviso in avisos:
            _log.debug("profile: %s", aviso)
        kw: dict[str, Any] = {"modelId": self.model, "messages": convo}
        for campo in _CONVERSE_TOPLEVEL:  # vindos de extra= (ex.: top_k, guardrail)
            if params.get(campo) is not None:
                kw[campo] = params[campo]
        if system:
            kw["system"] = system
        if native:
            kw["inferenceConfig"] = native
        # Converse não tem toolChoice 'none': o equivalente é não enviar as tools.
        # (Se o histórico já tem toolUse/toolResult, a API exige toolConfig — mantém.)
        tem_tool_no_historico = any(
            "toolUse" in b or "toolResult" in b for m in convo for b in m["content"])
        if params.get("tools") and (
                params.get("tool_choice") != "none" or tem_tool_no_historico):
            kw["toolConfig"] = self._tool_config(params["tools"], params.get("tool_choice"))
        if params.get("mcp_servers"):
            from ..errors import UnsupportedError

            raise UnsupportedError(
                "Bedrock não suporta MCP server-side pela jangada. Use MCPClient/run_agent "
                "(client-side) ou os providers Anthropic/OpenAI/Groq.", provider=self.name)
        return kw

    def _completion(self, resp, parsed=None) -> Completion:
        try:
            return self._build_completion(resp, parsed)
        except LLMError:
            raise
        except Exception as e:  # shape inesperado nunca escapa como erro nativo
            raise ProviderError(
                f"[{self.name}] resposta em formato inesperado: {type(e).__name__}: {e}",
                provider=self.name, original=e) from e

    def _build_completion(self, resp, parsed=None) -> Completion:
        out = ((resp or {}).get("output") or {}).get("message")
        if not out:
            raise ServerError(f"[{self.name}] resposta sem mensagem de saída.",
                              provider=self.name)
        content = out.get("content") or []
        partes: list[str] = []
        citations: list[Citation] = []
        server_calls: list[ServerToolCall] = []
        tool_calls: list[ToolCall] = []
        reqs: dict[str, int] = {}
        por_id: dict[str, ServerToolCall] = {}
        for b in content:
            if b.get("text"):
                partes.append(b["text"])
            cc = b.get("citationsContent")
            if cc:
                # dois shapes documentados: {"content": [...], "citations": [...]}
                # (API reference) e lista direta de citations (guia do Nova 2)
                lista = cc if isinstance(cc, list) else (cc.get("citations") or [])
                if isinstance(cc, dict):
                    for sub in cc.get("content") or []:
                        if sub.get("text"):
                            partes.append(sub["text"])
                for c in lista:
                    web = ((c or {}).get("location") or {}).get("web") or {}
                    if web.get("url") or c.get("title"):
                        citations.append(Citation(url=web.get("url"), title=c.get("title"),
                                                  source="web"))
            tu = b.get("toolUse")
            if tu:
                canon = _SYSTEM_TOOL_CANON.get(tu.get("name"))
                if canon:  # executada pela AWS: informativo, não é tool call do usuário
                    reqs[canon] = reqs.get(canon, 0) + 1
                    sc = ServerToolCall(type=canon, input=tu.get("input"),
                                        id=tu.get("toolUseId"))
                    server_calls.append(sc)
                    por_id[tu.get("toolUseId")] = sc
                else:
                    tool_calls.append(ToolCall(id=tu["toolUseId"], name=tu["name"],
                                               args=dict(tu.get("input") or {})))
            tr = b.get("toolResult")
            if tr and tr.get("toolUseId") in por_id:
                por_id[tr["toolUseId"]].output = tr.get("content")
        text = "".join(partes)
        usage = None
        u = resp.get("usage")
        if u:
            cache_read = u.get("cacheReadInputTokens") or 0
            cache_write = u.get("cacheWriteInputTokens") or 0
            # contrato: input_tokens = TOTAL de input (o Converse reporta o cache à parte)
            usage = {"input_tokens": (u.get("inputTokens") or 0) + cache_read + cache_write,
                     "output_tokens": u.get("outputTokens")}
            if cache_read:
                usage["cache_read_tokens"] = cache_read
            if cache_write:
                usage["cache_write_tokens"] = cache_write
            if reqs:
                usage["server_tool_requests"] = reqs
        stop = resp.get("stopReason")
        finish = "length" if stop == "max_tokens" else stop  # normaliza p/ "length"
        return Completion(
            text=text, model=self.model, provider=self.name, raw=resp, usage=usage,
            parsed=parsed, tool_calls=tool_calls, finish_reason=finish,
            citations=citations, server_tool_calls=server_calls,
        )

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        kw = self._kwargs(messages, params)
        try:
            resp = self.client.converse(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    async def acomplete(self, messages, **params) -> Completion:
        return await asyncio.to_thread(self.complete, messages, **params)

    # --- structured (tool-forcing) ---
    def _parse_kwargs(self, messages, schema, params) -> dict[str, Any]:
        kw = self._kwargs(messages, params)
        kw["toolConfig"] = {
            "tools": [{"toolSpec": {
                "name": "extract",
                "description": f"Retorne um objeto {schema.__name__} estruturado.",
                "inputSchema": {"json": schema.model_json_schema()},
            }}],
            "toolChoice": {"tool": {"name": "extract"}},
        }
        return kw

    def _parse_tool(self, resp, schema) -> Completion:
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        tu = next(
            (b["toolUse"] for b in resp["output"]["message"].get("content") or []
             if "toolUse" in b), None)
        if tu is None:
            raise OutputValidationError(
                f"[{self.name}] o modelo não devolveu o objeto estruturado "
                f"(stopReason={comp.finish_reason!r}): {comp.text[:200]!r}", provider=self.name)
        comp.text = json.dumps(tu["input"], ensure_ascii=False)
        comp.parsed = schema.model_validate(tu["input"])
        comp.tool_calls = []  # structured output não é uma tool call do usuário
        return comp

    def parse(self, messages, schema, **params) -> Completion:
        kw = self._parse_kwargs(messages, schema, params)
        try:
            resp = self.client.converse(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._parse_tool(resp, schema)

    async def aparse(self, messages, schema, **params) -> Completion:
        return await asyncio.to_thread(self.parse, messages, schema, **params)

    # --- streaming (converse_stream: eventos contentBlockDelta) ---
    @staticmethod
    def _close_stream(stream) -> None:
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # fechar é best-effort
                pass

    def stream(self, messages, **params) -> Iterator[str]:
        kw = self._kwargs(messages, params)
        events = None
        try:
            events = self.client.converse_stream(**kw)["stream"]
            for event in events:
                delta = event.get("contentBlockDelta", {}).get("delta", {})
                if "text" in delta:
                    yield delta["text"]
        except Exception as e:
            raise classify(e, self.name) from e
        finally:
            self._close_stream(events)

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        kw = self._kwargs(messages, params)
        events = None
        sentinel = object()
        try:
            try:
                events = await asyncio.to_thread(
                    lambda: self.client.converse_stream(**kw)["stream"])
                it = iter(events)
                while True:
                    event = await asyncio.to_thread(lambda: next(it, sentinel))
                    if event is sentinel:
                        break
                    delta = event.get("contentBlockDelta", {}).get("delta", {})
                    if "text" in delta:
                        yield delta["text"]
            except Exception as e:  # erro na abertura OU no meio do stream
                raise classify(e, self.name) from e
        finally:
            self._close_stream(events)
