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
import os
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import classify
from ..message import (
    Completion,
    ImagePart,
    Message,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
)
from ..profiles import apply_profile
from .base import Provider


class BedrockProvider(Provider):
    name = "bedrock"
    env_key = None  # boto3 resolve credenciais pela cadeia padrão (env/perfil/role)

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
            return [{"text": content}]
        blocks: list[dict[str, Any]] = []
        for p in content:
            if isinstance(p, TextPart):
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
                        "content": [{"text": p.content}],
                        **({"status": "error"} if p.is_error else {}),
                    }
                })
        return blocks

    def _split(self, messages) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        system = [
            {"text": m.content}
            for m in messages
            if m.role == "system" and isinstance(m.content, str)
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

    def _tool_config(self, tools, tool_choice) -> dict[str, Any]:
        specs = [
            {"toolSpec": {"name": t.name, "description": t.description or t.name,
                          "inputSchema": {"json": t.parameters}}}
            for t in tools
        ]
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
        native, _ = apply_profile(self.name, self.model, native)
        kw: dict[str, Any] = {"modelId": self.model, "messages": convo}
        if system:
            kw["system"] = system
        if native:
            kw["inferenceConfig"] = native
        if params.get("tools"):
            kw["toolConfig"] = self._tool_config(params["tools"], params.get("tool_choice"))
        if params.get("mcp_servers"):
            from ..errors import UnsupportedError

            raise UnsupportedError(
                "Bedrock não suporta MCP server-side pela jangada. Use MCPClient/run_agent "
                "(client-side) ou os providers Anthropic/OpenAI/Groq.", provider=self.name)
        return kw

    def _completion(self, resp, parsed=None) -> Completion:
        out = resp["output"]["message"]
        text = "".join(b["text"] for b in out["content"] if "text" in b)
        tool_calls = [
            ToolCall(id=b["toolUse"]["toolUseId"], name=b["toolUse"]["name"],
                     args=dict(b["toolUse"].get("input") or {}))
            for b in out["content"] if "toolUse" in b
        ]
        usage = None
        u = resp.get("usage")
        if u:
            usage = {"input_tokens": u.get("inputTokens"), "output_tokens": u.get("outputTokens")}
        stop = resp.get("stopReason")
        finish = "length" if stop == "max_tokens" else stop  # normaliza p/ "length"
        return Completion(
            text=text, model=self.model, provider=self.name, raw=resp, usage=usage,
            parsed=parsed, tool_calls=tool_calls, finish_reason=finish,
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
        tu = next(b["toolUse"] for b in resp["output"]["message"]["content"] if "toolUse" in b)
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
    def stream(self, messages, **params) -> Iterator[str]:
        kw = self._kwargs(messages, params)
        try:
            resp = self.client.converse_stream(**kw)
            for event in resp["stream"]:
                delta = event.get("contentBlockDelta", {}).get("delta", {})
                if "text" in delta:
                    yield delta["text"]
        except Exception as e:
            raise classify(e, self.name) from e

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        def _open():
            kw = self._kwargs(messages, params)
            try:
                return self.client.converse_stream(**kw)["stream"]
            except Exception as e:
                raise classify(e, self.name) from e

        stream = await asyncio.to_thread(_open)
        it = iter(stream)
        sentinel = object()
        while True:
            event = await asyncio.to_thread(lambda: next(it, sentinel))
            if event is sentinel:
                break
            delta = event.get("contentBlockDelta", {}).get("delta", {})
            if "text" in delta:
                yield delta["text"]
