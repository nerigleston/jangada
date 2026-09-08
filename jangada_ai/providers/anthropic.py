"""Provider Anthropic (Claude): texto, vision, streaming e structured via tool-forcing.

Structured output usa a estratégia de forçar uma ferramenta cujo input_schema é
o JSON Schema do modelo Pydantic — confiável em todos os modelos Claude.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import UnsupportedError, classify
from ..mcp import split_mcp
from ..message import (
    Completion,
    ImagePart,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
)
from ..profiles import apply_profile
from .base import Provider


class AnthropicProvider(Provider):
    name = "anthropic"
    env_key = "ANTHROPIC_API_KEY"

    def _build_client(self) -> Any:
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[anthropic]"') from exc
        return Anthropic(api_key=self._resolve_api_key(), **self.client_kwargs)

    def _build_async_client(self) -> Any:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[anthropic]"') from exc
        return AsyncAnthropic(api_key=self._resolve_api_key(), **self.client_kwargs)

    # --- tradução de mensagens (com vision e tools) ---
    def _content(self, content) -> Any:
        if isinstance(content, str):
            return content
        blocks: list[dict[str, Any]] = []
        for p in content:
            if isinstance(p, TextPart):
                blocks.append({"type": "text", "text": p.text})
            elif isinstance(p, ImagePart):
                blocks.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": p.mime_type, "data": p.b64},
                    }
                )
            elif isinstance(p, ToolCallPart):
                blocks.append({"type": "tool_use", "id": p.id, "name": p.name, "input": p.args})
            elif isinstance(p, ToolResultPart):
                blocks.append({
                    "type": "tool_result",
                    "tool_use_id": p.tool_call_id,
                    "content": p.content,
                    **({"is_error": True} if p.is_error else {}),
                })
        return blocks

    def _split(self, messages) -> tuple[str | None, list[dict[str, Any]]]:
        system = "\n\n".join(
            m.content for m in messages if m.role == "system" and isinstance(m.content, str)
        ) or None
        # role 'tool' (resultados) vira mensagem 'user' com blocos tool_result
        convo = [
            {"role": "user" if m.role == "tool" else m.role, "content": self._content(m.content)}
            for m in messages
            if m.role != "system"
        ]
        return system, convo

    # canonical -> nativo: stop -> stop_sequences; seed não existe na Anthropic.
    def _translate(self, params) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k in ("seed", "tools", "tool_choice", "mcp_servers"):
                continue
            out["stop_sequences" if k == "stop" else k] = v
        return out

    def _apply_mcp(self, kw: dict, mcp_servers) -> None:
        """MCP remoto via Messages API (server-side; beta). Sessão client-side não dá.

        Os campos beta vão por `extra_headers`/`extra_body` para não depender da
        tipagem da versão instalada do SDK.
        """
        remote, sessions = split_mcp(mcp_servers)
        if sessions:
            raise UnsupportedError(
                "Anthropic só aceita MCP remoto por URL (passe MCPServer). "
                "Para MCP client-side (sessão), use o Gemini.", provider=self.name)
        kw["extra_headers"] = {**kw.get("extra_headers", {}),
                               "anthropic-beta": "mcp-client-2025-11-20"}
        servers = [
            {"type": "url", "url": s.url, "name": s.name,
             **({"authorization_token": s.authorization_token} if s.authorization_token else {})}
            for s in remote
        ]
        toolsets = [
            {"type": "mcp_toolset", "mcp_server_name": s.name,
             # Allowlist no shape mcp-client-2025-11-20: default desabilitado +
             # cada tool permitida habilitada em `configs` (o campo `allowed_tools`
             # do shape antigo 2025-04-04 não existe mais no mcp_toolset).
             **({"default_config": {"enabled": False},
                 "configs": {t: {"enabled": True} for t in s.allowed_tools}}
                if s.allowed_tools else {})}
            for s in remote
        ]
        body = {"mcp_servers": servers, "tools": [*kw.pop("tools", []), *toolsets]}
        kw["extra_body"] = {**kw.get("extra_body", {}), **body}

    def _format_tools(self, tools) -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tools
        ]

    def _native_tool_choice(self, tc) -> dict[str, Any]:
        if tc in ("required", "any"):
            return {"type": "any"}
        if tc in ("auto", "none"):
            return {"type": tc}
        return {"type": "tool", "name": tc}

    def _kwargs(self, messages, params) -> dict[str, Any]:
        system, convo = self._split(messages)
        native = self._translate(params)
        native, _ = apply_profile(self.name, self.model, native)
        native.setdefault("max_tokens", 8192)  # obrigatório na Anthropic
        # anthropic>=1.0 removeu temperature/top_p/top_k da assinatura de
        # messages.create()/stream()/parse() (passá-los como kwargs vira
        # TypeError). A API ainda os aceita no corpo, então roteamos por
        # extra_body — que também funciona em <1.0 (merge no JSON as-is).
        # [anthropic-sdk-python MIGRATION.md v1.0.0]
        sampling = {k: native.pop(k) for k in ("temperature", "top_p", "top_k")
                    if k in native}
        kw: dict[str, Any] = {"model": self.model, "messages": convo, **native}
        if sampling:
            kw["extra_body"] = {**kw.get("extra_body", {}), **sampling}
        if system:
            kw["system"] = system
        if params.get("tools"):
            kw["tools"] = self._format_tools(params["tools"])
            if params.get("tool_choice") is not None:
                kw["tool_choice"] = self._native_tool_choice(params["tool_choice"])
        if params.get("mcp_servers"):
            self._apply_mcp(kw, params["mcp_servers"])
        return kw

    def _completion(self, resp, parsed=None) -> Completion:
        text = "".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        )
        tool_calls = [
            ToolCall(id=getattr(b, "id", ""), name=b.name, args=dict(getattr(b, "input", None) or {}))
            for b in resp.content
            if getattr(b, "type", None) == "tool_use" and getattr(b, "name", None)
        ]
        usage = None
        if getattr(resp, "usage", None):
            usage = {
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
            }
        # Anthropic: stop_reason "max_tokens" -> normaliza para "length".
        stop = getattr(resp, "stop_reason", None)
        finish = "length" if stop == "max_tokens" else stop
        return Completion(
            text=text, model=self.model, provider=self.name, raw=resp, usage=usage,
            parsed=parsed, tool_calls=tool_calls, finish_reason=finish,
        )

    def _tool_kwargs(self, messages, schema, params) -> dict[str, Any]:
        kw = self._kwargs(messages, params)
        kw["tools"] = [
            {
                "name": "extract",
                "description": f"Retorne um objeto {schema.__name__} estruturado.",
                "input_schema": schema.model_json_schema(),
            }
        ]
        kw["tool_choice"] = {"type": "tool", "name": "extract"}
        return kw

    def _parse_tool(self, resp, schema) -> Completion:
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)  # antes de validar o tool_use cortado
        tool_use = next(b for b in resp.content if getattr(b, "type", None) == "tool_use")
        comp.text = json.dumps(tool_use.input, ensure_ascii=False)
        comp.parsed = schema.model_validate(tool_use.input)
        comp.tool_calls = []  # structured output não é uma tool call do usuário
        return comp

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        kw = self._kwargs(messages, params)
        try:
            resp = self.client.messages.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    async def acomplete(self, messages, **params) -> Completion:
        kw = self._kwargs(messages, params)
        try:
            resp = await self.aclient.messages.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    # --- structured (tool-forcing) ---
    def parse(self, messages, schema, **params) -> Completion:
        kw = self._tool_kwargs(messages, schema, params)
        try:
            resp = self.client.messages.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._parse_tool(resp, schema)

    async def aparse(self, messages, schema, **params) -> Completion:
        kw = self._tool_kwargs(messages, schema, params)
        try:
            resp = await self.aclient.messages.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._parse_tool(resp, schema)

    # --- streaming ---
    def stream(self, messages, **params) -> Iterator[str]:
        kw = self._kwargs(messages, params)
        try:
            with self.client.messages.stream(**kw) as stream:
                yield from stream.text_stream
        except Exception as e:
            raise classify(e, self.name) from e

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        kw = self._kwargs(messages, params)
        try:
            async with self.aclient.messages.stream(**kw) as stream:
                async for text in stream.text_stream:
                    yield text
        except Exception as e:
            raise classify(e, self.name) from e
