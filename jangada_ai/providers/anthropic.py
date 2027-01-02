"""Provider Anthropic (Claude): texto, vision, streaming e structured via tool-forcing.

Structured output usa a estratégia de forçar uma ferramenta cujo input_schema é
o JSON Schema do modelo Pydantic. Nos modelos que REJEITAM forced tool use (Opus
5.5/5.6, Sonnet 5.5/5.6, Fable 5.1/5.2, Mythos 5.1/5.2 — ver `_NO_FORCED_TOOLS`) o
`parse` cai para `tool_choice="auto"` + strict tool use, a migração recomendada oficialmente.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import LLMError, ProviderError, ServerError, UnsupportedError, classify
from ..mcp import split_mcp
from ..message import (
    Citation,
    Completion,
    ImagePart,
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
_THINKING_KEY = "anthropic_thinking_blocks"  # chave opaca em ToolCall.metadata
_CONTENT_KEY = "anthropic_content"  # blocos crus do assistant (Message.metadata)
_CONTAINER_KEY = "anthropic_container"  # id do container do code_execution
_MAX_PAUSE = 5  # continuações automáticas em stop_reason="pause_turn"

# versões default das server tools — as mais compatíveis (não exigem programmatic
# tool calling); troque com `web_search(version="web_search_20260318")` etc.
_NATIVE_VERSIONS = {
    "web_search": ("web_search_20250305", "web_search"),
    "web_fetch": ("web_fetch_20250910", "web_fetch"),
    "code_execution": ("code_execution_20250825", "code_execution"),
}
# blocos de conteúdo que a lib entende sem preservação especial
_PLAIN_BLOCKS = {"text", "tool_use", "thinking", "redacted_thinking"}

# Modelos que REJEITAM forced tool use: `tool_choice` do tipo "tool"/"any" retorna
# 400 invalid_request_error ("tool_choice: type 'tool' and 'any' are not supported
# for this model"). Nesses modelos o structured output usa `tool_choice="auto"` +
# strict tool use — a migração recomendada oficialmente. Breaking change do Opus 5.5
# e Fable 5.1 (anunciado 2026-09-22), do Sonnet 5.5 (2026-09-28), do Fable/Mythos 5.2
# (2026-11-09) e de Opus 5.6/Sonnet 5.6 (o what's-new do Opus 5.6 afirma que ele
# "accepts the same thinking, effort, and tool choice settings as Claude Opus 5.5";
# o Sonnet 5.6 é a mesma geração e mantém o regime de structured outputs — ambos
# listados em supportedModels de strict tool use). Fontes:
# platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5
# platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5
# platform.claude.com/docs/en/models/fable-5-2/migration-guide
# platform.claude.com/docs/en/models/opus-5-6/whats-new-opus-5-6
# platform.claude.com/docs/en/models/sonnet-5-6/whats-new-sonnet-5-6
# platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use (supportedModels)
_NO_FORCED_TOOLS = re.compile(r"(?:opus-5[.-][56]|sonnet-5[.-][56]|fable-5[.-][12]|mythos-5[.-][12])")


def _strict_schema(node: Any) -> Any:
    """strict tool use exige `additionalProperties: false` em TODO objeto (o Pydantic
    não adiciona). Recursivo, inclui `$defs` de modelos aninhados. NÃO reescreve
    `required` — a Anthropic aceita campos opcionais no strict (a doc oficial mostra
    campos fora de `required`), diferente do strict json_schema da OpenAI."""
    if isinstance(node, dict):
        out = {k: _strict_schema(v) for k, v in node.items()}
        if out.get("type") == "object" and "additionalProperties" not in out:
            out["additionalProperties"] = False
        return out
    if isinstance(node, list):
        return [_strict_schema(x) for x in node]
    return node


def _dump_block(b: Any) -> dict[str, Any]:
    """Bloco da resposta -> dict reenviável EXATAMENTE como veio (inclui
    `encrypted_content`/`encrypted_index` das tools nativas)."""
    if isinstance(b, dict):
        return b
    dump = getattr(b, "model_dump", None)
    if dump is not None:
        return dump(mode="json", exclude_none=True)
    return {k: v for k, v in vars(b).items() if v is not None}


def _system_text(content) -> str:
    """Texto de uma mensagem system (str ou lista de parts — só o texto conta)."""
    if isinstance(content, str):
        return content
    return "\n".join(p.text for p in content or [] if isinstance(p, TextPart))


class AnthropicProvider(Provider):
    name = "anthropic"
    env_key = "ANTHROPIC_API_KEY"
    # tools nativas (server tools) — ver `native_tools.py`
    native_tool_kinds = frozenset({"web_search", "web_fetch", "code_execution"})
    native_tool_passthrough = True
    native_tool_aliases = ("claude",)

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
        thinking: list[dict[str, Any]] = []
        for p in content:
            if isinstance(p, TextPart):
                if p.text:  # a API rejeita bloco de texto vazio
                    blocks.append({"type": "text", "text": p.text})
            elif isinstance(p, ImagePart):
                blocks.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": p.mime_type, "data": p.b64},
                    }
                )
            elif isinstance(p, ToolCallPart):
                # extended thinking + tools: a API exige os blocos thinking de
                # volta (sem alteração) antes do tool_use — vêm no metadata opaco.
                if not thinking:
                    thinking = list((p.metadata or {}).get(_THINKING_KEY) or [])
                blocks.append({"type": "tool_use", "id": p.id, "name": p.name, "input": p.args})
            elif isinstance(p, ToolResultPart):
                blocks.append({
                    "type": "tool_result",
                    "tool_use_id": p.tool_call_id,
                    "content": p.content,
                    **({"is_error": True} if p.is_error else {}),
                })
        return [*thinking, *blocks]

    def _split(self, messages) -> tuple[str | None, list[dict[str, Any]]]:
        system = "\n\n".join(
            t for m in messages if m.role == "system" and (t := _system_text(m.content))
        ) or None
        # role 'tool' (resultados) vira mensagem 'user' com blocos tool_result
        convo = []
        for m in messages:
            if m.role == "system":
                continue
            brutos = (getattr(m, "metadata", None) or {}).get(_CONTENT_KEY)
            if m.role == "assistant" and brutos:
                # turno com server tools: blocos reenviados intactos (a API exige
                # server_tool_use/*_tool_result/encrypted_* sem alteração)
                convo.append({"role": "assistant", "content": list(brutos)})
                continue
            convo.append({"role": "user" if m.role == "tool" else m.role,
                          "content": self._content(m.content)})
        return system, convo

    # canonical -> nativo: stop -> stop_sequences; seed não existe na Anthropic.
    def _translate(self, params) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k in ("seed", "tools", "tool_choice", "parallel_tool_calls",
                                  "mcp_servers"):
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
        from ..tools import split_tools

        funcs, natives = split_tools(tools)
        out: list[dict[str, Any]] = []
        for t in funcs:
            spec: dict[str, Any] = {"name": t.name, "description": t.description,
                                    "input_schema": t.parameters}
            if t.strict:  # strict tool use: exige additionalProperties false em todo objeto
                spec["strict"] = True
                spec["input_schema"] = _strict_schema(t.parameters)
            elif t.strict is False:
                spec["strict"] = False
            if t.input_examples:  # campo nativo (GA); a API valida cada exemplo no schema
                spec["input_examples"] = [dict(e) for e in t.input_examples]
            out.append(spec)
        out.extend(self._native_tool(nt) for nt in natives)
        return out

    def _native_tool(self, nt: Any) -> dict[str, Any]:
        """NativeTool canônica -> server tool da Messages API (dict)."""
        if nt.kind == "native":
            return nt.spec
        o = nt.opts_for("anthropic")
        tipo, nome = _NATIVE_VERSIONS[nt.kind]
        tipo = o.pop("version", None) or tipo
        o.pop("container", None)  # vira param top-level `container` (ver _kwargs)
        if o.pop("files", None) is not None:
            raise UnsupportedError(
                "code_execution(files=...) não existe na Anthropic: envie os arquivos "
                "como blocos container_upload (Files API) na mensagem.", provider=self.name)
        loc = o.get("user_location")
        if isinstance(loc, dict) and "type" not in loc:
            o["user_location"] = {"type": "approximate", **loc}
        if o.get("allowed_domains") and o.get("blocked_domains"):
            raise UnsupportedError(
                f"{nt.kind}: a Anthropic não aceita allowed_domains e blocked_domains "
                "juntos (400). Use só um.", provider=self.name)
        return {"type": tipo, "name": nome, **o}

    @staticmethod
    def _container_from(messages, tools) -> str | None:
        """Container do code_execution: o explícito (`code_execution(container=)`)
        ou o último devolvido no histórico — reusa arquivos/estado entre turnos."""
        from ..native_tools import NativeTool

        for t in tools or []:
            if isinstance(t, NativeTool) and t.kind == "code_execution":
                explicito = t.options.get("container")
                if explicito:
                    return explicito
                for m in reversed(messages):
                    cid = (getattr(m, "metadata", None) or {}).get(_CONTAINER_KEY)
                    if cid:
                        return cid
        return None

    def _native_tool_choice(self, tc) -> dict[str, Any]:
        if tc in ("required", "any"):
            return {"type": "any"}
        if tc in ("auto", "none"):
            return {"type": tc}
        return {"type": "tool", "name": tc}

    def _forbids_forced_tools(self) -> bool:
        """True p/ modelos que rejeitam forced tool use (Opus 5.5/5.6, Sonnet 5.5/5.6, Fable/Mythos 5.1/5.2)."""
        return bool(_NO_FORCED_TOOLS.search(self.model or ""))

    def _kwargs(self, messages, params) -> dict[str, Any]:
        system, convo = self._split(messages)
        native = self._translate(params)
        native, avisos = apply_profile(self.name, self.model, native, profile_model=getattr(self, "profile_model", None))
        for aviso in avisos:
            _log.debug("profile: %s", aviso)
        native.setdefault("max_tokens", 8192)  # obrigatório na Anthropic
        # anthropic>=1.0 removeu temperature/top_p/top_k da assinatura de
        # messages.create()/stream() (passá-los como kwargs vira TypeError). A API
        # ainda os aceita no corpo, então roteamos por extra_body — que também
        # funciona em <1.0 (merge no JSON as-is). [MIGRATION.md v1.0.0 do SDK]
        sampling = {k: native.pop(k) for k in ("temperature", "top_p", "top_k")
                    if k in native}
        kw: dict[str, Any] = {"model": self.model, "messages": convo, **native}
        if sampling:
            kw["extra_body"] = {**(kw.get("extra_body") or {}), **sampling}
        if system:
            kw["system"] = system
        if params.get("tools"):
            kw["tools"] = self._format_tools(params["tools"])
            if params.get("tool_choice") is not None:
                tc = self._native_tool_choice(params["tool_choice"])
                if self._forbids_forced_tools() and tc.get("type") in ("any", "tool"):
                    raise UnsupportedError(
                        f"{self.model} não suporta forced tool use "
                        f"(tool_choice={params['tool_choice']!r}) — a API retorna 400. "
                        "Use tool_choice='auto' (com strict tool use, se quiser garantir "
                        "o schema) ou structured output via parse().", provider=self.name)
                kw["tool_choice"] = tc
            if params.get("parallel_tool_calls") is False:
                # Anthropic: fica DENTRO do tool_choice (não há param no topo).
                # tool_choice "none" não aceita o campo (e já não chama tool).
                tc = kw.get("tool_choice") or {"type": "auto"}
                if tc.get("type") != "none":
                    kw["tool_choice"] = {**tc, "disable_parallel_tool_use": True}
            container = self._container_from(messages, params["tools"])
            if container:
                kw["container"] = container
        if params.get("mcp_servers"):
            self._apply_mcp(kw, params["mcp_servers"])
        return kw

    @staticmethod
    def _thinking_blocks(content) -> list[dict[str, Any]]:
        """Blocos thinking/redacted_thinking serializados p/ reenvio no histórico."""
        out: list[dict[str, Any]] = []
        for b in content:
            tipo = getattr(b, "type", None)
            if tipo == "thinking":
                out.append({"type": "thinking", "thinking": getattr(b, "thinking", "") or "",
                            "signature": getattr(b, "signature", "") or ""})
            elif tipo == "redacted_thinking":
                out.append({"type": "redacted_thinking", "data": getattr(b, "data", "") or ""})
        return out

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
        content = getattr(resp, "content", None)
        if content is None:
            raise ServerError(f"[{self.name}] resposta sem conteúdo (content=None).",
                              provider=self.name)
        text = "".join(
            (getattr(b, "text", "") or "") for b in content if getattr(b, "type", None) == "text"
        )
        tool_calls = [
            ToolCall(id=getattr(b, "id", ""), name=b.name, args=dict(getattr(b, "input", None) or {}))
            for b in content
            if getattr(b, "type", None) == "tool_use" and getattr(b, "name", None)
        ]
        thinking = self._thinking_blocks(content)
        if thinking and tool_calls:
            tool_calls[0].metadata[_THINKING_KEY] = thinking
        citations, server_calls, precisa_preservar = self._native_outputs(content)
        meta: dict[str, Any] = {}
        if precisa_preservar:
            meta[_CONTENT_KEY] = [_dump_block(b) for b in content]
        container = getattr(resp, "container", None)
        cid = getattr(container, "id", None) if container is not None else None
        if isinstance(cid, str) and cid:
            meta[_CONTAINER_KEY] = cid
        usage = None
        u = getattr(resp, "usage", None)
        if u:
            def _n(attr: str) -> int:
                v = getattr(u, attr, 0)
                return v if isinstance(v, int) else 0

            cache_write = _n("cache_creation_input_tokens")
            cache_read = _n("cache_read_input_tokens")
            # contrato: input_tokens = TOTAL de input (a Anthropic reporta o cache à parte)
            usage = {
                "input_tokens": _n("input_tokens") + cache_write + cache_read,
                "output_tokens": _n("output_tokens"),
            }
            if cache_read:
                usage["cache_read_tokens"] = cache_read
            if cache_write:
                usage["cache_write_tokens"] = cache_write
            stu = getattr(u, "server_tool_use", None)
            if stu is not None:
                reqs = {}
                for attr, chave in (("web_search_requests", "web_search"),
                                    ("web_fetch_requests", "web_fetch")):
                    n = getattr(stu, attr, None)
                    if isinstance(n, int) and n:
                        reqs[chave] = n
                if reqs:
                    usage["server_tool_requests"] = reqs
        # Anthropic: stop_reason "max_tokens" -> normaliza para "length".
        stop = getattr(resp, "stop_reason", None)
        finish = "length" if stop == "max_tokens" else stop
        return Completion(
            text=text, model=self.model, provider=self.name, raw=resp, usage=usage,
            parsed=parsed, tool_calls=tool_calls, finish_reason=finish,
            citations=citations, server_tool_calls=server_calls, metadata=meta,
        )

    @staticmethod
    def _native_outputs(content) -> tuple[list[Citation], list[ServerToolCall], bool]:
        """Citações dos TextBlocks + execuções de server tools (`server_tool_use`
        casado com o `*_tool_result` pelo `tool_use_id`). O 3º valor diz se o turno
        tem blocos que precisam voltar intactos no histórico."""
        citations: list[Citation] = []
        calls: dict[str, ServerToolCall] = {}
        ordem: list[ServerToolCall] = []
        preservar = False
        pos = 0
        for b in content:
            tipo = getattr(b, "type", None)
            if tipo == "text":
                txt = getattr(b, "text", "") or ""
                cits = getattr(b, "citations", None) or []
                if cits:
                    preservar = True  # encrypted_index precisa voltar
                for c in cits:
                    citations.append(Citation(
                        url=getattr(c, "url", None), title=getattr(c, "title", None),
                        cited_text=getattr(c, "cited_text", None), start=pos,
                        end=pos + len(txt),
                        source="web" if "web" in str(getattr(c, "type", "")) else getattr(c, "type", None)))
                pos += len(txt)
                continue
            if tipo in _PLAIN_BLOCKS:
                continue
            preservar = True
            if tipo == "server_tool_use":
                stc = ServerToolCall(type=getattr(b, "name", None) or "server_tool",
                                     input=getattr(b, "input", None), id=getattr(b, "id", None))
                calls[stc.id or str(len(calls))] = stc
                ordem.append(stc)
            elif isinstance(tipo, str) and tipo.endswith("_tool_result"):
                alvo_id = getattr(b, "tool_use_id", None)
                saida = _dump_block(b).get("content")
                alvo = calls.get(alvo_id) if alvo_id else None
                if alvo is not None:
                    alvo.output = saida
                else:
                    stc = ServerToolCall(type=tipo[: -len("_tool_result")], output=saida, id=alvo_id)
                    ordem.append(stc)
        return citations, ordem, preservar

    def _tool_kwargs(self, messages, schema, params) -> dict[str, Any]:
        kw = self._kwargs(messages, params)
        extract: dict[str, Any] = {
            "name": "extract",
            "description": f"Retorne um objeto {schema.__name__} estruturado.",
            "input_schema": schema.model_json_schema(),
        }
        if self._forbids_forced_tools():
            # Opus 5.5/5.6, Sonnet 5.5/5.6, Fable/Mythos 5.1/5.2: forced tool use dá 400. Migração recomendada:
            # tool_choice="auto" + strict tool use (strict exige additionalProperties:
            # false). Como "extract" é a ÚNICA tool disponível e a instrução pede o
            # objeto, o modelo a chama; se responder texto, _parse_tool levanta
            # OutputValidationError (mesmo tratamento de sempre).
            extract["strict"] = True
            extract["input_schema"] = _strict_schema(extract["input_schema"])
            kw["tools"] = [extract]
            kw["tool_choice"] = {"type": "auto"}
        else:
            kw["tools"] = [extract]
            kw["tool_choice"] = {"type": "tool", "name": "extract"}
        # parse() nunca devolveu blocos de thinking: remove o param (no caminho
        # forçado seria incompatível — 400; no auto+strict só mantém a paridade).
        if kw.pop("thinking", None) is not None:
            _log.debug("parse: 'thinking' removido")
        body = kw.get("extra_body")
        if isinstance(body, dict) and "thinking" in body:
            kw["extra_body"] = {k: v for k, v in body.items() if k != "thinking"}
        return kw

    def _parse_tool(self, resp, schema) -> Completion:
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)  # antes de validar o tool_use cortado
        tool_use = next(
            (b for b in resp.content if getattr(b, "type", None) == "tool_use"), None)
        if tool_use is None:
            from ..errors import OutputValidationError

            motivo = comp.finish_reason or "sem tool_use"
            raise OutputValidationError(
                f"[{self.name}] o modelo não devolveu o objeto estruturado "
                f"(stop_reason={motivo!r}): {comp.text[:200]!r}", provider=self.name)
        comp.text = json.dumps(tool_use.input, ensure_ascii=False)
        comp.parsed = schema.model_validate(tool_use.input)
        comp.tool_calls = []  # structured output não é uma tool call do usuário
        return comp

    # --- texto ---
    @staticmethod
    def _merge_pause(acum: list[Any], resp: Any, usage_total: dict[str, Any]) -> None:
        """Acumula blocos e usage de uma rodada interrompida por `pause_turn`."""
        acum.extend(getattr(resp, "content", None) or [])
        u = getattr(resp, "usage", None)
        if u is None:
            return
        for attr in ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                     "cache_read_input_tokens"):
            v = getattr(u, attr, None)
            if isinstance(v, int):
                usage_total[attr] = usage_total.get(attr, 0) + v
        stu = getattr(u, "server_tool_use", None)
        for attr in ("web_search_requests", "web_fetch_requests"):
            v = getattr(stu, attr, None) if stu is not None else None
            if isinstance(v, int):
                usage_total[attr] = usage_total.get(attr, 0) + v

    def _final_after_pause(self, resp: Any, acum: list[Any], usage_total: dict[str, Any]) -> Any:
        """Resposta final com o conteúdo de TODAS as rodadas (um único turno do
        assistant, como a API espera no histórico) e o usage somado."""
        if not acum:
            return resp
        from types import SimpleNamespace

        self._merge_pause(acum, resp, usage_total)
        stu = SimpleNamespace(web_search_requests=usage_total.get("web_search_requests", 0),
                              web_fetch_requests=usage_total.get("web_fetch_requests", 0))
        usage = SimpleNamespace(
            input_tokens=usage_total.get("input_tokens", 0),
            output_tokens=usage_total.get("output_tokens", 0),
            cache_creation_input_tokens=usage_total.get("cache_creation_input_tokens", 0),
            cache_read_input_tokens=usage_total.get("cache_read_input_tokens", 0),
            server_tool_use=stu)
        return SimpleNamespace(content=acum, usage=usage,
                               stop_reason=getattr(resp, "stop_reason", None),
                               container=getattr(resp, "container", None), raw_last=resp)

    def complete(self, messages, **params) -> Completion:
        kw = self._kwargs(messages, params)
        acum: list[Any] = []
        usage_total: dict[str, Any] = {}
        for _ in range(_MAX_PAUSE + 1):
            try:
                resp = self.client.messages.create(**kw)
            except Exception as e:
                raise classify(e, self.name) from e
            if getattr(resp, "stop_reason", None) != "pause_turn":
                break
            # server tool longa pausou o turno: reenvia o assistant e continua
            self._merge_pause(acum, resp, usage_total)
            kw = {**kw, "messages": [*kw["messages"], {"role": "assistant",
                  "content": [_dump_block(b) for b in resp.content]}]}
        return self._completion(self._final_after_pause(resp, acum, usage_total))

    async def acomplete(self, messages, **params) -> Completion:
        kw = self._kwargs(messages, params)
        acum: list[Any] = []
        usage_total: dict[str, Any] = {}
        for _ in range(_MAX_PAUSE + 1):
            try:
                resp = await self.aclient.messages.create(**kw)
            except Exception as e:
                raise classify(e, self.name) from e
            if getattr(resp, "stop_reason", None) != "pause_turn":
                break
            self._merge_pause(acum, resp, usage_total)
            kw = {**kw, "messages": [*kw["messages"], {"role": "assistant",
                  "content": [_dump_block(b) for b in resp.content]}]}
        return self._completion(self._final_after_pause(resp, acum, usage_total))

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

    # --- streaming com a Completion final (texto + tool_use + usage) ---
    def stream_events(self, messages, **params) -> Iterator[StreamEvent]:
        kw = self._kwargs(messages, params)
        acum: list[Any] = []
        usage_total: dict[str, Any] = {}
        for _ in range(_MAX_PAUSE + 1):
            try:
                with self.client.messages.stream(**kw) as stream:
                    for text in stream.text_stream:
                        yield StreamEvent("text", text=text)
                    resp = stream.get_final_message()
            except Exception as e:
                raise classify(e, self.name) from e
            if getattr(resp, "stop_reason", None) != "pause_turn":
                break
            self._merge_pause(acum, resp, usage_total)
            kw = {**kw, "messages": [*kw["messages"], {"role": "assistant",
                  "content": [_dump_block(b) for b in resp.content]}]}
        yield StreamEvent("done", completion=self._completion(self._final_after_pause(resp, acum, usage_total)))

    async def astream_events(self, messages, **params) -> AsyncIterator[StreamEvent]:
        kw = self._kwargs(messages, params)
        acum: list[Any] = []
        usage_total: dict[str, Any] = {}
        for _ in range(_MAX_PAUSE + 1):
            try:
                async with self.aclient.messages.stream(**kw) as stream:
                    async for text in stream.text_stream:
                        yield StreamEvent("text", text=text)
                    resp = await stream.get_final_message()
            except Exception as e:
                raise classify(e, self.name) from e
            if getattr(resp, "stop_reason", None) != "pause_turn":
                break
            self._merge_pause(acum, resp, usage_total)
            kw = {**kw, "messages": [*kw["messages"], {"role": "assistant",
                  "content": [_dump_block(b) for b in resp.content]}]}
        yield StreamEvent("done", completion=self._completion(self._final_after_pause(resp, acum, usage_total)))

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
