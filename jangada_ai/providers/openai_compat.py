"""Providers que falam o dialeto ``chat.completions`` da OpenAI (OpenAI e Groq).

Diferenças tratadas por flag:
- OpenAI tem o helper ``chat.completions.parse(response_format=Modelo)``.
- Groq não tem ``.parse``; usa ``response_format={"type":"json_schema",...}``.
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

import json

from ..errors import UnsupportedError, classify
from ..message import (
    AudioPart,
    Completion,
    EmbeddingResult,
    ImagePart,
    Message,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
)
from ..profiles import apply_profile
from .base import Provider


class _OpenAICompatible(Provider):
    sdk_module = "openai"
    sync_class = "OpenAI"
    async_class = "AsyncOpenAI"
    install_hint = 'pip install "jangada-ai[openai]"'
    supports_parse_helper = True  # OpenAI sim; Groq não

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
        return [
            {"type": "function",
             "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in tools
        ]

    # canonical -> nativo. top_k não existe no chat.completions da OpenAI/Groq.
    # tools/tool_choice são extraídos aqui (não passam pelo _translate).
    def _translate(self, params) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k in ("top_k", "tools", "tool_choice", "mcp_servers"):
                continue
            out[k] = v
        return out

    def _kwargs(self, messages, params) -> dict[str, Any]:
        native = self._translate(params)
        native, _ = apply_profile(self.name, self.model, native)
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
        return kw

    def _completion(self, resp, parsed=None) -> Completion:
        choice = resp.choices[0]
        msg = choice.message
        usage = None
        if getattr(resp, "usage", None):
            usage = {
                "input_tokens": resp.usage.prompt_tokens,
                "output_tokens": resp.usage.completion_tokens,
            }
        tool_calls = []
        for tc in getattr(msg, "tool_calls", None) or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except (json.JSONDecodeError, TypeError):
                args = {}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args))
        return Completion(
            text=msg.content or "",
            model=self.model,
            provider=self.name,
            raw=resp,
            usage=usage,
            parsed=parsed,
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None),  # "stop"/"length"/...
        )

    @staticmethod
    def _strict_json_schema(node: Any) -> Any:
        """json_schema em modo strict exige `additionalProperties: false` em
        TODO objeto (Groq llama-4 / OpenAI). O Pydantic não adiciona — fazemos
        recursivamente (inclui `$defs` de modelos aninhados)."""
        if isinstance(node, dict):
            out = {k: _OpenAICompatible._strict_json_schema(v) for k, v in node.items()}
            if out.get("type") == "object" and "additionalProperties" not in out:
                out["additionalProperties"] = False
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
        msg = str(getattr(e, "message", "") or e).lower()
        return "json_schema" in msg and "support" in msg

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
    def _responses_kwargs(self, messages, params) -> dict[str, Any]:
        from ..mcp import split_mcp

        remote, sessions = split_mcp(params["mcp_servers"])
        if sessions:
            raise classify(
                ValueError(f"{self.name} só aceita MCP remoto por URL (passe MCPServer); "
                           "sessão client-side é do Gemini."), self.name)
        instructions = "\n\n".join(
            m.content for m in messages if m.role == "system" and isinstance(m.content, str)
        ) or None
        input_items = [
            {"role": m.role, "content": m.content}
            for m in messages if m.role != "system" and isinstance(m.content, str)
        ]
        tools = [
            {"type": "mcp", "server_label": s.name, "server_url": s.url,
             "require_approval": s.require_approval,
             **({"headers": {"Authorization": f"Bearer {s.authorization_token}"}}
                if s.authorization_token else {}),
             **({"allowed_tools": s.allowed_tools} if s.allowed_tools else {})}
            for s in remote
        ]
        native = self._translate({k: v for k, v in params.items() if k != "mcp_servers"})
        if "max_tokens" in native:
            native["max_output_tokens"] = native.pop("max_tokens")
        kw: dict[str, Any] = {"model": self.model, "input": input_items, "tools": tools, **native}
        if instructions:
            kw["instructions"] = instructions
        return kw

    def _responses_completion(self, resp) -> Completion:
        usage = None
        u = getattr(resp, "usage", None)
        if u is not None:
            usage = {"input_tokens": getattr(u, "input_tokens", None),
                     "output_tokens": getattr(u, "output_tokens", None)}
        return Completion(text=getattr(resp, "output_text", "") or "", model=self.model,
                          provider=self.name, raw=resp, usage=usage)

    # Cliente da Responses API. OpenAI usa o próprio; Groq sobrescreve (o SDK
    # nativo do Groq tem suporte limitado — usa o client OpenAI no base_url do Groq).
    def _responses_client(self) -> Any:
        return self.client

    def _aresponses_client(self) -> Any:
        return self.aclient

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        if params.get("mcp_servers"):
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
            raise classify(e, self.name) from e
        return self._completion(resp)

    async def acomplete(self, messages, **params) -> Completion:
        if params.get("mcp_servers"):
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
            raise classify(e, self.name) from e
        return self._completion(resp)

    # --- structured ---
    def parse(self, messages, schema, **params) -> Completion:
        if self.supports_parse_helper:
            kw = self._kwargs(messages, params)
            try:
                kw["response_format"] = schema
                resp = self.client.chat.completions.parse(**kw)
            except Exception as e:
                raise classify(e, self.name) from e
            comp = self._completion(resp)
            self._check_truncation(comp, self.name)
            comp.parsed = resp.choices[0].message.parsed
            return comp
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
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        comp.parsed = schema.model_validate_json(comp.text)
        return comp

    async def aparse(self, messages, schema, **params) -> Completion:
        if self.supports_parse_helper:
            kw = self._kwargs(messages, params)
            try:
                kw["response_format"] = schema
                resp = await self.aclient.chat.completions.parse(**kw)
            except Exception as e:
                raise classify(e, self.name) from e
            comp = self._completion(resp)
            self._check_truncation(comp, self.name)
            comp.parsed = resp.choices[0].message.parsed
            return comp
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
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        comp.parsed = schema.model_validate_json(comp.text)
        return comp

    # --- streaming ---
    def stream(self, messages, **params) -> Iterator[str]:
        kw = self._kwargs(messages, params)
        kw["stream"] = True
        try:
            for chunk in self.client.chat.completions.create(**kw):
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            raise classify(e, self.name) from e

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        kw = self._kwargs(messages, params)
        kw["stream"] = True
        try:
            stream = await self.aclient.chat.completions.create(**kw)
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            raise classify(e, self.name) from e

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
    env_key = "OPENAI_API_KEY"
    sdk_module = "openai"
    sync_class = "OpenAI"
    async_class = "AsyncOpenAI"
    install_hint = 'pip install "jangada-ai[openai]"'
    supports_parse_helper = True

    # --- embeddings (só OpenAI; Groq não tem endpoint de embeddings) ---
    # `task` e `batch_size` são ignorados (a OpenAI não tem task_type nem limite
    # de 100/lote como o Gemini); `dimensions` via opts.
    def embed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        try:
            resp = self.client.embeddings.create(input=texts, model=self.model, **opts)
        except Exception as e:
            raise classify(e, self.name) from e
        u = getattr(resp, "usage", None)
        tokens = getattr(u, "prompt_tokens", None) or getattr(u, "total_tokens", None)
        usage = {"input_tokens": tokens} if tokens is not None else None
        return EmbeddingResult([d.embedding for d in resp.data], usage=usage, raw=resp)

    async def aembed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        try:
            resp = await self.aclient.embeddings.create(input=texts, model=self.model, **opts)
        except Exception as e:
            raise classify(e, self.name) from e
        u = getattr(resp, "usage", None)
        tokens = getattr(u, "prompt_tokens", None) or getattr(u, "total_tokens", None)
        usage = {"input_tokens": tokens} if tokens is not None else None
        return EmbeddingResult([d.embedding for d in resp.data], usage=usage, raw=resp)


class GroqProvider(_OpenAICompatible):
    name = "groq"
    env_key = "GROQ_API_KEY"
    sdk_module = "groq"
    sync_class = "Groq"
    async_class = "AsyncGroq"
    install_hint = 'pip install "jangada-ai[groq]"'
    supports_parse_helper = False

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
                api_key=self._resolve_api_key(), base_url=self.GROQ_BASE_URL)
        return self._resp_client

    def _aresponses_client(self) -> Any:
        if self._aresp_client is None:
            self._aresp_client = self._openai_class("AsyncOpenAI")(
                api_key=self._resolve_api_key(), base_url=self.GROQ_BASE_URL)
        return self._aresp_client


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
    # `task`/`batch_size` ignorados (sem task_type nem limite de 100/lote no
    # dialeto OpenAI); `dimensions` via opts.
    def embed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        try:
            resp = self.client.embeddings.create(input=texts, model=self.model, **opts)
        except Exception as e:
            raise classify(e, self.name) from e
        u = getattr(resp, "usage", None)
        tokens = getattr(u, "prompt_tokens", None) or getattr(u, "total_tokens", None)
        usage = {"input_tokens": tokens} if tokens is not None else None
        return EmbeddingResult([d.embedding for d in resp.data], usage=usage, raw=resp)

    async def aembed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        try:
            resp = await self.aclient.embeddings.create(input=texts, model=self.model, **opts)
        except Exception as e:
            raise classify(e, self.name) from e
        u = getattr(resp, "usage", None)
        tokens = getattr(u, "prompt_tokens", None) or getattr(u, "total_tokens", None)
        usage = {"input_tokens": tokens} if tokens is not None else None
        return EmbeddingResult([d.embedding for d in resp.data], usage=usage, raw=resp)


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
    env_key = "AZURE_OPENAI_API_KEY"
    sdk_module = "openai"
    sync_class = "AzureOpenAI"
    async_class = "AsyncAzureOpenAI"
    install_hint = 'pip install "jangada-ai[openai]"'
    supports_parse_helper = True

    # Versão estável recente da API; sobrescreva via api_version=/OPENAI_API_VERSION.
    DEFAULT_API_VERSION = "2024-10-21"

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
    # `task`/`batch_size` ignorados (específicos do Gemini); `dimensions` via opts.
    def embed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        try:
            resp = self.client.embeddings.create(input=texts, model=self.model, **opts)
        except Exception as e:
            raise classify(e, self.name) from e
        u = getattr(resp, "usage", None)
        tokens = getattr(u, "prompt_tokens", None) or getattr(u, "total_tokens", None)
        usage = {"input_tokens": tokens} if tokens is not None else None
        return EmbeddingResult([d.embedding for d in resp.data], usage=usage, raw=resp)

    async def aembed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts,
    ) -> list[list[float]]:
        try:
            resp = await self.aclient.embeddings.create(input=texts, model=self.model, **opts)
        except Exception as e:
            raise classify(e, self.name) from e
        u = getattr(resp, "usage", None)
        tokens = getattr(u, "prompt_tokens", None) or getattr(u, "total_tokens", None)
        usage = {"input_tokens": tokens} if tokens is not None else None
        return EmbeddingResult([d.embedding for d in resp.data], usage=usage, raw=resp)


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
    - **Sem Responses API com MCP remoto** (só ``function``/``web_search`` — a
      doc lista ``mcp`` entre os tipos de tool ignorados): bloqueado como no
      OpenRouter.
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
    supports_parse_helper = False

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

    # A doc do Responses API do DeepSeek lista "mcp" entre os tipos de tool
    # IGNORADOS (só function/web_search são suportados) — sem MCP server-side.
    def _responses_client(self) -> Any:
        raise UnsupportedError(
            "DeepSeek não tem Responses API com MCP remoto (só function/web_search).",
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
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        comp.parsed = schema.model_validate_json(comp.text)
        return comp

    async def aparse(self, messages, schema, **params) -> Completion:
        kw = self._json_object_kwargs(messages, schema, params)
        try:
            resp = await self.aclient.chat.completions.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        comp.parsed = schema.model_validate_json(comp.text)
        return comp
