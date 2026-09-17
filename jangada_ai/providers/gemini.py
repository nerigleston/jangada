"""Provider Gemini (google-genai): texto, vision, streaming e structured via response_schema.

Async usa ``client.aio`` (espelha todos os métodos síncronos).
"""
from __future__ import annotations

import math
import os
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import ServerError, UnsupportedError, classify
from ..mcp import split_mcp
from ..message import (
    AudioPart,
    Completion,
    EmbeddingResult,
    ImagePart,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
)
from ..profiles import apply_profile
from .base import Provider


class GeminiProvider(Provider):
    name = "gemini"
    env_key = "GEMINI_API_KEY"

    def _resolve_api_key(self) -> str | None:
        return super()._resolve_api_key() or os.environ.get("GOOGLE_API_KEY")

    def _build_client(self) -> Any:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[gemini]"') from exc
        return genai.Client(api_key=self._resolve_api_key(), **self.client_kwargs)

    # google-genai tem um único Client; o async fica em client.aio
    def _build_async_client(self) -> Any:
        return self.client.aio

    @property
    def aclient(self) -> Any:
        return self.client.aio

    # --- tradução de mensagens (com vision e tools) ---
    def _contents(self, messages):
        from google.genai import types

        contents = []
        for m in messages:
            if m.role == "system":
                continue
            # A API do Gemini só aceita role="user"/"model" em Content — não tem
            # role nativo pra tool_result (diferente de OpenAI/Groq/Mistral).
            # Resultado de ferramenta vai como role="user" (mesmo tratamento do
            # Anthropic). Bug real: um role="tool" aqui passava despercebido em
            # modelos com validação mais frouxa (ex.: gemini-3-flash-preview) e
            # só estourava 400 em modelos com validação estrita (gemini-3.8-flash).
            role = "model" if m.role == "assistant" else "user"
            parts = []
            if isinstance(m.content, str):
                parts.append(types.Part(text=m.content))
            else:
                for p in m.content:
                    if isinstance(p, TextPart):
                        parts.append(types.Part(text=p.text))
                    elif isinstance(p, ImagePart):
                        parts.append(types.Part.from_bytes(data=p.data, mime_type=p.mime_type))
                    elif isinstance(p, ToolCallPart):
                        # Gemini 3.x exige o mesmo thought_signature de volta na
                        # function call ao reenviar o histórico (senão dá 400).
                        kw: dict[str, Any] = {
                            "function_call": types.FunctionCall(name=p.name, args=p.args)}
                        sig = p.metadata.get("gemini_thought_signature")
                        if sig is not None:
                            kw["thought_signature"] = sig
                        parts.append(types.Part(**kw))
                    elif isinstance(p, ToolResultPart):
                        # Gemini casa a resposta pelo NOME (o tool_call_id é o nome no Gemini)
                        parts.append(types.Part.from_function_response(
                            name=p.tool_call_id, response={"result": p.content}))
            contents.append(types.Content(role=role, parts=parts))
        return contents

    def _translate(self, params) -> dict[str, Any]:
        # canonical -> chaves do GenerateContentConfig
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k in ("tools", "tool_choice", "mcp_servers"):
                continue
            if k == "max_tokens":
                out["max_output_tokens"] = v
            elif k == "stop":
                # GenerateContentConfig exige lista; o canônico aceita str|list
                out["stop_sequences"] = [v] if isinstance(v, str) else v
            else:
                out[k] = v  # temperature, top_p, top_k, seed passam direto
        return out

    @staticmethod
    def _clean_schema(node: Any) -> Any:
        """Remove chaves de JSON Schema que o FunctionDeclaration do Gemini não
        aceita (`additionalProperties`, `$schema`, `title`) — comuns em schemas
        gerados pelo Pydantic. Recursivo."""
        if isinstance(node, dict):
            return {k: GeminiProvider._clean_schema(v) for k, v in node.items()
                    if k not in ("additionalProperties", "$schema", "title")}
        if isinstance(node, list):
            return [GeminiProvider._clean_schema(x) for x in node]
        return node

    def _tools_config(self, params) -> dict[str, Any]:
        """Monta tools + tool_config para o GenerateContentConfig."""
        from google.genai import types

        tools = params["tools"]
        decls = [
            types.FunctionDeclaration(
                name=t.name, description=t.description,
                parameters_json_schema=self._clean_schema(t.parameters))
            for t in tools
        ]
        cfg: dict[str, Any] = {
            "tools": [types.Tool(function_declarations=decls)],
            # passamos declarações (não callables) -> execução é manual
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        tc = params.get("tool_choice")
        if tc is not None:
            mode = {"auto": "AUTO", "required": "ANY", "any": "ANY", "none": "NONE"}.get(tc, "ANY")
            fcc = types.FunctionCallingConfig(mode=mode)
            if tc not in ("auto", "required", "any", "none"):  # nome de função
                fcc = types.FunctionCallingConfig(mode="ANY", allowed_function_names=[tc])
            cfg["tool_config"] = types.ToolConfig(function_calling_config=fcc)
        return cfg

    def _config(self, messages, params, schema=None):
        from google.genai import types

        system = "\n\n".join(
            m.content for m in messages if m.role == "system" and isinstance(m.content, str)
        ) or None
        cfg = self._translate(params)
        if system:
            cfg["system_instruction"] = system
        if schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_schema"] = schema
        if params.get("tools"):
            cfg.update(self._tools_config(params))
        if params.get("mcp_servers"):
            remote, sessions = split_mcp(params["mcp_servers"])
            if remote:
                raise UnsupportedError(
                    "Gemini usa MCP client-side (sessão assíncrona) — no complete() "
                    "(sync) passe um ClientSession manual (pacote mcp), ou use acomplete() "
                    "(a jangada abre o MCPServer(url=...) sozinha). Para MCP remoto sem "
                    "async, use Anthropic, OpenAI ou Groq.", provider=self.name)
            # o SDK do Gemini chama as tools do MCP automaticamente (function calling)
            cfg["tools"] = [*cfg.get("tools", []), *sessions]
        cfg, _ = apply_profile(self.name, self.model, cfg)
        self._wrap_thinking(cfg)
        return types.GenerateContentConfig(**cfg)

    @staticmethod
    def _wrap_thinking(cfg: dict[str, Any]) -> None:
        """Empacota `thinking_budget`/`thinking_level`/`include_thoughts` no objeto
        nativo `thinking_config` que o `GenerateContentConfig` espera.

        Assim o cliente passa só `thinking_budget` (ou `thinking_level`) e a jangada
        monta o shape certo. O perfil já converteu budget→level no Gemini 3.x (que
        rejeita budget) e level→budget no 2.5 (que rejeita level); aqui só se faz o
        empacotamento. Um `thinking_config` pronto (dict ou objeto) é respeitado.
        """
        from google.genai import types

        tc = cfg.get("thinking_config")
        if tc is not None:
            if isinstance(tc, dict):
                cfg["thinking_config"] = types.ThinkingConfig(**tc)
            for k in ("thinking_budget", "thinking_level", "include_thoughts"):
                cfg.pop(k, None)  # evita duplicar com o config explícito
            return
        kwargs = {}
        for k in ("thinking_budget", "thinking_level", "include_thoughts"):
            v = cfg.pop(k, None)
            if v is not None:
                kwargs[k] = v
        if kwargs:
            cfg["thinking_config"] = types.ThinkingConfig(**kwargs)

    @staticmethod
    def _tool_calls(resp) -> list[ToolCall]:
        """Extrai as function calls preservando o `thought_signature` de cada
        parte. O Gemini 3.x anexa esse signature opaco a cada function call e o
        exige de volta, sem alteração, quando o histórico é reenviado (multi-turno);
        guardá-lo em `ToolCall.metadata` sobrevive à normalização. Iteramos as
        parts do candidate (onde o signature mora, não em `resp.function_calls`) e
        caímos para `resp.function_calls` se o shape não trouxer parts."""
        calls: list[ToolCall] = []
        cands = getattr(resp, "candidates", None) or []
        content = getattr(cands[0], "content", None) if cands else None
        for part in (getattr(content, "parts", None) or []):
            fc = getattr(part, "function_call", None)
            if fc is None:
                continue
            meta: dict[str, Any] = {}
            sig = getattr(part, "thought_signature", None)
            if sig is not None:
                meta["gemini_thought_signature"] = sig
            # Gemini não tem id -> usa o nome
            calls.append(ToolCall(id=fc.name, name=fc.name, args=dict(fc.args or {}), metadata=meta))
        if not calls:  # shape sem parts (ex.: fakes de teste): usa a lista pronta
            calls = [
                ToolCall(id=fc.name, name=fc.name, args=dict(fc.args or {}))
                for fc in (getattr(resp, "function_calls", None) or [])
            ]
        return calls

    def _completion(self, resp, parsed=None) -> Completion:
        usage = None
        meta = getattr(resp, "usage_metadata", None)
        if meta:
            usage = {
                "input_tokens": getattr(meta, "prompt_token_count", None),
                "output_tokens": getattr(meta, "candidates_token_count", None),
            }
        tool_calls = self._tool_calls(resp)
        # resp.text levanta se a resposta só tem function_call; protege.
        try:
            texto = resp.text or ""
        except Exception:
            texto = ""
        # finish_reason vem do 1º candidate como enum; normaliza MAX_TOKENS -> "length".
        finish = None
        cands = getattr(resp, "candidates", None) or []
        if cands:
            fr = getattr(cands[0], "finish_reason", None)
            if fr is not None:
                name = getattr(fr, "name", None) or str(fr).rsplit(".", 1)[-1]
                finish = "length" if name == "MAX_TOKENS" else name
        return Completion(
            text=texto, model=self.model, provider=self.name, raw=resp, usage=usage,
            parsed=parsed, tool_calls=tool_calls, finish_reason=finish,
        )

    def _guard_resposta_vazia(self, comp: Completion) -> None:
        """O Gemini às vezes devolve uma resposta sem texto E sem tool_calls
        (`parts=None`, `finish_reason=STOP`, 0 tokens de saída) — confirmado por
        um usuário: ~8% das chamadas com tools, sem relação com o código da
        jangada. Não é uma resposta válida (um sucesso de verdade sempre tem
        texto OU tool_calls); sem essa proteção, o `Completion` vazio passava
        como se fosse a resposta final. Levanta `ServerError` — já entra no
        retry-com-backoff e no fallback existentes (está em `TRANSIENT`/
        `DEFAULT_FAILOVER`). `finish_reason` fora de STOP/None (ex.: bloqueio
        por SAFETY) não é esse caso — fica de fora de propósito."""
        if comp.tool_calls or comp.text:
            return
        if comp.finish_reason not in (None, "STOP", "stop"):
            return
        if (comp.usage or {}).get("output_tokens"):
            return
        raise ServerError(
            "Gemini devolveu resposta vazia (sem texto nem tool_calls, "
            f"finish_reason={comp.finish_reason!r}) — provável falha transitória "
            "do provider.",
            provider=self.name,
        )

    def _guard_mcp_sync(self, params) -> None:
        """MCP por sessão no Gemini exige o cliente async (a sessão é assíncrona)."""
        if params.get("mcp_servers"):
            _, sessions = split_mcp(params["mcp_servers"])
            if sessions:
                raise UnsupportedError(
                    "MCP client-side no Gemini é assíncrono: use acomplete().",
                    provider=self.name)

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        self._guard_mcp_sync(params)
        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params),
            )
        except Exception as e:
            raise classify(e, self.name) from e
        comp = self._completion(resp)
        self._guard_resposta_vazia(comp)
        return comp

    async def _open_remote_mcp(self, remote: list[Any], stack: Any) -> list[Any]:
        """Abre um `MCPClient` (cliente próprio da jangada) por `MCPServer(url=...)`
        e devolve as sessões brutas (`ClientSession`) prontas para o
        `automatic_function_calling` do Gemini — client-side é o único jeito do
        SDK dele, então a jangada abre a conexão sozinha em vez de exigir uma
        sessão manual do usuário (que só o Gemini precisaria montar à mão).
        `stack` é o `AsyncExitStack` do `acomplete()`: a conexão dura só a
        chamada.

        `allowed_tools`/`require_approval` do `MCPServer` viram `UnsupportedError`
        em vez de serem ignorados em silêncio: no Anthropic/OpenAI/Groq eles
        realmente filtram/gateiam, e ignorar em silêncio no Gemini quebraria a
        promessa de trocar de provider sem mudar o código (o mesmo `MCPServer`
        se comportaria diferente dependendo de quem executa a chamada). O SDK do
        Gemini lista as tools e executa sozinho (`session.list_tools()` direto,
        sem hook de filtro) — ainda não dá pra filtrar por esse caminho; use
        `MCPClient`/`run_agent` (que têm `allowed_tools=`) se precisar restringir."""
        from ..mcp import MCPClient

        sessoes = []
        for srv in remote:
            if srv.allowed_tools:
                raise UnsupportedError(
                    f"MCPServer(url=..., allowed_tools=...) ainda não é filtrado "
                    f"no Gemini (servidor '{srv.name}') — use MCPClient/run_agent "
                    "(que têm allowed_tools=) ou remova allowed_tools.",
                    provider=self.name)
            if srv.require_approval != "never":
                raise UnsupportedError(
                    f"MCPServer(url=..., require_approval={srv.require_approval!r}) "
                    f"não é suportado no Gemini (servidor '{srv.name}') — o "
                    "client-side sempre executa direto, sem aprovação manual.",
                    provider=self.name)
            client = MCPClient(url=srv.url, auth_token=srv.authorization_token)
            await stack.enter_async_context(client)
            sessoes.append(client._session)
        return sessoes

    async def acomplete(self, messages, **params) -> Completion:
        from contextlib import AsyncExitStack

        async with AsyncExitStack() as stack:
            if params.get("mcp_servers"):
                remote, sessions = split_mcp(params["mcp_servers"])
                if remote:
                    extra_sessions = await self._open_remote_mcp(remote, stack)
                    params = {**params, "mcp_servers": [*sessions, *extra_sessions]}
            try:
                resp = await self.aclient.models.generate_content(
                    model=self.model,
                    contents=self._contents(messages),
                    config=self._config(messages, params),
                )
            except Exception as e:
                raise classify(e, self.name) from e
            comp = self._completion(resp)
            self._guard_resposta_vazia(comp)
            return comp

    # --- structured ---
    def parse(self, messages, schema, **params) -> Completion:
        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params, schema=schema),
            )
        except Exception as e:
            raise classify(e, self.name) from e
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)  # antes de ler resp.parsed (JSON cortado)
        comp.parsed = resp.parsed
        return comp

    async def aparse(self, messages, schema, **params) -> Completion:
        try:
            resp = await self.aclient.models.generate_content(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params, schema=schema),
            )
        except Exception as e:
            raise classify(e, self.name) from e
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        comp.parsed = resp.parsed
        return comp

    # --- streaming ---
    def stream(self, messages, **params) -> Iterator[str]:
        try:
            for chunk in self.client.models.generate_content_stream(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params),
            ):
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            raise classify(e, self.name) from e

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        try:
            stream = await self.aclient.models.generate_content_stream(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params),
            )
            async for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            raise classify(e, self.name) from e

    # --- transcrição de áudio (multimodal: áudio inline + instrução) ---
    def _audio_contents(self, audio: AudioPart, prompt: str):
        from google.genai import types

        return [
            types.Part.from_bytes(data=audio.data, mime_type=audio.mime_type),
            types.Part(text=prompt),
        ]

    def transcribe(self, audio: AudioPart, *, prompt: str | None = None, **opts) -> Completion:
        instrucao = prompt or "Transcreva o áudio em texto, sem comentários adicionais."
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=self._audio_contents(audio, instrucao)
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    async def atranscribe(self, audio: AudioPart, *, prompt: str | None = None, **opts) -> Completion:
        instrucao = prompt or "Transcreva o áudio em texto, sem comentários adicionais."
        try:
            resp = await self.aclient.models.generate_content(
                model=self.model, contents=self._audio_contents(audio, instrucao)
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    # --- embeddings (embed_content; task -> task_type) ---
    _TASKS = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}
    # A API do Gemini aceita no máximo 100 textos por BatchEmbedContentsRequest.
    _MAX_BATCH = 100

    def _embed_config(self, task: str | None, opts: dict):
        from google.genai import types

        cfg: dict = dict(opts)  # ex.: output_dimensionality, title
        if task:
            cfg["task_type"] = self._TASKS.get(task, task)
        return types.EmbedContentConfig(**cfg) if cfg else None

    @classmethod
    def _resolve_batch_size(cls, batch_size: int) -> int:
        """Valida o tamanho do lote: inteiro em 1..100 (limite da API do Gemini)."""
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise ValueError(f"batch_size deve ser um inteiro (recebido: {batch_size!r}).")
        if not 1 <= batch_size <= cls._MAX_BATCH:
            raise ValueError(
                f"batch_size deve estar entre 1 e {cls._MAX_BATCH} (recebido: {batch_size})."
            )
        return batch_size

    def embed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int = _MAX_BATCH, **opts,
    ) -> list[list[float]]:
        size = self._resolve_batch_size(batch_size)
        cfg = self._embed_config(task, opts)
        out: list[list[float]] = []
        input_tokens = 0
        usage_sources: set[str] = set()
        responses = []
        for i in range(0, len(texts), size):  # respeita o limite de 100/lote
            batch = texts[i : i + size]
            try:
                resp = self.client.models.embed_content(
                    model=self.model, contents=batch, config=cfg
                )
            except Exception as e:
                raise classify(e, self.name) from e
            responses.append(resp)
            meta = getattr(resp, "usage_metadata", None)
            tokens = getattr(meta, "prompt_token_count", 0) or 0
            if tokens:
                usage_sources.add("provider")
            else:
                try:
                    counted = self.client.models.count_tokens(
                        model=self.model, contents=batch
                    )
                    tokens = getattr(counted, "total_tokens", 0) or 0
                except Exception:
                    tokens = 0
                if tokens:
                    usage_sources.add("count_tokens")
                else:
                    tokens = self._estimate_embedding_tokens(batch)
                    usage_sources.add("estimated")
            input_tokens += tokens
            out.extend(list(e.values) for e in resp.embeddings)
        usage = self._embedding_usage(input_tokens, usage_sources)
        return EmbeddingResult(out, usage=usage, raw=responses)

    async def aembed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int = _MAX_BATCH, **opts,
    ) -> list[list[float]]:
        size = self._resolve_batch_size(batch_size)
        cfg = self._embed_config(task, opts)
        out: list[list[float]] = []
        input_tokens = 0
        usage_sources: set[str] = set()
        responses = []
        for i in range(0, len(texts), size):  # respeita o limite de 100/lote
            batch = texts[i : i + size]
            try:
                resp = await self.aclient.models.embed_content(
                    model=self.model, contents=batch, config=cfg
                )
            except Exception as e:
                raise classify(e, self.name) from e
            responses.append(resp)
            meta = getattr(resp, "usage_metadata", None)
            tokens = getattr(meta, "prompt_token_count", 0) or 0
            if tokens:
                usage_sources.add("provider")
            else:
                try:
                    counted = await self.aclient.models.count_tokens(
                        model=self.model, contents=batch
                    )
                    tokens = getattr(counted, "total_tokens", 0) or 0
                except Exception:
                    tokens = 0
                if tokens:
                    usage_sources.add("count_tokens")
                else:
                    tokens = self._estimate_embedding_tokens(batch)
                    usage_sources.add("estimated")
            input_tokens += tokens
            out.extend(list(e.values) for e in resp.embeddings)
        usage = self._embedding_usage(input_tokens, usage_sources)
        return EmbeddingResult(out, usage=usage, raw=responses)

    @staticmethod
    def _estimate_embedding_tokens(texts: list[str]) -> int:
        """Último fallback: aproximação oficial de ~4 caracteres por token."""
        chars = sum(len(str(text)) for text in texts)
        return max(1, math.ceil(chars / 4)) if chars else 0

    @staticmethod
    def _embedding_usage(input_tokens: int, sources: set[str]) -> dict | None:
        if not input_tokens:
            return None
        if "estimated" in sources:
            source = "estimated"
        elif "count_tokens" in sources:
            source = "count_tokens"
        else:
            source = "provider"
        return {
            "input_tokens": input_tokens,
            "source": source,
            "estimated": source == "estimated",
        }


class VertexProvider(GeminiProvider):
    """Vertex AI (Google Cloud) via ``google-genai`` em modo Vertex
    (``vertexai=True``). Mesma tradução/recursos do `GeminiProvider` — só muda a
    construção do cliente: em vez de API key, usa **ADC** (Application Default
    Credentials) + ``project``/``location``.

    Config por env: ``GOOGLE_CLOUD_PROJECT`` e ``GOOGLE_CLOUD_LOCATION`` (ou
    ``project=``/``location=`` no construtor). Autentique com
    ``gcloud auth application-default login`` ou uma service account
    (``GOOGLE_APPLICATION_CREDENTIALS``). Ex.: ``LLM("vertex", "gemini-2.5-flash")``.
    """
    name = "vertex"
    env_key = None  # Vertex usa ADC, não API key

    def _resolve_api_key(self) -> str | None:
        return None

    def _build_client(self) -> Any:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[gemini]"') from exc
        kwargs = dict(self.client_kwargs)
        project = kwargs.pop("project", None) or os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = (
            kwargs.pop("location", None)
            or os.environ.get("GOOGLE_CLOUD_LOCATION")
            or "us-central1"
        )
        return genai.Client(vertexai=True, project=project, location=location, **kwargs)
