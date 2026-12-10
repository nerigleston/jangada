"""Provider Ollama (SDK oficial ``ollama``, API nativa ``/api/chat`` e ``/api/embed``).

Roda modelos **locais** (``http://localhost:11434``, sem chave) ou na **Ollama
Cloud** (``host="https://ollama.com"`` + ``OLLAMA_API_KEY``). Usamos a API
NATIVA (não a compatibilidade OpenAI em ``/v1``) porque só ela expõe
``options.num_ctx``, ``keep_alive``, ``format`` com JSON Schema e ``think``.

Mapa de tradução:

- params canônicos → ``options`` (``temperature``/``top_p``/``top_k``/``seed``/
  ``stop``; ``max_tokens`` → ``num_predict``). ``think``, ``keep_alive``,
  ``format``, ``logprobs``/``top_logprobs`` vão no topo do request; qualquer
  outra chave de ``extra=`` (``num_ctx``, ``min_p``, ``repeat_penalty``...) vai
  em ``options``. ``extra={"options": {...}}`` também funciona (merge).
- vision: ``ImagePart`` → ``images=[base64]`` na própria mensagem.
- tools: formato ``function`` (dialeto OpenAI). O Ollama NÃO devolve id por
  chamada — geramos ``"nome#i"`` (estável por resposta). O resultado volta como
  ``role="tool"`` + ``tool_name`` (é o que a API usa para casar a resposta).
- thinking (``think=True``/``"low"``/``"medium"``/``"high"``): o raciocínio vem
  em ``message.thinking`` e NÃO entra em ``Completion.text``. Fica em
  ``Completion.raw.message.thinking``; quando há tool calls ele é preservado no
  ``metadata`` da 1ª chamada e reenviado no histórico (como o SDK faz no loop).
- structured output: ``format=Schema.model_json_schema()`` + ``model_validate_json``
  (tolera cercas ```json). A Ollama Cloud (hoje) não suporta ``format``.

Detalhe de implementação: o chat é enviado pelo ``_request`` do SDK com o
payload já montado. O caminho público ``client.chat(tools=...)`` revalida as
tools no modelo ``ollama.Tool``, que DESCARTA schema aninhado (``properties``
de objetos, ``anyOf``, ``$ref`` fora do topo) — quebraria tools com parâmetros
Pydantic. Se o SDK um dia remover ``_request``, caímos no ``chat()`` público.
"""
from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import (
    APIConnectionError,
    LLMError,
    NotFoundError,
    ServerError,
    UnsupportedError,
    classify,
)
from ..message import (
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
)
from ..profiles import apply_profile
from .base import Provider

_log = logging.getLogger("jangada_ai")

DEFAULT_HOST = "http://localhost:11434"
CLOUD_HOST = "https://ollama.com"

# chaves que vão no TOPO do request /api/chat (o resto de params vira `options`)
_TOP_LEVEL = ("think", "keep_alive", "format", "logprobs", "top_logprobs")
# params que a jangada usa internamente e nunca vão para o request
# (parallel_tool_calls: a API do Ollama não tem; descartado)
_INTERNAL = ("tools", "tool_choice", "parallel_tool_calls", "mcp_servers", "schema")

# --- web_search/web_fetch como tools NATIVAS (execução client-side) ---
# A API do Ollama não executa tools do lado do servidor: `web_search()`/`web_fetch()`
# viram function tools que o modelo chama e ESTE adapter executa (pela API de busca
# da Ollama Cloud), devolvendo o resultado ao modelo até a resposta final — o
# usuário vê só a resposta + `server_tool_calls`/`citations`, como nos outros
# providers. Exige OLLAMA_API_KEY.
_WEB_SPECS = {
    "web_search": ("Busca na web e devolve os resultados mais relevantes (título, URL e trecho).",
                   {"type": "object",
                    "properties": {"query": {"type": "string", "description": "o que buscar"},
                                   "max_results": {"type": "integer",
                                                   "description": "1 a 10 (padrão 5)"}},
                    "required": ["query"]}),
    "web_fetch": ("Baixa o conteúdo de uma página da web (texto) a partir da URL.",
                  {"type": "object",
                   "properties": {"url": {"type": "string", "description": "URL da página"}},
                   "required": ["url"]}),
}
_WEB_MAX_ROUNDS = 5           # rodadas de busca antes de forçar a resposta final
_WEB_RESULT_CHARS = 1500      # trecho por resultado de busca enviado ao modelo
_WEB_FETCH_CHARS = 8000       # conteúdo de página enviado ao modelo (padrão)
_WEB_TURNS_KEY = "ollama_web_turns"

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _g(obj: Any, key: str, default: Any = None) -> Any:
    """Lê `key` de objeto do SDK (pydantic) OU de dict (fakes/fallbacks)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OllamaProvider(Provider):
    name = "ollama"
    env_key = "OLLAMA_API_KEY"  # opcional: só a Ollama Cloud exige
    # web_search/web_fetch executados client-side (ver _WEB_SPECS); sem payload cru
    native_tool_kinds = frozenset(_WEB_SPECS)

    # --- construção do cliente (lazy, import dentro do método) ---
    def _host(self) -> str:
        kw = self.client_kwargs
        return kw.get("host") or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST

    def _client_args(self) -> dict[str, Any]:
        kwargs = dict(self.client_kwargs)
        kwargs["host"] = self._host()
        key = self._resolve_api_key()
        if key:
            headers = dict(kwargs.get("headers") or {})
            if not any(k.lower() == "authorization" for k in headers):
                headers["Authorization"] = f"Bearer {key}"
            kwargs["headers"] = headers
        return kwargs

    def _build_client(self) -> Any:
        try:
            from ollama import Client
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[ollama]"') from exc
        return Client(**self._client_args())

    def _build_async_client(self) -> Any:
        try:
            from ollama import AsyncClient
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[ollama]"') from exc
        return AsyncClient(**self._client_args())

    # --- erros: dicas específicas do Ollama por cima do classify ---
    def _err(self, e: BaseException) -> LLMError:
        if isinstance(e, LLMError):
            return e
        status = getattr(e, "status_code", None)
        msg = str(getattr(e, "error", None) or e)
        if status == 404 or (status in (None, -1) and "not found" in msg.lower()
                              and "model" in msg.lower()):
            return NotFoundError(
                f"[{self.name}] modelo '{self.model}' não encontrado no servidor "
                f"({self._host()}): {msg}. Baixe com: ollama pull {self.model}",
                provider=self.name, status_code=404, original=e)
        if isinstance(e, ConnectionError) or type(e).__name__ == "ConnectError":
            return APIConnectionError(
                f"[{self.name}] não consegui conectar ao Ollama em {self._host()}. "
                "O servidor está rodando? (ollama serve) — ou ajuste host=/OLLAMA_HOST.",
                provider=self.name, original=e)
        if status == -1:
            # erro dentro do stream NDJSON (HTTP já era 200): falha ao rodar o modelo
            return ServerError(f"[{self.name}] {msg}", provider=self.name, original=e)
        return classify(e, self.name, request=True)

    # --- tradução de mensagens ---
    @staticmethod
    def _tool_names(messages: list[Message]) -> dict[str, str]:
        """id da tool call -> nome da função (o resultado precisa do NOME)."""
        names: dict[str, str] = {}
        for m in messages:
            if isinstance(m.content, list):
                for p in m.content:
                    if isinstance(p, ToolCallPart):
                        names[p.id] = p.name
        return names

    def _msgs(self, messages: list[Message]) -> list[dict[str, Any]]:
        names = self._tool_names(messages)
        out: list[dict[str, Any]] = []
        for m in messages:
            turnos = (getattr(m, "metadata", None) or {}).get(_WEB_TURNS_KEY)
            if m.role == "assistant" and turnos:
                out.extend(turnos)  # buscas feitas pelo adapter antes desta resposta
            if isinstance(m.content, str):
                out.append({"role": m.role, "content": m.content})
                continue
            if any(isinstance(p, ToolResultPart) for p in m.content):
                for p in m.content:
                    if isinstance(p, ToolResultPart):
                        nome = names.get(p.tool_call_id) or p.tool_call_id.split("#", 1)[0]
                        conteudo = f"[erro] {p.content}" if p.is_error else p.content
                        out.append({"role": "tool", "tool_name": nome, "content": conteudo})
                continue
            texto = "".join(p.text for p in m.content if isinstance(p, TextPart))
            msg: dict[str, Any] = {"role": m.role, "content": texto}
            imagens = [p.b64 for p in m.content if isinstance(p, ImagePart)]
            if imagens:
                msg["images"] = imagens
            calls = [p for p in m.content if isinstance(p, ToolCallPart)]
            if calls:
                msg["tool_calls"] = [
                    {"function": {"name": c.name, "arguments": c.args}} for c in calls]
                thinking = next((c.metadata.get("ollama_thinking") for c in calls
                                 if c.metadata.get("ollama_thinking")), None)
                if thinking:
                    msg["thinking"] = thinking
            out.append(msg)
        return out

    @staticmethod
    def _format_tools(tools) -> list[dict[str, Any]]:
        from ..native_tools import NativeTool
        from ..tools import description_with_examples

        if any(isinstance(t, NativeTool) for t in tools):
            raise UnsupportedError(
                "web_search/web_fetch no Ollama só funcionam em complete/acomplete (o "
                "adapter executa as buscas num loop); stream/parse não suportam.",
                provider="ollama")
        return [
            {"type": "function",
             "function": {"name": t.name, "description": description_with_examples(t),
                          "parameters": t.parameters}}
            for t in tools
        ]

    # canônico -> nativo (plano). O split options/topo acontece em _kwargs,
    # DEPOIS do apply_profile (ordem do invariante: _translate -> apply_profile).
    def _translate(self, params) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k in _INTERNAL:
                continue
            if k == "max_tokens":
                out["num_predict"] = v
            else:
                out[k] = v  # temperature, top_p, top_k, seed, stop, num_ctx, think...
        return out

    def _kwargs(self, messages, params, *, stream: bool = False) -> dict[str, Any]:
        if params.get("mcp_servers"):
            raise UnsupportedError(
                "MCP server-side não é suportado no provider 'ollama'. Use "
                "MCPClient/run_agent (client-side), que funciona com qualquer provider.",
                provider=self.name)
        native = self._translate(params)
        native, avisos = apply_profile(
            self.name, self.model, native, profile_model=getattr(self, "profile_model", None))
        for aviso in avisos:
            _log.debug("profile: %s", aviso)
        options: dict[str, Any] = dict(native.pop("options", None) or {})
        top: dict[str, Any] = {}
        for k, v in native.items():
            if k in _TOP_LEVEL:
                top[k] = v
            else:
                options[k] = v
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._msgs(messages),
            "stream": stream,
            **top,
        }
        if options:
            payload["options"] = options
        tools = params.get("tools")
        tool_choice = params.get("tool_choice")
        if tools and tool_choice != "none":
            payload["tools"] = self._format_tools(tools)
            if tool_choice not in (None, "auto"):
                # a API do Ollama não tem tool_choice: o modelo decide sozinho
                _log.debug("ollama: tool_choice=%r ignorado (não suportado pela API)",
                           tool_choice)
        return payload

    # --- chamada nativa (ver docstring do módulo sobre o `_request`) ---
    @staticmethod
    def _response_class() -> Any:
        from ollama import ChatResponse

        return ChatResponse

    def _chat(self, client: Any, payload: dict[str, Any]) -> Any:
        req = getattr(client, "_request", None)
        if callable(req):
            return req(self._response_class(), "POST", "/api/chat",
                       json=payload, stream=payload["stream"])
        return client.chat(**payload)  # pragma: no cover (SDK sem _request)

    # --- resposta -> Completion ---
    @staticmethod
    def _usage(resp: Any) -> dict[str, Any] | None:
        inp = _g(resp, "prompt_eval_count")
        out = _g(resp, "eval_count")
        if inp is None and out is None:
            return None
        usage: dict[str, Any] = {"input_tokens": inp or 0, "output_tokens": out or 0}
        cached = _g(resp, "prompt_eval_cached_count")
        if cached:
            usage["cache_read_tokens"] = cached
        durs = {}
        for campo in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
            ns = _g(resp, campo)
            if isinstance(ns, (int, float)):
                durs[campo.removesuffix("_duration")] = ns / 1e6  # ns -> ms
        if durs:
            usage["durations_ms"] = durs
        return usage

    @staticmethod
    def _finish(done_reason: Any, has_tools: bool) -> str | None:
        if has_tools:
            return "tool_calls"
        return done_reason or None  # "stop" / "length" / "load" / "unload"

    def _tool_calls(self, msg: Any) -> list[ToolCall]:
        calls: list[ToolCall] = []
        thinking = _g(msg, "thinking")
        for i, tc in enumerate(_g(msg, "tool_calls") or []):
            fn = _g(tc, "function")
            nome = _g(fn, "name") or ""
            raw_args = _g(fn, "arguments")
            meta: dict[str, Any] = {}
            if isinstance(raw_args, str):  # alguns modelos devolvem JSON-string
                try:
                    args = json.loads(raw_args or "{}")
                    if not isinstance(args, dict):
                        raise TypeError("arguments não é um objeto JSON")
                except (json.JSONDecodeError, TypeError) as exc:
                    _log.debug("tool_call %r com arguments inválido: %r (%s)", nome, raw_args, exc)
                    args, meta = {}, {"raw_arguments": raw_args, "args_error": True}
            else:
                args = dict(raw_args or {})
            if i == 0 and thinking:
                meta["ollama_thinking"] = thinking
            call_id = _g(tc, "id") or f"{nome}#{i}"
            calls.append(ToolCall(id=call_id, name=nome, args=args, metadata=meta))
        return calls

    def _completion(self, resp: Any) -> Completion:
        try:
            msg = _g(resp, "message")
            if msg is None:
                raise ServerError(f"[{self.name}] resposta sem `message`", provider=self.name)
            tool_calls = self._tool_calls(msg)
            return Completion(
                text=_g(msg, "content") or "",
                model=self.model,
                provider=self.name,
                raw=resp,
                usage=self._usage(resp),
                tool_calls=tool_calls,
                finish_reason=self._finish(_g(resp, "done_reason"), bool(tool_calls)),
            )
        except LLMError:
            raise
        except Exception as e:  # shape inesperado nunca escapa cru
            raise classify(e, self.name, request=True) from e

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        if self._web_natives(params):
            return self._web_loop(messages, params)
        return self._complete_once(messages, params)

    async def acomplete(self, messages, **params) -> Completion:
        if self._web_natives(params):
            return await self._aweb_loop(messages, params)
        return await self._acomplete_once(messages, params)

    def _complete_once(self, messages, params) -> Completion:
        payload = self._kwargs(messages, params)
        try:
            resp = self._chat(self.client, payload)
        except Exception as e:
            raise self._err(e) from e
        return self._completion(resp)

    async def _acomplete_once(self, messages, params) -> Completion:
        payload = self._kwargs(messages, params)
        try:
            resp = await self._chat(self.aclient, payload)
        except Exception as e:
            raise self._err(e) from e
        return self._completion(resp)

    # --- loop client-side de web_search/web_fetch (paridade sync/async) ---
    @staticmethod
    def _web_natives(params) -> bool:
        from ..native_tools import NativeTool

        return any(isinstance(t, NativeTool) for t in params.get("tools") or [])

    def _web_setup(self, params) -> tuple[dict[str, Any], dict[str, Any], set[str]]:
        """-> (params com as tools de busca como function tools, NativeTool por nome,
        nomes das function tools do usuário)."""
        from ..tools import Tool, split_tools

        funcs, natives = split_tools(params.get("tools") or [])
        self._require_key()
        web = {nt.kind: nt for nt in natives}
        do_usuario = {f.name for f in funcs}
        colisao = do_usuario & set(web)
        if colisao:
            raise UnsupportedError(
                f"function tool do usuário com nome reservado {sorted(colisao)} junto de "
                "web_search()/web_fetch() — renomeie a sua.", provider=self.name)
        injetadas = [Tool(name=k, description=_WEB_SPECS[k][0], parameters=_WEB_SPECS[k][1])
                     for k in web]
        return {**params, "tools": [*funcs, *injetadas]}, web, do_usuario

    @staticmethod
    def _web_limit(nt: Any, chave: str, padrao: int) -> int:
        try:
            return max(1, int(nt.opts_for("ollama").get(chave) or padrao))
        except (TypeError, ValueError):
            return padrao

    def _web_result(self, call: ToolCall, nt: Any, dados: Any,
                    erro: str | None) -> tuple[str, ServerToolCall, list[Citation]]:
        """Formata o resultado para o modelo + ServerToolCall + citações."""
        if erro is not None:
            return (f"[erro] {erro}",
                    ServerToolCall(type=call.name, input=call.args, output={"error": erro},
                                   id=call.id), [])
        if call.name == "web_search":
            por_item = self._web_limit(nt, "max_result_chars", _WEB_RESULT_CHARS)
            linhas = [f"{r['title']}\n{r['url']}\n{(r['content'] or '')[:por_item]}"
                      for r in dados]
            cites = [Citation(url=r["url"], title=r["title"] or None,
                              cited_text=(r["content"] or "")[:300] or None, source="web")
                     for r in dados if r.get("url")]
            texto = "\n\n".join(linhas) or "(nenhum resultado)"
            return texto, ServerToolCall(type="web_search", input=call.args, output=dados,
                                         id=call.id), cites
        limite = self._web_limit(nt, "max_content_chars", _WEB_FETCH_CHARS)
        conteudo = (dados.get("content") or "")[:limite]
        texto = f"{dados.get('title') or ''}\n{dados.get('url')}\n\n{conteudo}".strip()
        cite = [Citation(url=dados.get("url"), title=dados.get("title") or None, source="web")]
        return texto, ServerToolCall(type="web_fetch", input=call.args, output=dados,
                                     id=call.id), cite

    @staticmethod
    def _search_n(call: ToolCall, nt: Any) -> int:
        """Nº de resultados: o que o modelo pediu (1..10), limitado pelo
        `web_search(max_results=...)` do usuário quando houver."""
        try:
            pedido = int(call.args.get("max_results") or 5)
        except (TypeError, ValueError):
            pedido = 5
        teto = nt.opts_for("ollama").get("max_results")
        try:
            if teto is not None:
                pedido = min(pedido, int(teto))
        except (TypeError, ValueError):
            pass
        return max(1, min(pedido, 10))

    @staticmethod
    def _web_args(call: ToolCall) -> tuple[Any, str | None]:
        if call.name == "web_search":
            q = call.args.get("query")
            return (q, None) if isinstance(q, str) and q.strip() else (None, "faltou 'query'")
        url = call.args.get("url")
        return (url, None) if isinstance(url, str) and url.strip() else (None, "faltou 'url'")

    @staticmethod
    def _sum_usage(total: dict[str, Any] | None, u: dict[str, Any] | None) -> dict[str, Any] | None:
        if not u:
            return total
        total = dict(total or {})
        for k, v in u.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                total[k] = (total.get(k) or 0) + v
            elif isinstance(v, dict):
                sub = dict(total.get(k) or {})
                for kk, vv in v.items():
                    if isinstance(vv, (int, float)):
                        sub[kk] = (sub.get(kk) or 0) + vv
                total[k] = sub
        return total

    def _web_finish(self, comp: Completion, web: dict[str, Any], usage, calls, cites,
                    turnos, pendentes: list[ToolCall]) -> Completion:
        reqs: dict[str, int] = {}
        for c in calls:
            if not isinstance(c.output, dict) or "error" not in c.output:
                reqs[c.type] = reqs.get(c.type, 0) + 1
        if reqs:
            usage = dict(usage or {})
            usage["server_tool_requests"] = reqs
        vistos: set[str] = set()
        unicas: list[Citation] = []
        for c in cites:
            if c.url and c.url not in vistos:
                vistos.add(c.url)
                unicas.append(c)
        meta = dict(comp.metadata or {})
        if turnos:
            meta[_WEB_TURNS_KEY] = turnos
        comp.usage = usage
        comp.tool_calls = pendentes
        comp.finish_reason = "tool_calls" if pendentes else (
            comp.finish_reason if comp.finish_reason != "tool_calls" else "stop")
        comp.server_tool_calls = [*comp.server_tool_calls, *calls]
        comp.citations = [*comp.citations, *unicas]
        comp.metadata = meta
        return comp

    def _web_step(self, comp: Completion, web: dict[str, Any]):
        web_calls = [c for c in comp.tool_calls if c.name in web]
        user_calls = [c for c in comp.tool_calls if c.name not in web]
        return web_calls, user_calls

    def _web_turn(self, comp: Completion, web_calls, resultados) -> list[Message]:
        """Mensagens da rodada: assistant só com as chamadas de busca + resultados."""
        partes: list[Any] = []
        if comp.text:
            partes.append(TextPart(comp.text))
        partes.extend(ToolCallPart(id=c.id, name=c.name, args=c.args, metadata=c.metadata)
                      for c in web_calls)
        return [Message("assistant", partes),
                Message("tool", [ToolResultPart(tool_call_id=c.id, content=txt,
                                                is_error=txt.startswith("[erro]"))
                                 for c, txt in zip(web_calls, resultados)])]

    def _web_loop(self, messages, params) -> Completion:
        params2, web, _ = self._web_setup(params)
        sem_web = {**params, "tools": [t for t in params2["tools"] if t.name not in web] or None}
        work = list(messages)
        extra: list[Message] = []
        usage = None
        calls: list[ServerToolCall] = []
        cites: list[Citation] = []
        for rodada in range(_WEB_MAX_ROUNDS + 1):
            comp = self._complete_once(work, params2 if rodada < _WEB_MAX_ROUNDS else sem_web)
            usage = self._sum_usage(usage, comp.usage)
            web_calls, user_calls = self._web_step(comp, web)
            if not web_calls:
                return self._web_finish(comp, web, usage, calls, cites, self._msgs(extra),
                                        user_calls)
            textos = []
            for c in web_calls:
                alvo, erro = self._web_args(c)
                dados = None
                if erro is None:
                    try:
                        dados = (self.web_search(alvo, self._search_n(c, web[c.name]))
                                 if c.name == "web_search" else self.web_fetch(alvo))
                    except LLMError as e:
                        erro = str(e)
                txt, sc, cc = self._web_result(c, web[c.name], dados, erro)
                textos.append(txt)
                calls.append(sc)
                cites.extend(cc)
            turno = self._web_turn(comp, web_calls, textos)
            work.extend(turno)
            extra.extend(turno)
            if user_calls:  # o modelo também pediu tools do usuário: devolve p/ ele
                comp.text = ""
                return self._web_finish(comp, web, usage, calls, cites, self._msgs(extra),
                                        user_calls)
        raise ServerError(f"[{self.name}] loop de busca não terminou", provider=self.name)  # pragma: no cover

    async def _aweb_loop(self, messages, params) -> Completion:
        params2, web, _ = self._web_setup(params)
        sem_web = {**params, "tools": [t for t in params2["tools"] if t.name not in web] or None}
        work = list(messages)
        extra: list[Message] = []
        usage = None
        calls: list[ServerToolCall] = []
        cites: list[Citation] = []
        for rodada in range(_WEB_MAX_ROUNDS + 1):
            comp = await self._acomplete_once(
                work, params2 if rodada < _WEB_MAX_ROUNDS else sem_web)
            usage = self._sum_usage(usage, comp.usage)
            web_calls, user_calls = self._web_step(comp, web)
            if not web_calls:
                return self._web_finish(comp, web, usage, calls, cites, self._msgs(extra),
                                        user_calls)
            textos = []
            for c in web_calls:
                alvo, erro = self._web_args(c)
                dados = None
                if erro is None:
                    try:
                        dados = (await self.aweb_search(alvo, self._search_n(c, web[c.name]))
                                 if c.name == "web_search" else await self.aweb_fetch(alvo))
                    except LLMError as e:
                        erro = str(e)
                txt, sc, cc = self._web_result(c, web[c.name], dados, erro)
                textos.append(txt)
                calls.append(sc)
                cites.extend(cc)
            turno = self._web_turn(comp, web_calls, textos)
            work.extend(turno)
            extra.extend(turno)
            if user_calls:
                comp.text = ""
                return self._web_finish(comp, web, usage, calls, cites, self._msgs(extra),
                                        user_calls)
        raise ServerError(f"[{self.name}] loop de busca não terminou", provider=self.name)  # pragma: no cover

    # --- structured output (format = JSON Schema) ---
    @staticmethod
    def _json_text(text: str) -> str:
        m = _FENCE.match(text or "")
        return m.group(1) if m else (text or "")

    def _finish_parse(self, resp: Any, schema: Any) -> Completion:
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        texto = self._json_text(comp.text)
        # ValidationError sobe cru de propósito: o client vira OutputValidationError
        comp.parsed = schema.model_validate_json(texto)
        comp.text = texto
        return comp

    def _parse_payload(self, messages, schema, params) -> dict[str, Any]:
        payload = self._kwargs(messages, params)
        payload["format"] = schema.model_json_schema()
        return payload

    def parse(self, messages, schema, **params) -> Completion:
        payload = self._parse_payload(messages, schema, params)
        try:
            resp = self._chat(self.client, payload)
        except Exception as e:
            raise self._err(e) from e
        return self._finish_parse(resp, schema)

    async def aparse(self, messages, schema, **params) -> Completion:
        payload = self._parse_payload(messages, schema, params)
        try:
            resp = await self._chat(self.aclient, payload)
        except Exception as e:
            raise self._err(e) from e
        return self._finish_parse(resp, schema)

    # --- streaming (NDJSON; o último chunk traz done=True + contadores) ---
    def _stream_state(self) -> dict[str, Any]:
        state = {"usage": None, "finish_reason": None, "thinking": ""}
        self.last_stream = state
        return state

    def _absorb(self, chunk: Any, state: dict[str, Any]) -> str | None:
        msg = _g(chunk, "message")
        pensamento = _g(msg, "thinking")
        if pensamento:
            state["thinking"] += pensamento
        if _g(chunk, "done"):
            state["usage"] = self._usage(chunk)
            state["finish_reason"] = self._finish(
                _g(chunk, "done_reason"), bool(_g(msg, "tool_calls")))
        return _g(msg, "content") or None

    def stream(self, messages, **params) -> Iterator[str]:
        payload = self._kwargs(messages, params, stream=True)
        state = self._stream_state()
        it = None
        try:
            it = self._chat(self.client, payload)
            for chunk in it:
                delta = self._absorb(chunk, state)
                if delta:
                    yield delta
        except Exception as e:
            raise self._err(e) from e
        finally:
            close = getattr(it, "close", None)
            if callable(close):  # consumidor abandonou: libera a conexão HTTP
                try:
                    close()
                except Exception:  # pragma: no cover
                    pass

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        payload = self._kwargs(messages, params, stream=True)
        state = self._stream_state()
        it = None
        try:
            it = await self._chat(self.aclient, payload)
            async for chunk in it:
                delta = self._absorb(chunk, state)
                if delta:
                    yield delta
        except Exception as e:
            raise self._err(e) from e
        finally:
            close = getattr(it, "aclose", None)
            if callable(close):
                try:
                    await close()
                except Exception:  # pragma: no cover
                    pass

    # --- embeddings (/api/embed; `task` é ignorado — não há task_type) ---
    _EMBED_BATCH = 64  # a API não documenta limite; lotes menores evitam timeouts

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

    def embed(self, texts: list[str], *, task: str | None = None,
              batch_size: int | None = None, **opts) -> list[list[float]]:
        size = self._embed_size(batch_size)
        vectors: list[list[float]] = []
        tokens, responses = 0, []
        for i in range(0, len(texts), size):
            try:
                resp = self.client.embed(model=self.model, input=texts[i : i + size], **opts)
            except Exception as e:
                raise self._err(e) from e
            vectors.extend(list(v) for v in _g(resp, "embeddings") or [])
            tokens += _g(resp, "prompt_eval_count") or 0
            responses.append(resp)
        return self._embed_out(vectors, tokens, responses)

    async def aembed(self, texts: list[str], *, task: str | None = None,
                     batch_size: int | None = None, **opts) -> list[list[float]]:
        size = self._embed_size(batch_size)
        vectors: list[list[float]] = []
        tokens, responses = 0, []
        for i in range(0, len(texts), size):
            try:
                resp = await self.aclient.embed(
                    model=self.model, input=texts[i : i + size], **opts)
            except Exception as e:
                raise self._err(e) from e
            vectors.extend(list(v) for v in _g(resp, "embeddings") or [])
            tokens += _g(resp, "prompt_eval_count") or 0
            responses.append(resp)
        return self._embed_out(vectors, tokens, responses)

    # --- web search / web fetch nativos (API da Ollama Cloud; exige OLLAMA_API_KEY) ---
    def _require_key(self) -> None:
        if not self._resolve_api_key():
            raise UnsupportedError(
                "web_search/web_fetch do Ollama usam a API da Ollama Cloud e exigem "
                "OLLAMA_API_KEY (ou api_key=). Crie uma chave em https://ollama.com/settings/keys.",
                provider=self.name)

    @staticmethod
    def _search_results(resp: Any) -> list[dict[str, str]]:
        return [
            {"title": _g(r, "title") or "", "url": _g(r, "url") or "",
             "content": _g(r, "content") or ""}
            for r in _g(resp, "results") or []
        ]

    @staticmethod
    def _fetch_result(resp: Any, url: str) -> dict[str, Any]:
        return {"title": _g(resp, "title") or "", "url": url,
                "content": _g(resp, "content") or "",
                "links": list(_g(resp, "links") or [])}

    def web_search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        """Busca na web pela API da Ollama (1..10 resultados). Devolve
        ``[{"title", "url", "content"}, ...]``."""
        self._require_key()
        try:
            resp = self.client.web_search(query, max_results=max(1, min(int(max_results), 10)))
        except Exception as e:
            raise self._err(e) from e
        return self._search_results(resp)

    async def aweb_search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        self._require_key()
        try:
            resp = await self.aclient.web_search(
                query, max_results=max(1, min(int(max_results), 10)))
        except Exception as e:
            raise self._err(e) from e
        return self._search_results(resp)

    def web_fetch(self, url: str) -> dict[str, Any]:
        """Baixa uma página pela API da Ollama. Devolve
        ``{"title", "url", "content", "links"}``."""
        self._require_key()
        try:
            resp = self.client.web_fetch(url)
        except Exception as e:
            raise self._err(e) from e
        return self._fetch_result(resp, url)

    async def aweb_fetch(self, url: str) -> dict[str, Any]:
        self._require_key()
        try:
            resp = await self.aclient.web_fetch(url)
        except Exception as e:
            raise self._err(e) from e
        return self._fetch_result(resp, url)
