"""Provider Gemini (google-genai): texto, vision, streaming e structured via response_schema.

Async usa ``client.aio`` (espelha todos os métodos síncronos).
"""
from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import BadRequestError, ServerError, UnsupportedError, classify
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

_log = logging.getLogger("jangada_ai")

# id sintético de function call quando a API não devolve `fc.id`: "nome#i".
_SYNTH_ID = re.compile(r"^(?P<name>.+)#\d+$")


def _system_text(m) -> str:
    """Texto de uma mensagem de system (str ou lista de parts — só o texto)."""
    if isinstance(m.content, str):
        return m.content
    return "".join(p.text for p in m.content if isinstance(p, TextPart))


class GeminiProvider(Provider):
    name = "gemini"
    env_key = "GEMINI_API_KEY"
    # tools nativas (server-side) — ver `native_tools.py`
    native_tool_kinds = frozenset({
        "web_search", "web_fetch", "code_execution", "file_search", "google_maps", "computer_use",
    })
    native_tool_passthrough = True
    native_tool_aliases = ("gemini", "vertex", "google")
    native_tools_with_parse = True  # Gemini 3: structured output + built-in tools
    # `include_server_side_tool_invocations` (misturar built-in + function
    # calling) só existe na Gemini API — o Vertex não suporta o campo.
    _supports_server_side_invocations = True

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
        # respeita um cliente async injetado (testes / cliente customizado)
        if self._aclient is not None:
            return self._aclient
        self._check_loop()
        return self.client.aio

    def _drop_loop_clients(self) -> None:
        # o async deste SDK mora no client sync: refaz os dois se fomos nós que criamos
        super()._drop_loop_clients()
        if self.__dict__.get("_client_owned"):
            self._client = None
            self.__dict__["_client_owned"] = False

    # --- tradução de mensagens (com vision e tools) ---
    def _contents(self, messages):
        from google.genai import types

        contents = []
        # function_response casa pelo NOME da função; o ToolResultPart só traz o
        # tool_call_id -> resolve o nome pelo histórico (id real `fc.id` ou o
        # sintético "nome#i"; históricos antigos usavam o próprio nome como id).
        nomes: dict[str, str] = {}
        for m in messages:
            if not isinstance(m.content, str):
                for p in m.content:
                    if isinstance(p, ToolCallPart):
                        nomes[p.id] = p.name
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
            brutas = (getattr(m, "metadata", None) or {}).get("gemini_parts")
            if m.role == "assistant" and brutas:
                # turno com tools nativas: reenvia as parts EXATAMENTE como vieram
                # (tool_call/tool_response, executable_code/code_execution_result,
                # thought_signature) — a API exige esse contexto de volta.
                contents.append(types.Content(role=role, parts=list(brutas)))
                continue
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
                        fc_kw: dict[str, Any] = {"name": p.name, "args": p.args}
                        if p.metadata.get("gemini_call_id"):
                            fc_kw["id"] = p.metadata["gemini_call_id"]
                        kw: dict[str, Any] = {"function_call": types.FunctionCall(**fc_kw)}
                        sig = p.metadata.get("gemini_thought_signature")
                        if sig is not None:
                            kw["thought_signature"] = sig
                        parts.append(types.Part(**kw))
                    elif isinstance(p, ToolResultPart):
                        nome = nomes.get(p.tool_call_id)
                        real_id = None
                        if nome is None:
                            sint = _SYNTH_ID.match(p.tool_call_id)
                            nome = sint.group("name") if sint else p.tool_call_id
                        elif not _SYNTH_ID.match(p.tool_call_id) and p.tool_call_id != nome:
                            real_id = p.tool_call_id  # id devolvido pela API
                        chave = "error" if p.is_error else "result"
                        fr_kw: dict[str, Any] = {"name": nome, "response": {chave: p.content}}
                        if real_id:
                            fr_kw["id"] = real_id
                        parts.append(types.Part(
                            function_response=types.FunctionResponse(**fr_kw)))
            contents.append(types.Content(role=role, parts=parts))
        return contents

    def _translate(self, params) -> dict[str, Any]:
        # canonical -> chaves do GenerateContentConfig
        out: dict[str, Any] = {}
        for k, v in params.items():
            # parallel_tool_calls: a API do Gemini não tem controle equivalente
            if v is None or k in ("tools", "tool_choice", "parallel_tool_calls", "mcp_servers"):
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
        gerados pelo Pydantic. Recursivo.

        Os valores de `properties`/`$defs`/`definitions` são mapas NOME→schema:
        ali as chaves são nomes escolhidos pelo usuário (um parâmetro pode se
        chamar `title`) e não podem ser filtradas — só os schemas de dentro."""
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for k, v in node.items():
                if k in ("additionalProperties", "$schema", "title"):
                    continue
                if k in ("properties", "$defs", "definitions") and isinstance(v, dict):
                    out[k] = {nome: GeminiProvider._clean_schema(sub) for nome, sub in v.items()}
                else:
                    out[k] = GeminiProvider._clean_schema(v)
            return out
        if isinstance(node, list):
            return [GeminiProvider._clean_schema(x) for x in node]
        return node

    def _tools_config(self, params) -> dict[str, Any]:
        """Monta tools + tool_config para o GenerateContentConfig.

        Function tools viram UM `types.Tool(function_declarations=...)`; cada tool
        NATIVA vira o seu próprio `types.Tool` (google_search, url_context...).
        Misturar as duas exige `include_server_side_tool_invocations=True` (Gemini
        3; só na Gemini API — no Vertex levanta `UnsupportedError`)."""
        from google.genai import types

        from ..tools import description_with_examples, split_tools

        funcs, natives = split_tools(params["tools"])
        tools: list[Any] = []
        tc_kw: dict[str, Any] = {}
        if funcs:
            decls = [
                types.FunctionDeclaration(
                    name=t.name, description=description_with_examples(t),
                    parameters_json_schema=self._clean_schema(t.parameters))
                for t in funcs
            ]
            tools.append(types.Tool(function_declarations=decls))
        for nt in natives:
            tool, extra_tc = self._native_tool(nt)
            tools.append(tool)
            tc_kw.update(extra_tc)
        cfg: dict[str, Any] = {"tools": tools}
        if funcs:
            # passamos declarações (não callables) -> execução é manual
            cfg["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        if funcs and natives:
            if not self._supports_server_side_invocations:
                raise UnsupportedError(
                    f"'{self.name}' não suporta misturar tools nativas com function "
                    "tools na mesma chamada (include_server_side_tool_invocations só "
                    "existe na Gemini API). Separe as chamadas ou use provider='gemini'.",
                    provider=self.name)
            tc_kw["include_server_side_tool_invocations"] = True
        tc = params.get("tool_choice")
        if tc is not None and funcs:
            mode = {"auto": "AUTO", "required": "ANY", "any": "ANY", "none": "NONE"}.get(tc, "ANY")
            fcc = types.FunctionCallingConfig(mode=mode)
            if tc not in ("auto", "required", "any", "none"):  # nome de função
                fcc = types.FunctionCallingConfig(mode="ANY", allowed_function_names=[tc])
            tc_kw["function_calling_config"] = fcc
        if tc_kw:
            cfg["tool_config"] = types.ToolConfig(**tc_kw)
        return cfg

    def _native_tool(self, nt: Any) -> tuple[Any, dict[str, Any]]:
        """NativeTool canônica -> (`types.Tool`, kwargs extras do `ToolConfig`).

        Opções que RESTRINGEM (ex.: `allowed_domains`) e o Gemini não tem viram
        `UnsupportedError` — ignorar em silêncio mudaria o comportamento ao trocar
        de provider. Dicas sem equivalente (`max_uses`, `user_location`) são
        ignoradas com log de debug. Extras desconhecidos vão direto ao tipo do SDK."""
        from google.genai import types

        if nt.kind == "native":
            spec = nt.spec
            return (types.Tool(**spec) if isinstance(spec, dict) else spec), {}
        o = nt.opts_for("gemini")

        def ignora(*chaves: str) -> None:
            for k in chaves:
                if o.pop(k, None) is not None:
                    _log.debug("gemini: opção '%s' de %s não existe no Gemini — ignorada", k, nt.kind)

        def recusa(*chaves: str) -> None:
            for k in chaves:
                if o.get(k) is not None:
                    raise UnsupportedError(
                        f"{nt.kind}({k}=...) não é suportado no Gemini. Remova a opção "
                        f"ou use native_tool('gemini', types.Tool(...)).", provider=self.name)

        if nt.kind == "web_search":
            recusa("allowed_domains")
            ignora("max_uses", "user_location")
            blocked = o.pop("blocked_domains", None)
            if blocked:
                o["exclude_domains"] = list(blocked)
            return types.Tool(google_search=types.GoogleSearch(**o)), {}
        if nt.kind == "web_fetch":
            recusa("allowed_domains", "blocked_domains")
            ignora("max_uses")
            return types.Tool(url_context=types.UrlContext(**o)), {}
        if nt.kind == "code_execution":
            recusa("container", "files")
            return types.Tool(code_execution=types.ToolCodeExecution(**o)), {}
        if nt.kind == "file_search":
            stores = o.pop("stores", None)
            if not stores:
                raise UnsupportedError(
                    "file_search() no Gemini exige stores=[...] (nomes de "
                    "file_search_store: 'fileSearchStores/...').", provider=self.name)
            o["file_search_store_names"] = list(stores)
            filtro = o.pop("filter", None)
            if filtro is not None:
                o["metadata_filter"] = filtro
            return types.Tool(file_search=types.FileSearch(**o)), {}
        if nt.kind == "google_maps":
            lat, lng = o.pop("lat", None), o.pop("lng", None)
            idioma = o.pop("language_code", None)
            tc: dict[str, Any] = {}
            if lat is not None and lng is not None:
                rc: dict[str, Any] = {"lat_lng": types.LatLng(latitude=lat, longitude=lng)}
                if idioma:
                    rc["language_code"] = idioma
                tc["retrieval_config"] = types.RetrievalConfig(**rc)
            return types.Tool(google_maps=types.GoogleMaps(**o)), tc
        if nt.kind == "computer_use":
            ignora("display_width", "display_height")
            env = o.pop("environment", None) or "browser"
            if isinstance(env, str) and not env.upper().startswith("ENVIRONMENT_"):
                env = f"ENVIRONMENT_{env.upper()}"
            return types.Tool(computer_use=types.ComputerUse(environment=env, **o)), {}
        raise UnsupportedError(f"tool nativa '{nt.kind}' não suportada no Gemini",
                               provider=self.name)

    def _config(self, messages, params, schema=None):
        from google.genai import types

        system = "\n\n".join(
            t for t in (_system_text(m) for m in messages if m.role == "system") if t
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
        cfg, avisos = apply_profile(self.name, self.model, cfg, profile_model=getattr(self, "profile_model", None))
        for aviso in avisos:
            _log.debug("profile: %s", aviso)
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

        def add(fc, meta: dict[str, Any]) -> None:
            # id: o `fc.id` da API quando existe; senão "nome#i", único por
            # resposta — duas chamadas paralelas à MESMA função não colidem mais.
            real = getattr(fc, "id", None)
            if isinstance(real, str) and real:
                meta["gemini_call_id"] = real
                call_id = real
            else:
                call_id = f"{fc.name}#{len(calls)}"
            calls.append(ToolCall(id=call_id, name=fc.name,
                                  args=dict(fc.args or {}), metadata=meta))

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
            add(fc, meta)
        if not calls:  # shape sem parts (ex.: fakes de teste): usa a lista pronta
            for fc in (getattr(resp, "function_calls", None) or []):
                add(fc, {})
        return calls

    def _completion(self, resp, parsed=None) -> Completion:
        usage = None
        meta = getattr(resp, "usage_metadata", None)
        if meta:
            def _n(attr: str) -> int | None:
                v = getattr(meta, attr, None)
                return v if isinstance(v, int) and not isinstance(v, bool) else None

            out_tokens = _n("candidates_token_count")
            thoughts = _n("thoughts_token_count")
            if thoughts:  # thinking é cobrado como output e NÃO entra em candidates
                out_tokens = (out_tokens or 0) + thoughts
            usage = {
                "input_tokens": getattr(meta, "prompt_token_count", None),
                "output_tokens": out_tokens if out_tokens is not None
                else getattr(meta, "candidates_token_count", None),
            }
            if thoughts:
                usage["reasoning_tokens"] = thoughts
            cached = _n("cached_content_token_count")
            if cached:
                usage["cache_read_tokens"] = cached
        tool_calls = self._tool_calls(resp)
        # resp.text levanta se a resposta só tem function_call; protege.
        try:
            texto = resp.text or ""
        except Exception:
            texto = ""
        citations, server_calls, meta_extra, n_queries = self._native_outputs(resp, texto)
        if usage is not None:
            tool_prompt = getattr(meta, "tool_use_prompt_token_count", None)
            if isinstance(tool_prompt, int) and not isinstance(tool_prompt, bool) and tool_prompt:
                # conteúdo trazido pelas tools nativas (páginas, resultados) é
                # cobrado como INPUT, mas não vem em prompt_token_count
                usage["input_tokens"] = (usage.get("input_tokens") or 0) + tool_prompt
                usage["tool_use_prompt_tokens"] = tool_prompt
            if n_queries:
                usage["server_tool_requests"] = {"web_search": n_queries}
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
            citations=citations, server_tool_calls=server_calls, metadata=meta_extra,
        )

    @staticmethod
    def _enum_name(v: Any) -> str | None:
        if v is None:
            return None
        return getattr(v, "name", None) or str(v).rsplit(".", 1)[-1]

    @staticmethod
    def _char_offset(texto: str, byte_idx: Any) -> int | None:
        """O Gemini devolve `segment.start_index/end_index` em BYTES (UTF-8);
        converte para índice de caractere no `Completion.text`."""
        if not isinstance(byte_idx, int):
            return None
        return len(texto.encode("utf-8")[:byte_idx].decode("utf-8", errors="ignore"))

    def _native_outputs(self, resp, texto: str):
        """Extrai o que as tools nativas deixaram na resposta:

        - `grounding_metadata` (busca/Maps/file search) → `Citation` (com offsets
          do trecho citado, quando há `grounding_supports`), queries da busca e o
          HTML das Search Suggestions (`metadata["search_entry_point"]` — a
          política do Google exige exibi-lo junto da resposta);
        - `url_context_metadata` → `ServerToolCall("url_context")`;
        - parts `executable_code`/`code_execution_result` e `tool_call`/
          `tool_response` → `ServerToolCall`, e TODAS as parts do turno em
          `metadata["gemini_parts"]` para voltarem intactas no histórico.

        Devolve `(citations, server_tool_calls, metadata, n_queries)`."""
        from ..message import Citation, ServerToolCall

        citations: list[Citation] = []
        calls: list[ServerToolCall] = []
        meta: dict[str, Any] = {}
        n_queries = 0
        cands = getattr(resp, "candidates", None) or []
        if not cands:
            return citations, calls, meta, n_queries
        cand = cands[0]

        gm = getattr(cand, "grounding_metadata", None)
        if gm is not None:
            chunks = list(getattr(gm, "grounding_chunks", None) or [])

            def fonte(ch):
                for attr, src in (("web", "web"), ("maps", "maps"),
                                  ("retrieved_context", "file"), ("image", "image")):
                    obj = getattr(ch, attr, None)
                    if obj is not None:
                        url = getattr(obj, "uri", None) or getattr(obj, "document_name", None)
                        return url, getattr(obj, "title", None), src
                return None, None, None

            usados: set[int] = set()
            for sup in (getattr(gm, "grounding_supports", None) or []):
                seg = getattr(sup, "segment", None)
                for idx in (getattr(sup, "grounding_chunk_indices", None) or []):
                    if not isinstance(idx, int) or idx >= len(chunks):
                        continue
                    usados.add(idx)
                    url, title, src = fonte(chunks[idx])
                    citations.append(Citation(
                        url=url, title=title,
                        cited_text=getattr(seg, "text", None) if seg else None,
                        start=self._char_offset(texto, getattr(seg, "start_index", None)) if seg else None,
                        end=self._char_offset(texto, getattr(seg, "end_index", None)) if seg else None,
                        source=src))
            for i, ch in enumerate(chunks):  # fontes sem trecho associado
                if i not in usados:
                    url, title, src = fonte(ch)
                    if url or title:
                        citations.append(Citation(url=url, title=title, source=src))
            queries = list(getattr(gm, "web_search_queries", None) or [])
            if queries:
                n_queries = len(queries)
                calls.append(ServerToolCall(type="google_search", input={"queries": queries}))
            sep = getattr(gm, "search_entry_point", None)
            html = getattr(sep, "rendered_content", None) if sep is not None else None
            if isinstance(html, str) and html:
                meta["search_entry_point"] = html

        ucm = getattr(cand, "url_context_metadata", None)
        for um in (getattr(ucm, "url_metadata", None) or []) if ucm is not None else []:
            calls.append(ServerToolCall(
                type="url_context", input=getattr(um, "retrieved_url", None),
                output=self._enum_name(getattr(um, "url_retrieval_status", None))))

        content = getattr(cand, "content", None)
        parts = list(getattr(content, "parts", None) or [])
        nativas = False
        codigo: dict[Any, Any] = {}
        for part in parts:
            ec = getattr(part, "executable_code", None)
            cr = getattr(part, "code_execution_result", None)
            tcall = getattr(part, "tool_call", None)
            tresp = getattr(part, "tool_response", None)
            if ec is not None:
                nativas = True
                stc = ServerToolCall(type="code_execution", id=getattr(ec, "id", None),
                                     input={"code": getattr(ec, "code", None),
                                            "language": self._enum_name(getattr(ec, "language", None))})
                calls.append(stc)
                codigo[getattr(ec, "id", None) or len(codigo)] = stc
            elif cr is not None:
                nativas = True
                saida = {"outcome": self._enum_name(getattr(cr, "outcome", None)),
                         "output": getattr(cr, "output", None)}
                alvo = codigo.get(getattr(cr, "id", None))
                if alvo is None:  # sem id: casa com o último código sem resultado
                    alvo = next((c for c in reversed(calls)
                                 if c.type == "code_execution" and c.output is None), None)
                if alvo is not None:
                    alvo.output = saida
                else:
                    calls.append(ServerToolCall(type="code_execution", output=saida,
                                                id=getattr(cr, "id", None)))
            elif tcall is not None:
                nativas = True
                calls.append(ServerToolCall(
                    type=(self._enum_name(getattr(tcall, "tool_type", None)) or "tool").lower(),
                    input=getattr(tcall, "args", None), id=getattr(tcall, "id", None)))
            elif tresp is not None:
                nativas = True
                rid = getattr(tresp, "id", None)
                alvo = next((c for c in calls if rid and c.id == rid), None)
                if alvo is not None:
                    alvo.output = getattr(tresp, "response", None)
                else:
                    calls.append(ServerToolCall(
                        type=(self._enum_name(getattr(tresp, "tool_type", None)) or "tool").lower(),
                        output=getattr(tresp, "response", None), id=rid))
        if nativas:
            meta["gemini_parts"] = parts
        return citations, calls, meta, n_queries

    def _guard_bloqueio(self, resp) -> None:
        """Prompt barrado por safety: `candidates=[]` + `prompt_feedback.block_reason`.
        É determinístico (repetir/trocar nada resolve no mesmo prompt) — vira
        `BadRequestError` claro, em vez de cair no guarda de resposta vazia como
        `ServerError` "transitório" (retry + fallback inúteis)."""
        if getattr(resp, "candidates", None):
            return
        fb = getattr(resp, "prompt_feedback", None)
        motivo = getattr(fb, "block_reason", None)
        if not motivo:
            return
        nome = getattr(motivo, "name", None) or str(motivo).rsplit(".", 1)[-1]
        detalhe = getattr(fb, "block_reason_message", None)
        raise BadRequestError(
            f"[{self.name}] prompt bloqueado pelo filtro de segurança do Gemini "
            f"(block_reason={nome})" + (f": {detalhe}" if isinstance(detalhe, str) and detalhe else ""),
            provider=self.name,
        )

    def _finish(self, resp, *, parsed: bool = False) -> Completion:
        """Pós-processamento comum: bloqueio por safety → completion → guardas."""
        self._guard_bloqueio(resp)
        comp = self._completion(resp)
        if parsed:
            self._check_truncation(comp, self.name)  # antes de ler resp.parsed (JSON cortado)
        self._guard_resposta_vazia(comp)
        if parsed:
            p = getattr(resp, "parsed", None)
            comp.parsed = p
        return comp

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
            raise classify(e, self.name, request=True) from e
        return self._finish(resp)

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
                raise classify(e, self.name, request=True) from e
            return self._finish(resp)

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
        return self._finish(resp, parsed=True)

    async def aparse(self, messages, schema, **params) -> Completion:
        try:
            resp = await self.aclient.models.generate_content(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params, schema=schema),
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._finish(resp, parsed=True)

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
            raise classify(e, self.name, request=True) from e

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
            raise classify(e, self.name, request=True) from e

    # --- transcrição de áudio (multimodal: áudio inline + instrução) ---
    def _audio_contents(self, audio: AudioPart, prompt: str):
        from google.genai import types

        return [
            types.Part.from_bytes(data=audio.data, mime_type=audio.mime_type),
            types.Part(text=prompt),
        ]

    @staticmethod
    def _transcribe_prompt(prompt: str | None, language: str | None) -> str:
        instrucao = prompt or "Transcreva o áudio em texto, sem comentários adicionais."
        if language:
            instrucao += f" O áudio está no idioma '{language}'; transcreva nesse idioma."
        return instrucao

    def _transcribe_config(self, opts: dict):
        """`opts` restantes (temperature, max_tokens...) viram GenerateContentConfig.
        Chaves só do dialeto OpenAI (`response_format`, `timestamp_granularities`)
        não existem aqui e são descartadas com log."""
        from google.genai import types

        params = dict(opts)
        for k in ("response_format", "timestamp_granularities", "chunking_strategy", "include"):
            if params.pop(k, None) is not None:
                _log.debug("gemini.transcribe: opção '%s' não se aplica — ignorada", k)
        cfg = self._translate(params)
        if not cfg:
            return None
        cfg, avisos = apply_profile(self.name, self.model, cfg, profile_model=getattr(self, "profile_model", None))
        for aviso in avisos:
            _log.debug("profile: %s", aviso)
        self._wrap_thinking(cfg)
        return types.GenerateContentConfig(**cfg) if cfg else None

    def transcribe(self, audio: AudioPart, *, prompt: str | None = None,
                   language: str | None = None, **opts) -> Completion:
        instrucao = self._transcribe_prompt(prompt, language)
        try:
            kw: dict[str, Any] = {"model": self.model,
                                  "contents": self._audio_contents(audio, instrucao)}
            cfg = self._transcribe_config(opts)
            if cfg is not None:
                kw["config"] = cfg
            resp = self.client.models.generate_content(**kw)
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._finish(resp)

    async def atranscribe(self, audio: AudioPart, *, prompt: str | None = None,
                          language: str | None = None, **opts) -> Completion:
        instrucao = self._transcribe_prompt(prompt, language)
        try:
            kw: dict[str, Any] = {"model": self.model,
                                  "contents": self._audio_contents(audio, instrucao)}
            cfg = self._transcribe_config(opts)
            if cfg is not None:
                kw["config"] = cfg
            resp = await self.aclient.models.generate_content(**kw)
        except Exception as e:
            raise classify(e, self.name, request=True) from e
        return self._finish(resp)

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
                raise classify(e, self.name, request=True) from e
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
                raise classify(e, self.name, request=True) from e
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
    _supports_server_side_invocations = False  # campo não existe no Vertex

    def _resolve_api_key(self) -> str | None:
        return None

    def _build_client(self) -> Any:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[gemini]"') from exc
        kwargs = dict(self.client_kwargs)
        project = kwargs.pop("project", None) or os.environ.get("GOOGLE_CLOUD_PROJECT")
        # Gemini 3.x no Vertex é servido no endpoint `global` (as regiões
        # clássicas dão 404); os demais seguem em us-central1. Só o DEFAULT muda —
        # `location=`/GOOGLE_CLOUD_LOCATION explícitos são sempre respeitados.
        location = (
            kwargs.pop("location", None)
            or os.environ.get("GOOGLE_CLOUD_LOCATION")
            or ("global" if "gemini-3" in self.model.lower() else "us-central1")
        )
        return genai.Client(vertexai=True, project=project, location=location, **kwargs)
