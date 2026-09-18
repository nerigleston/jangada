"""Tools NATIVAS (server-side): API canônica, tradução por provider, extração de
citações/execuções, preservação no histórico e erros claros. Sem rede."""
from __future__ import annotations

import pytest

from jangada_ai import (
    LLM,
    Agent,
    Citation,
    NativeTool,
    ServerToolCall,
    code_execution,
    computer_use,
    file_search,
    google_maps,
    image_generation,
    native_tool,
    url_context,
    web_fetch,
    web_search,
)
from jangada_ai.errors import UnsupportedError
from jangada_ai.message import Completion, Message
from jangada_ai.tools import Tool, normalize_tools, split_tools, to_tool


def clima(cidade: str) -> str:
    "Clima de uma cidade."
    return "sol"


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Blk(_Obj):
    """Bloco estilo pydantic (tem model_dump) — como os do SDK da Anthropic."""

    def model_dump(self, mode="json", exclude_none=True):
        def conv(v):
            if isinstance(v, _Blk):
                return v.model_dump()
            if isinstance(v, list):
                return [conv(x) for x in v]
            return v
        return {k: conv(v) for k, v in self.__dict__.items() if v is not None}


# ----------------------------- API canônica -----------------------------

def test_construtores_canonicos():
    ws = web_search(max_uses=3, allowed_domains=["gov.br"], search_context_size="high")
    assert isinstance(ws, NativeTool) and ws.kind == "web_search"
    assert ws.opts_for("openai") == {"max_uses": 3, "allowed_domains": ["gov.br"],
                                     "search_context_size": "high"}
    assert url_context().kind == "web_fetch" == web_fetch().kind
    assert file_search(["vs_1"], top_k=4).options["stores"] == ["vs_1"]
    assert google_maps(lat=1.0, lng=2.0).kind == "google_maps"
    assert computer_use().kind == "computer_use"
    assert image_generation(size="1024x1024").options["size"] == "1024x1024"
    nt = native_tool("Gemini", {"x": 1})
    assert nt.kind == "native" and nt.provider == "gemini" and nt.spec == {"x": 1}


def test_provider_overrides_mesclam_so_no_provider():
    ws = web_search(max_uses=2, provider_overrides={"anthropic": {"version": "web_search_20260318"}})
    assert ws.opts_for("anthropic")["version"] == "web_search_20260318"
    assert "version" not in ws.opts_for("openai")


def test_to_tool_e_split_tools_deixam_nativa_passar():
    ws = web_search()
    assert to_tool(ws) is ws
    norm = normalize_tools([clima, ws])
    funcs, natives = split_tools(norm)
    assert [t.name for t in funcs] == ["clima"] and isinstance(funcs[0], Tool)
    assert natives == [ws]


def test_assistant_message_carrega_metadata():
    comp = Completion(text="oi", model="m", provider="p", metadata={"k": [1]})
    msg = comp.assistant_message()
    assert msg.metadata == {"k": [1]}
    assert Message("user", "x") == Message("user", "x")  # igualdade intacta


# ----------------------------- Gemini -----------------------------

@pytest.fixture
def gtypes():
    return pytest.importorskip("google.genai").types


def _gemini(resp, model="gemini-3.8-flash", cls=None):
    from jangada_ai.providers.gemini import GeminiProvider

    prov = (cls or GeminiProvider)(model=model, api_key="k")
    calls: list = []

    class Models:
        def generate_content(self, **kw):
            calls.append(kw)
            return resp

    class AModels:
        async def generate_content(self, **kw):
            calls.append(kw)
            return resp

    prov._client = _Obj(models=Models())
    prov._aclient = _Obj(models=AModels())
    return prov, calls


def _gresp(gtypes, parts, **cand_kw):
    return gtypes.GenerateContentResponse(
        candidates=[gtypes.Candidate(content=gtypes.Content(role="model", parts=parts),
                                     finish_reason="STOP", **cand_kw)],
        usage_metadata=gtypes.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5, tool_use_prompt_token_count=7),
    )


def test_gemini_traduz_cada_nativa_num_tool_separado(gtypes):
    resp = _gresp(gtypes, [gtypes.Part(text="ok")])
    prov, calls = _gemini(resp)
    prov.complete([Message("user", "x")], tools=normalize_tools([
        web_search(blocked_domains=["x.com"]), url_context(), code_execution(),
        file_search(["fileSearchStores/abc"], top_k=3, filter='a="b"'),
        google_maps(lat=-8.05, lng=-34.9), computer_use(environment="browser"),
    ]))
    cfg = calls[-1]["config"]
    tipos = [next(k for k, v in t.model_dump(exclude_none=True).items()) for t in cfg.tools]
    assert tipos == ["google_search", "url_context", "code_execution", "file_search",
                     "google_maps", "computer_use"]
    assert cfg.tools[0].google_search.exclude_domains == ["x.com"]
    assert cfg.tools[3].file_search.file_search_store_names == ["fileSearchStores/abc"]
    assert cfg.tools[3].file_search.metadata_filter == 'a="b"'
    assert cfg.tool_config.retrieval_config.lat_lng.latitude == -8.05
    assert cfg.tools[5].computer_use.environment.name == "ENVIRONMENT_BROWSER"
    assert cfg.automatic_function_calling is None  # sem function tools


def test_gemini_mistura_com_function_liga_server_side_invocations(gtypes):
    resp = _gresp(gtypes, [gtypes.Part(text="ok")])
    prov, calls = _gemini(resp)
    prov.complete([Message("user", "x")], tools=normalize_tools([clima, web_search()]))
    cfg = calls[-1]["config"]
    assert cfg.tools[0].function_declarations[0].name == "clima"
    assert cfg.tools[1].google_search is not None
    assert cfg.tool_config.include_server_side_tool_invocations is True


def test_vertex_recusa_mistura(gtypes):
    from jangada_ai.providers.gemini import VertexProvider

    resp = _gresp(gtypes, [gtypes.Part(text="ok")])
    prov, _ = _gemini(resp, cls=VertexProvider)
    with pytest.raises(UnsupportedError, match="misturar"):
        prov.complete([Message("user", "x")], tools=normalize_tools([clima, web_search()]))


def test_gemini_opcao_restritiva_sem_equivalente_levanta(gtypes):
    prov, _ = _gemini(_gresp(gtypes, [gtypes.Part(text="ok")]))
    with pytest.raises(UnsupportedError, match="allowed_domains"):
        prov.complete([Message("user", "x")], tools=[web_search(allowed_domains=["a.com"])])


def test_gemini_extrai_citacoes_queries_e_usage(gtypes):
    texto = "Recife é quente."
    gm = gtypes.GroundingMetadata(
        web_search_queries=["clima recife"],
        grounding_chunks=[gtypes.GroundingChunk(web=gtypes.GroundingChunkWeb(uri="https://a", title="A")),
                          gtypes.GroundingChunk(web=gtypes.GroundingChunkWeb(uri="https://b", title="B"))],
        grounding_supports=[gtypes.GroundingSupport(
            segment=gtypes.Segment(start_index=0, end_index=6, text="Recife"),
            grounding_chunk_indices=[0])],
        search_entry_point=gtypes.SearchEntryPoint(rendered_content="<div>sugestões</div>"),
    )
    prov, _ = _gemini(_gresp(gtypes, [gtypes.Part(text=texto)], grounding_metadata=gm))
    comp = prov.complete([Message("user", "x")], tools=[web_search()])
    assert comp.text == texto
    assert comp.citations[0] == Citation(url="https://a", title="A", cited_text="Recife",
                                         start=0, end=6, source="web")
    assert comp.citations[1].url == "https://b" and comp.citations[1].start is None
    assert comp.server_tool_calls[0].type == "google_search"
    assert comp.server_tool_calls[0].input == {"queries": ["clima recife"]}
    assert comp.metadata["search_entry_point"] == "<div>sugestões</div>"
    assert comp.usage["input_tokens"] == 17 and comp.usage["tool_use_prompt_tokens"] == 7
    assert comp.usage["server_tool_requests"] == {"web_search": 1}


def test_gemini_offsets_em_bytes_viram_caracteres(gtypes):
    texto = "Ação ok"  # 'ç'/'ã' ocupam 2 bytes em UTF-8
    gm = gtypes.GroundingMetadata(
        grounding_chunks=[gtypes.GroundingChunk(web=gtypes.GroundingChunkWeb(uri="u"))],
        grounding_supports=[gtypes.GroundingSupport(
            segment=gtypes.Segment(start_index=7, end_index=9, text="ok"),
            grounding_chunk_indices=[0])])
    prov, _ = _gemini(_gresp(gtypes, [gtypes.Part(text=texto)], grounding_metadata=gm))
    c = prov.complete([Message("user", "x")], tools=[web_search()]).citations[0]
    assert texto[c.start:c.end] == "ok"


def test_gemini_code_execution_e_roundtrip_das_parts(gtypes):
    parts = [
        gtypes.Part(text="Vou calcular."),
        gtypes.Part(executable_code=gtypes.ExecutableCode(code="print(2+2)", language="PYTHON")),
        gtypes.Part(code_execution_result=gtypes.CodeExecutionResult(outcome="OUTCOME_OK", output="4\n")),
        gtypes.Part(text="Deu 4.", thought_signature=b"sig"),
    ]
    prov, calls = _gemini(_gresp(gtypes, parts))
    comp = prov.complete([Message("user", "2+2?")], tools=[code_execution()])
    stc = comp.server_tool_calls[0]
    assert stc.type == "code_execution" and stc.input["code"] == "print(2+2)"
    assert stc.output == {"outcome": "OUTCOME_OK", "output": "4\n"}
    assert "print" not in comp.text
    hist = [Message("user", "2+2?"), comp.assistant_message(), Message("user", "e 3+3?")]
    prov.complete(hist, tools=[code_execution()])
    enviado = calls[-1]["contents"][1]
    assert enviado.role == "model" and len(enviado.parts) == 4
    assert enviado.parts[1].executable_code.code == "print(2+2)"
    assert enviado.parts[3].thought_signature == b"sig"


def test_gemini_tool_call_server_side_e_url_context(gtypes):
    parts = [
        gtypes.Part(tool_call=gtypes.ToolCall(id="t1", tool_type="URL_CONTEXT", args={"url": "https://x"})),
        gtypes.Part(tool_response=gtypes.ToolResponse(id="t1", tool_type="URL_CONTEXT", response={"ok": True})),
        gtypes.Part(text="lido"),
    ]
    ucm = gtypes.UrlContextMetadata(url_metadata=[gtypes.UrlMetadata(
        retrieved_url="https://x", url_retrieval_status="URL_RETRIEVAL_STATUS_SUCCESS")])
    prov, _ = _gemini(_gresp(gtypes, parts, url_context_metadata=ucm))
    comp = prov.complete([Message("user", "leia https://x")], tools=[url_context()])
    tipos = {c.type for c in comp.server_tool_calls}
    assert {"url_context"} <= tipos
    tc = next(c for c in comp.server_tool_calls if c.id == "t1")
    assert tc.input == {"url": "https://x"} and tc.output == {"ok": True}
    assert "gemini_parts" in comp.metadata


def test_gemini_native_tool_passthrough(gtypes):
    prov, calls = _gemini(_gresp(gtypes, [gtypes.Part(text="ok")]))
    spec = gtypes.Tool(google_search=gtypes.GoogleSearch())
    prov.complete([Message("user", "x")], tools=[native_tool("gemini", spec)])
    assert calls[-1]["config"].tools[0] is spec


async def test_gemini_async_e_parse_com_nativa(gtypes):
    from pydantic import BaseModel

    class R(BaseModel):
        n: int

    resp = _gresp(gtypes, [gtypes.Part(text='{"n": 1}')])
    prov, calls = _gemini(resp)
    comp = await prov.acomplete([Message("user", "x")], tools=[web_search()])
    assert comp.text
    comp2 = await prov.aparse([Message("user", "x")], R, tools=[web_search()])
    assert calls[-1]["config"].response_schema is R
    assert calls[-1]["config"].tools[0].google_search is not None
    assert comp2.text


# ----------------------------- Anthropic -----------------------------

def _anthropic(responses):
    from jangada_ai.providers.anthropic import AnthropicProvider

    prov = AnthropicProvider(model="claude-sonnet-5", api_key="k")
    calls: list = []
    fila = list(responses)

    class Msgs:
        def create(self, **kw):
            calls.append(kw)
            return fila.pop(0)

    class AMsgs:
        async def create(self, **kw):
            calls.append(kw)
            return fila.pop(0)

    prov._client = _Obj(messages=Msgs())
    prov._aclient = _Obj(messages=AMsgs())
    return prov, calls


def _usage(inp=10, out=5, searches=0):
    return _Obj(input_tokens=inp, output_tokens=out, cache_creation_input_tokens=0,
                cache_read_input_tokens=0, server_tool_use=_Obj(web_search_requests=searches,
                                                                web_fetch_requests=0))


def _busca_resp(stop="end_turn"):
    return _Obj(
        content=[
            _Blk(type="server_tool_use", id="srv1", name="web_search", input={"query": "recife"}),
            _Blk(type="web_search_tool_result", tool_use_id="srv1", content=[
                _Blk(type="web_search_result", url="https://a", title="A", encrypted_content="ENC")]),
            _Blk(type="text", text="Faz sol.", citations=[
                _Blk(type="web_search_result_location", url="https://a", title="A",
                     cited_text="sol", encrypted_index="IDX")]),
        ],
        usage=_usage(searches=1), stop_reason=stop, container=None)


def test_anthropic_traduz_server_tools_e_mistura_com_function():
    prov, calls = _anthropic([_busca_resp()])
    prov.complete([Message("user", "x")], tools=normalize_tools([
        clima, web_search(max_uses=2, allowed_domains=["a.com"], user_location={"city": "Recife"}),
        web_fetch(), code_execution(),
    ]))
    tools = calls[-1]["tools"]
    assert tools[0]["name"] == "clima"
    assert tools[1] == {"type": "web_search_20250305", "name": "web_search", "max_uses": 2,
                        "allowed_domains": ["a.com"],
                        "user_location": {"type": "approximate", "city": "Recife"}}
    assert tools[2]["type"] == "web_fetch_20250910"
    assert tools[3] == {"type": "code_execution_20250825", "name": "code_execution"}


def test_anthropic_versao_customizada_e_dominios_conflitantes():
    prov, calls = _anthropic([_busca_resp()])
    prov.complete([Message("user", "x")], tools=[web_search(version="web_search_20260318")])
    assert calls[-1]["tools"][0]["type"] == "web_search_20260318"
    with pytest.raises(UnsupportedError, match="juntos"):
        prov.complete([Message("user", "x")],
                      tools=[web_search(allowed_domains=["a"], blocked_domains=["b"])])


def test_anthropic_extrai_citacoes_server_calls_usage_e_preserva_blocos():
    prov, calls = _anthropic([_busca_resp(), _busca_resp()])
    comp = prov.complete([Message("user", "clima?")], tools=[web_search()])
    assert comp.text == "Faz sol."
    assert comp.citations == [Citation(url="https://a", title="A", cited_text="sol",
                                       start=0, end=8, source="web")]
    stc = comp.server_tool_calls[0]
    assert stc.type == "web_search" and stc.input == {"query": "recife"}
    assert stc.output[0]["encrypted_content"] == "ENC"
    assert comp.usage["server_tool_requests"] == {"web_search": 1}
    hist = [Message("user", "clima?"), comp.assistant_message(), Message("user", "e amanhã?")]
    prov.complete(hist, tools=[web_search()])
    enviado = calls[-1]["messages"][1]
    assert enviado["role"] == "assistant"
    assert enviado["content"][1]["content"][0]["encrypted_content"] == "ENC"
    assert enviado["content"][2]["citations"][0]["encrypted_index"] == "IDX"


def test_anthropic_pause_turn_continua_e_soma_usage():
    pausa = _Obj(content=[_Blk(type="server_tool_use", id="s1", name="web_search", input={"query": "q"})],
                 usage=_usage(inp=10, out=2, searches=1), stop_reason="pause_turn", container=None)
    final = _busca_resp()
    prov, calls = _anthropic([pausa, final])
    comp = prov.complete([Message("user", "x")], tools=[web_search()])
    assert len(calls) == 2
    assert calls[1]["messages"][-1]["role"] == "assistant"
    assert calls[1]["messages"][-1]["content"][0]["id"] == "s1"
    assert comp.usage["input_tokens"] == 20 and comp.usage["output_tokens"] == 7
    assert comp.usage["server_tool_requests"] == {"web_search": 2}
    assert len(comp.metadata["anthropic_content"]) == 4  # blocos das duas rodadas


async def test_anthropic_async_pause_turn():
    pausa = _Obj(content=[_Blk(type="text", text="buscando")], usage=_usage(),
                 stop_reason="pause_turn", container=None)
    prov, calls = _anthropic([pausa, _busca_resp()])
    comp = await prov.acomplete([Message("user", "x")], tools=[web_search()])
    assert len(calls) == 2 and comp.text == "buscandoFaz sol."


def test_anthropic_container_reusado_do_historico():
    resp = _busca_resp()
    resp.container = _Obj(id="cont_1")
    prov, calls = _anthropic([resp, _busca_resp()])
    comp = prov.complete([Message("user", "x")], tools=[code_execution()])
    assert comp.metadata["anthropic_container"] == "cont_1"
    prov.complete([Message("user", "x"), comp.assistant_message(), Message("user", "y")],
                  tools=[code_execution()])
    assert calls[-1]["container"] == "cont_1"


def test_anthropic_native_passthrough():
    prov, calls = _anthropic([_busca_resp()])
    spec = {"type": "web_search_20260209", "name": "web_search", "allowed_callers": ["direct"]}
    prov.complete([Message("user", "x")], tools=[native_tool("anthropic", spec)])
    assert calls[-1]["tools"] == [spec]


# ----------------------------- OpenAI (Responses API) -----------------------------

def _openai(resp, cls_name="OpenAIProvider"):
    from jangada_ai.providers import openai_compat

    prov = getattr(openai_compat, cls_name)(model="gpt-5", api_key="k")
    calls: list = []

    class Resp:
        def create(self, **kw):
            calls.append(kw)
            return resp

    class AResp:
        async def create(self, **kw):
            calls.append(kw)
            return resp

    class Chat:
        def create(self, **kw):  # não deve ser usado com tools nativas
            raise AssertionError("chat.completions chamado com tools nativas")

    prov._client = _Obj(responses=Resp(), chat=_Obj(completions=Chat()))
    prov._aclient = _Obj(responses=AResp())
    # Azure: a Responses API vai por um client v1 próprio (_resp_client/_aresp_client)
    prov._resp_client = prov._client
    prov._aresp_client = prov._aclient
    return prov, calls


def _oresp():
    texto = "Faz sol em Recife."
    return _Obj(
        output=[
            {"type": "web_search_call", "id": "ws1", "status": "completed",
             "action": {"type": "search", "query": "clima recife",
                        "sources": [{"type": "url", "url": "https://a"}]}},
            {"type": "code_interpreter_call", "id": "ci1", "code": "print(1)",
             "container_id": "cntr_9", "outputs": [{"type": "logs", "logs": "1"}]},
            {"type": "message", "id": "m1", "role": "assistant", "content": [
                {"type": "output_text", "text": texto, "annotations": [
                    {"type": "url_citation", "url": "https://a", "title": "A",
                     "start_index": 11, "end_index": 17}]}]},
        ],
        output_text=texto, status="completed",
        usage={"input_tokens": 10, "output_tokens": 4})


def test_openai_nativas_vao_pela_responses_api():
    prov, calls = _openai(_oresp())
    prov.complete([Message("user", "x")], tools=normalize_tools([
        clima, web_search(allowed_domains=["gov.br"], user_location={"country": "BR"}),
        file_search(["vs_1"], top_k=5), code_execution(files=["f1"]), image_generation(size="1024x1024"),
        computer_use(),
    ]))
    kw = calls[-1]
    tools = kw["tools"]
    assert tools[0] == {"type": "function", "name": "clima", "description": "Clima de uma cidade.",
                        "parameters": tools[0]["parameters"]}
    assert tools[1] == {"type": "web_search", "filters": {"allowed_domains": ["gov.br"]},
                        "user_location": {"type": "approximate", "country": "BR"}}
    assert tools[2] == {"type": "file_search", "vector_store_ids": ["vs_1"], "max_num_results": 5}
    assert tools[3] == {"type": "code_interpreter", "container": {"type": "auto", "file_ids": ["f1"]}}
    assert tools[4] == {"type": "image_generation", "size": "1024x1024"}
    assert tools[5] == {"type": "computer"}
    assert "web_search_call.action.sources" in kw["include"]
    assert "code_interpreter_call.outputs" in kw["include"]


def test_openai_blocked_domains_levanta():
    prov, _ = _openai(_oresp())
    with pytest.raises(UnsupportedError, match="blocked_domains"):
        prov.complete([Message("user", "x")], tools=[web_search(blocked_domains=["a"])])


def test_openai_extrai_citacoes_server_calls_e_preserva_output():
    prov, calls = _openai(_oresp())
    comp = prov.complete([Message("user", "x")], tools=[web_search(), code_execution()])
    assert comp.citations == [Citation(url="https://a", title="A", cited_text="Recife",
                                       start=11, end=17, source="web")]
    tipos = [c.type for c in comp.server_tool_calls]
    assert tipos == ["web_search", "code_execution"]
    assert comp.server_tool_calls[0].output == [{"type": "url", "url": "https://a"}]
    assert comp.usage["server_tool_requests"] == {"web_search": 1, "code_execution": 1}
    assert comp.metadata["openai_container"] == "cntr_9"
    hist = [Message("user", "x"), comp.assistant_message(), Message("user", "e aí?")]
    prov.complete(hist, tools=[code_execution()])
    kw = calls[-1]
    assert kw["input"][1]["type"] == "web_search_call"
    assert kw["tools"][0]["container"] == "cntr_9"  # container reusado


async def test_openai_async_e_azure():
    prov, calls = _openai(_oresp(), "AzureOpenAIProvider")
    comp = await prov.acomplete([Message("user", "x")], tools=[web_search()])
    assert calls[-1]["tools"][0]["type"] == "web_search"
    assert comp.citations


def test_openai_native_passthrough_vai_cru():
    prov, calls = _openai(_oresp())
    spec = {"type": "web_search_preview", "search_context_size": "low"}
    prov.complete([Message("user", "x")], tools=[native_tool("openai", spec)])
    assert calls[-1]["tools"] == [spec]


def test_groq_passthrough_no_chat_completions():
    from jangada_ai.providers.openai_compat import GroqProvider

    prov = GroqProvider(model="openai/gpt-oss-120b", api_key="k")
    capt: list = []

    class Chat:
        def create(self, **kw):
            capt.append(kw)
            return _Obj(choices=[_Obj(message=_Obj(content="ok", tool_calls=None),
                                      finish_reason="stop")], usage=None)

    prov._client = _Obj(chat=_Obj(completions=Chat()))
    prov.complete([Message("user", "x")], tools=[native_tool("groq", {"type": "browser_search"})])
    assert capt[-1]["tools"] == [{"type": "browser_search"}]


# ----------------------------- validação central (LLM) -----------------------------

# (mistral/bedrock-nova-2/groq-oss/openrouter ganharam suporte no N2 — ver
# test_native_tools_n2.py; aqui ficam combinações que continuam sem suporte)
@pytest.mark.parametrize("prov,model", [("groq", "llama-3.3-70b-versatile"),
                                        ("bedrock", "amazon.nova-pro-v1:0"),
                                        ("deepseek", "deepseek-chat")])
def test_provider_sem_suporte_levanta_unsupported_antes_do_sdk(prov, model):
    llm = LLM(prov, model, api_key="k", max_retries=0)
    with pytest.raises(UnsupportedError, match="web_search"):
        llm.complete("x", tools=[web_search()])


def test_native_tool_de_outro_provider_levanta():
    llm = LLM("anthropic", "claude-sonnet-5", api_key="k", max_retries=0)
    with pytest.raises(UnsupportedError, match="native_tool"):
        llm.complete("x", tools=[native_tool("gemini", {"google_search": {}})])


def test_parse_com_nativa_onde_nao_da_levanta():
    from pydantic import BaseModel

    class R(BaseModel):
        n: int

    llm = LLM("anthropic", "claude-sonnet-5", api_key="k", max_retries=0)
    with pytest.raises(UnsupportedError, match="structured output"):
        llm.parse("x", R, tools=[web_search()])
    with pytest.raises(TypeError, match="só tools nativas"):
        llm.parse("x", R, tools=[clima])


async def test_parse_async_com_nativa_onde_nao_da_levanta():
    from pydantic import BaseModel

    class R(BaseModel):
        n: int

    llm = LLM("openai", "gpt-5", api_key="k", max_retries=0)
    with pytest.raises(UnsupportedError):
        await llm.aparse("x", R, tools=[web_search()])


def test_llm_complete_com_gemini_e_nativa(gtypes):
    llm = LLM("gemini", "gemini-3.8-flash", api_key="k", max_retries=0)
    resp = _gresp(gtypes, [gtypes.Part(text="ok")])
    calls: list = []

    class Models:
        def generate_content(self, **kw):
            calls.append(kw)
            return resp

    llm.provider._client = _Obj(models=Models())
    comp = llm.complete("x", tools=[web_search(), clima])
    assert comp.text == "ok" and calls[-1]["config"].tool_config.include_server_side_tool_invocations


# ----------------------------- Agent -----------------------------

class _NativeLLM:
    """Devolve uma execução server-side e a resposta final numa só chamada."""

    def __init__(self):
        self.seen = None

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.seen = tools
        return Completion(text="feito", model="m", provider="fake",
                          server_tool_calls=[ServerToolCall(type="web_search", input={"q": "x"},
                                                            output=["r"])],
                          usage={"input_tokens": 1, "server_tool_requests": {"web_search": 1}})

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)


def test_agent_aceita_nativa_e_registra_no_trace():
    llm = _NativeLLM()
    ag = Agent(llm, role="X", tools=[clima, web_search()])
    res = ag.run("t")
    assert any(isinstance(t, NativeTool) for t in llm.seen)
    assert res.tool_trace[0]["server"] is True and res.tool_trace[0]["call"].name == "web_search"
    assert res.usage["server_tool_requests"] == {"web_search": 1}
    assert [s["id"] for s in ag.card()["skills"]] == ["clima"]  # nativa não vira skill


async def test_agent_arun_aceita_nativa():
    llm = _NativeLLM()
    res = await Agent(llm, role="X", tools=[web_search()]).arun("t")
    assert res.text == "feito" and res.tool_trace[0]["server"] is True


# ----------------------------- MCP no Agent (allowed_tools na execução) -----------------------------

class _McpClient:
    def __init__(self, is_error_attr="isError"):
        self.executadas: list = []
        self.attr = is_error_attr

    async def list_tools(self):
        return [_Obj(name="consultar", description="", inputSchema={"type": "object"}),
                _Obj(name="deletar", description="", inputSchema={"type": "object"})]

    async def call_tool(self, name, args):
        self.executadas.append(name)
        return _Obj(content=[_Obj(text="falhou")], **{self.attr: True})


class _ToolLLM:
    def __init__(self, nome):
        self.nome, self.calls = nome, 0

    async def acomplete(self, prompt, *, system=None, history=None, tools=None, **kw):
        from jangada_ai.message import ToolCall

        self.calls += 1
        if self.calls == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="c1", name=self.nome, args={})])
        return Completion(text="fim", model="m", provider="fake")


async def test_agent_nao_executa_tool_mcp_fora_do_allowed():
    mcp = _McpClient()
    res = await Agent(_ToolLLM("deletar"), role="X", mcp_client=mcp,
                      mcp_allowed_tools=["consultar"]).arun("t")
    assert mcp.executadas == []  # NÃO executou
    r = res.messages[-1].content[0]
    assert r.is_error and "não permitida" in r.content


async def test_agent_mcp_is_error_snake_case_do_mcp2():
    mcp = _McpClient(is_error_attr="is_error")
    res = await Agent(_ToolLLM("consultar"), role="X", mcp_client=mcp).arun("t")
    assert mcp.executadas == ["consultar"]
    assert res.messages[-1].content[0].is_error is True


async def test_agent_astream_nao_executa_tool_mcp_fora_do_allowed():
    mcp = _McpClient()
    ag = Agent(_ToolLLM("deletar"), role="X", mcp_client=mcp, mcp_allowed_tools=["consultar"])
    _ = [p async for p in ag.astream("t")]
    assert mcp.executadas == []
