"""Tools NATIVAS nos demais providers (Groq, OpenRouter, DeepSeek, Mistral,
Bedrock, Ollama) + taxa por chamada de server tools no custo. Sem rede: clientes
nativos falsos injetados em `_client`/`_aclient`."""
from __future__ import annotations

import pytest

from jangada_ai import (
    LLM,
    code_execution,
    file_search,
    image_generation,
    native_tool,
    web_fetch,
    web_search,
)
from jangada_ai import pricing
from jangada_ai.errors import UnsupportedError
from jangada_ai.message import Message


def clima(cidade: str) -> str:
    "Clima de uma cidade."
    return "sol"


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def model_dump(self, mode="json", exclude_none=True):
        return {k: v for k, v in self.__dict__.items() if v is not None}


def _chat_resp(content="ok", *, msg_extra=None, usage=None):
    msg = _Obj(content=content, tool_calls=None, **(msg_extra or {}))
    return _Obj(choices=[_Obj(message=msg, finish_reason="stop")],
                usage=usage or _Obj(prompt_tokens=10, completion_tokens=5))


class _ChatSync:
    def __init__(self, resp):
        self.resp, self.capt = resp, []

    def create(self, **kw):
        self.capt.append(kw)
        return self.resp


class _ChatAsync(_ChatSync):
    async def create(self, **kw):  # type: ignore[override]
        self.capt.append(kw)
        return self.resp


def _llm_oai(prov, model, resp, *, async_=False):
    llm = LLM(prov, model, api_key="k", max_retries=0)
    chat = (_ChatAsync if async_ else _ChatSync)(resp)
    fake = _Obj(chat=_Obj(completions=chat))
    if async_:
        llm.provider._aclient = fake
    else:
        llm.provider._client = fake
    return llm, chat


# ================================ GROQ ================================

def test_groq_compound_liga_tools_embutidas_e_search_settings():
    llm, chat = _llm_oai("groq", "groq/compound", _chat_resp())
    llm.complete("x", tools=[web_search(allowed_domains=["gov.br"], blocked_domains=["x.com"],
                                        user_location={"country": "brazil"}),
                             web_fetch(), code_execution()])
    kw = chat.capt[-1]
    assert "tools" not in kw  # compound: tools embutidas, não vão no array
    assert kw["compound_custom"] == {
        "tools": {"enabled_tools": ["web_search", "visit_website", "code_interpreter"]}}
    assert kw["search_settings"] == {"include_domains": ["gov.br"],
                                     "exclude_domains": ["x.com"], "country": "brazil"}


def test_groq_compound_recusa_function_tools_do_usuario():
    llm, _ = _llm_oai("groq", "groq/compound-mini", _chat_resp())
    with pytest.raises(UnsupportedError, match="compound"):
        llm.complete("x", tools=[web_search(), clima])


def test_groq_compound_respeita_compound_custom_do_usuario():
    llm, chat = _llm_oai("groq", "groq/compound", _chat_resp())
    llm.complete("x", tools=[web_search()],
                 params={"compound_custom": {"tools": {"enabled_tools": ["wolfram_alpha"]}}})
    assert chat.capt[-1]["compound_custom"]["tools"]["enabled_tools"] == ["wolfram_alpha"]


def test_groq_gpt_oss_browser_search_e_code_interpreter_com_function_tool():
    llm, chat = _llm_oai("groq", "openai/gpt-oss-120b", _chat_resp())
    llm.complete("x", tools=[web_search(max_uses=2), code_execution(), clima])
    tipos = [t["type"] for t in chat.capt[-1]["tools"]]
    assert tipos == ["function", "browser_search", "code_interpreter"]


def test_groq_gpt_oss_recusa_dominio_e_web_fetch():
    llm, _ = _llm_oai("groq", "openai/gpt-oss-20b", _chat_resp())
    with pytest.raises(UnsupportedError, match="allowed_domains"):
        llm.complete("x", tools=[web_search(allowed_domains=["a.com"])])
    with pytest.raises(UnsupportedError, match="compound"):
        llm.complete("x", tools=[web_fetch()])


def test_groq_modelo_sem_tool_nativa():
    llm, _ = _llm_oai("groq", "llama-3.3-70b-versatile", _chat_resp())
    with pytest.raises(UnsupportedError, match="browser_search"):
        llm.complete("x", tools=[web_search()])


def _groq_resp_executed():
    et_busca = _Obj(type="search", index=0, arguments='{"query": "jangada"}', output=None,
                    search_results=_Obj(results=[
                        _Obj(title="Jangada", url="https://jangada.dev.br", content="lib", score=0.9),
                        _Obj(title="Docs", url="https://docs.jangada.dev.br", content="docs", score=0.8)]),
                    code_results=None, browser_results=None)
    et_code = _Obj(type="python", index=1, arguments='{"code": "1+1"}', output="2",
                   search_results=None, code_results=[_Obj(text="2")], browser_results=None)
    return _chat_resp("resposta", msg_extra={"executed_tools": [et_busca, et_code],
                                             "reasoning": "pensei", "annotations": None})


def test_groq_executed_tools_viram_server_calls_citations_e_usage():
    llm, _ = _llm_oai("groq", "groq/compound", _groq_resp_executed())
    comp = llm.complete("x", tools=[web_search(), code_execution()])
    assert [c.type for c in comp.server_tool_calls] == ["web_search", "code_execution"]
    assert [c.url for c in comp.citations] == ["https://jangada.dev.br", "https://docs.jangada.dev.br"]
    assert comp.usage["server_tool_requests"] == {"web_search": 1, "code_execution": 1}
    assert comp.metadata["groq_reasoning"] == "pensei"
    assert comp.server_tool_calls[1].output == "2"


async def test_groq_async_compound():
    llm, chat = _llm_oai("groq", "groq/compound", _groq_resp_executed(), async_=True)
    comp = await llm.acomplete("x", tools=[web_search()])
    assert chat.capt[-1]["compound_custom"]["tools"]["enabled_tools"] == ["web_search"]
    assert comp.citations and comp.server_tool_calls


# ============================== OPENROUTER ==============================

def _or_resp():
    ann = _Obj(type="url_citation", url_citation=_Obj(
        url="https://a.com", title="A", content="trecho", start_index=0, end_index=4))
    return _chat_resp("abcd efg", msg_extra={"annotations": [ann]})


def test_openrouter_web_search_vira_plugin_web_no_extra_body():
    llm, chat = _llm_oai("openrouter", "openai/gpt-5.2", _or_resp())
    comp = llm.complete("x", tools=[web_search(max_results=3, engine="exa",
                                               allowed_domains=["a.com"]), clima])
    kw = chat.capt[-1]
    assert kw["extra_body"]["plugins"] == [{"id": "web", "max_results": 3, "engine": "exa",
                                            "include_domains": ["a.com"]}]
    assert [t["type"] for t in kw["tools"]] == ["function"]
    assert comp.citations[0].url == "https://a.com"
    assert comp.citations[0].cited_text == "trecho"
    assert (comp.citations[0].start, comp.citations[0].end) == (0, 4)


def test_openrouter_plugins_do_extra_vao_para_extra_body():
    llm, chat = _llm_oai("openrouter", "anthropic/claude-sonnet-5", _chat_resp())
    llm.complete("x", params={"plugins": [{"id": "file-parser"}]})
    kw = chat.capt[-1]
    assert "plugins" not in kw and kw["extra_body"]["plugins"] == [{"id": "file-parser"}]


async def test_openrouter_async_plugin():
    llm, chat = _llm_oai("openrouter", "openai/gpt-5.2", _or_resp(), async_=True)
    comp = await llm.acomplete("x", tools=[web_search()])
    assert chat.capt[-1]["extra_body"]["plugins"] == [{"id": "web"}]
    assert comp.citations


def test_openrouter_code_execution_nao_suportado():
    llm, _ = _llm_oai("openrouter", "openai/gpt-5.2", _chat_resp())
    with pytest.raises(UnsupportedError, match="code_execution"):
        llm.complete("x", tools=[code_execution()])


# ================================ DEEPSEEK ================================

def test_deepseek_sem_tools_nativas_nem_passthrough():
    llm, _ = _llm_oai("deepseek", "deepseek-v4-flash", _chat_resp())
    with pytest.raises(UnsupportedError, match="web_search"):
        llm.complete("x", tools=[web_search()])
    with pytest.raises(UnsupportedError, match="payload nativo"):
        llm.complete("x", tools=[native_tool("deepseek", {"type": "web_search"})])


# ================================ BEDROCK ================================

class _Converse:
    def __init__(self, resp):
        self.resp, self.capt = resp, []

    def converse(self, **kw):
        self.capt.append(kw)
        return self.resp


def _br_resp(content):
    return {"output": {"message": {"role": "assistant", "content": content}},
            "usage": {"inputTokens": 10, "outputTokens": 5}, "stopReason": "end_turn"}


def _llm_br(model, resp):
    llm = LLM("bedrock", model, max_retries=0)
    fake = _Converse(resp)
    llm.provider._client = fake
    return llm, fake


def test_bedrock_nova_grounding_e_citacoes_nos_dois_shapes():
    resp = _br_resp([
        {"text": "Solar cresceu. "},
        {"citationsContent": {"citations": [{"location": {"web": {"url": "https://rfi.fr/x",
                                                                  "domain": "rfi.fr"}}}]}},
        {"text": "Eólica também.",
         "citationsContent": [{"location": {"web": {"url": "https://ex.com/y"}}}]},
    ])
    llm, fake = _llm_br("us.amazon.nova-2-lite-v1:0", resp)
    comp = llm.complete("x", tools=[web_search(), clima])
    tools = fake.capt[-1]["toolConfig"]["tools"]
    assert tools[0]["toolSpec"]["name"] == "clima"
    assert tools[1] == {"systemTool": {"name": "nova_grounding"}}
    assert comp.text == "Solar cresceu. Eólica também."
    assert [c.url for c in comp.citations] == ["https://rfi.fr/x", "https://ex.com/y"]


def test_bedrock_citations_content_com_texto_interno():
    resp = _br_resp([{"citationsContent": {
        "content": [{"text": "texto citado"}],
        "citations": [{"title": "Fonte", "location": {"web": {"url": "https://f.com"}}}]}}])
    llm, _ = _llm_br("us.amazon.nova-premier-v1:0", resp)
    comp = llm.complete("x", tools=[web_search()])
    assert comp.text == "texto citado"
    assert comp.citations[0].title == "Fonte"


def test_bedrock_code_interpreter_vira_server_call_e_nao_tool_call():
    resp = _br_resp([
        {"toolUse": {"toolUseId": "t1", "name": "nova_code_interpreter",
                     "input": {"snippet": "print(1+1)"}}},
        {"text": "A média é 2."},
    ])
    llm, fake = _llm_br("us.amazon.nova-2-lite-v1:0", resp)
    comp = llm.complete("x", tools=[code_execution()])
    assert fake.capt[-1]["toolConfig"]["tools"] == [{"systemTool": {"name": "nova_code_interpreter"}}]
    assert comp.tool_calls == []
    assert comp.server_tool_calls[0].type == "code_execution"
    assert comp.server_tool_calls[0].input == {"snippet": "print(1+1)"}
    assert comp.usage["server_tool_requests"] == {"code_execution": 1}


def test_bedrock_modelo_sem_suporte_e_opcoes_restritivas():
    llm, _ = _llm_br("anthropic.claude-sonnet-5", _br_resp([{"text": "x"}]))
    with pytest.raises(UnsupportedError, match="nova_grounding"):
        llm.complete("x", tools=[web_search()])
    llm2, _ = _llm_br("us.amazon.nova-premier-v1:0", _br_resp([{"text": "x"}]))
    with pytest.raises(UnsupportedError, match="nova_code_interpreter"):
        llm2.complete("x", tools=[code_execution()])  # code interpreter: só Nova 2
    llm3, _ = _llm_br("us.amazon.nova-2-lite-v1:0", _br_resp([{"text": "x"}]))
    with pytest.raises(UnsupportedError, match="allowed_domains"):
        llm3.complete("x", tools=[web_search(allowed_domains=["a.com"])])


def test_bedrock_native_tool_passthrough():
    llm, fake = _llm_br("us.amazon.nova-2-lite-v1:0", _br_resp([{"text": "x"}]))
    llm.complete("x", tools=[native_tool("bedrock", {"systemTool": {"name": "outra"}})])
    assert fake.capt[-1]["toolConfig"]["tools"] == [{"systemTool": {"name": "outra"}}]


async def test_bedrock_async_grounding():
    llm, fake = _llm_br("us.amazon.nova-2-lite-v1:0", _br_resp([
        {"text": "ok", "citationsContent": [{"location": {"web": {"url": "https://a"}}}]}]))
    comp = await llm.acomplete("x", tools=[web_search()])
    assert comp.citations[0].url == "https://a"


# ================================ MISTRAL ================================

class _Conv:
    def __init__(self, resp):
        self.resp, self.starts, self.appends = resp, [], []

    def start(self, **kw):
        self.starts.append(kw)
        return self.resp

    def append(self, **kw):
        self.appends.append(kw)
        return self.resp

    async def start_async(self, **kw):
        return self.start(**kw)

    async def append_async(self, **kw):
        return self.append(**kw)


def _mis_resp(*, conv_id="conv_1", connectors=None):
    outputs = [
        _Obj(type="tool.execution", name="web_search", arguments='{"query": "copa"}',
             info={"n": 3}, id="te1"),
        _Obj(type="message.output", content=[
            _Obj(type="text", text="A Espanha venceu."),
            _Obj(type="tool_reference", tool="web_search", title="UEFA", url="https://uefa.com",
                 description="final", favicon=None),
            _Obj(type="tool_reference", tool="web_search", title="UEFA", url="https://uefa.com",
                 description="dup", favicon=None),
        ]),
    ]
    usage = _Obj(prompt_tokens=100, completion_tokens=20, total_tokens=120,
                 connector_tokens=50, connectors=connectors)
    return _Obj(conversation_id=conv_id, outputs=outputs, usage=usage)


def _llm_mis(resp, *, async_=False):
    llm = LLM("mistral", "mistral-medium-latest", api_key="k", max_retries=0)
    conv = _Conv(resp)
    fake = _Obj(beta=_Obj(conversations=conv), chat=_Obj(stream=lambda **kw: iter(())))
    if async_:
        llm.provider._aclient = fake
    else:
        llm.provider._client = fake
    return llm, conv


def test_mistral_conectores_vao_pela_conversations_api():
    llm, conv = _llm_mis(_mis_resp())
    comp = llm.complete("Quem ganhou?", system="Seja breve.",
                        tools=[web_search(premium=True), code_execution(), image_generation(),
                               file_search(["lib_1"]), clima],
                        params={"temperature": 0.2, "max_tokens": 50, "seed": 7})
    kw = conv.starts[-1]
    assert kw["model"] == "mistral-medium-latest"
    assert kw["instructions"] == "Seja breve."
    assert kw["store"] is False
    assert kw["inputs"] == [{"type": "message.input", "role": "user", "content": "Quem ganhou?"}]
    tipos = [t["type"] for t in kw["tools"]]
    assert tipos == ["function", "web_search_premium", "code_interpreter", "image_generation",
                     "document_library"]
    assert kw["tools"][-1]["library_ids"] == ["lib_1"]
    assert kw["completion_args"] == {"temperature": 0.2, "max_tokens": 50, "random_seed": 7}
    assert comp.text == "A Espanha venceu."
    assert [c.url for c in comp.citations] == ["https://uefa.com"]  # dedup
    assert comp.server_tool_calls[0].type == "web_search"
    assert comp.server_tool_calls[0].input == {"query": "copa"}
    assert comp.usage["server_tool_requests"] == {"web_search": 1}
    assert comp.usage["connector_tokens"] == 50
    assert "mistral_conversation_id" not in comp.metadata  # store=False


def test_mistral_usage_connectors_prevalece_na_contagem():
    llm, _ = _llm_mis(_mis_resp(connectors={"web_search": 2, "code_interpreter": 1}))
    comp = llm.complete("x", tools=[web_search()])
    assert comp.usage["server_tool_requests"] == {"web_search": 2, "code_execution": 1}


def test_mistral_function_call_e_historico_com_tool_result():
    resp = _Obj(conversation_id="c", usage=None, outputs=[
        _Obj(type="function.call", tool_call_id="call_1", name="clima",
             arguments='{"cidade": "Recife"}')])
    llm, conv = _llm_mis(resp)
    comp = llm.complete("clima?", tools=[web_search(), clima])
    assert comp.finish_reason == "tool_calls"
    assert comp.tool_calls[0].args == {"cidade": "Recife"}
    hist = [Message("user", "clima?"), comp.assistant_message(),
            Message.tool_results(comp.tool_calls[0].result("sol"))]
    llm.complete(None, history=hist, tools=[web_search(), clima])
    entries = conv.starts[-1]["inputs"]
    assert [e["type"] for e in entries] == ["message.input", "function.call", "function.result"]
    assert entries[1]["arguments"] == '{"cidade": "Recife"}'
    assert entries[2] == {"type": "function.result", "tool_call_id": "call_1", "result": "sol"}


def test_mistral_store_true_usa_append_no_turno_seguinte():
    llm, conv = _llm_mis(_mis_resp(conv_id="conv_9"))
    comp = llm.complete("oi", tools=[web_search()], params={"store": True})
    assert comp.metadata["mistral_conversation_id"] == "conv_9"
    hist = [Message("user", "oi"), comp.assistant_message(), Message("user", "e depois?")]
    llm.complete(None, history=hist, tools=[web_search()], params={"store": True})
    kw = conv.appends[-1]
    assert kw["conversation_id"] == "conv_9"
    assert kw["inputs"] == [{"type": "message.input", "role": "user", "content": "e depois?"}]
    assert "tools" not in kw and "model" not in kw


def test_mistral_file_search_sem_stores_e_stream_com_nativa():
    llm, _ = _llm_mis(_mis_resp())
    with pytest.raises(UnsupportedError, match="library_id"):
        llm.complete("x", tools=[file_search()])
    with pytest.raises(UnsupportedError, match="Conversations"):
        list(llm.provider.stream([Message("user", "x")], tools=[web_search()]))


async def test_mistral_async_conversations():
    llm, conv = _llm_mis(_mis_resp(), async_=True)
    comp = await llm.acomplete("x", tools=[web_search()])
    assert conv.starts and comp.text == "A Espanha venceu."


# ================================ OLLAMA ================================

ollama = pytest.importorskip("ollama")


def _o_resp(content="", tool_calls=None, prompt=7, out=3):
    msg = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {"model": "llama3.2", "message": msg, "done": True, "done_reason": "stop",
            "prompt_eval_count": prompt, "eval_count": out}


class _OFake:
    def __init__(self, respostas):
        self.respostas = list(respostas)
        self.chamadas: list[dict] = []
        self.buscas: list[tuple] = []

    def _request(self, cls, method, path, *, json=None, stream=False):
        self.chamadas.append(json)
        return self.respostas.pop(0)

    def web_search(self, query, max_results=5):
        self.buscas.append(("search", query, max_results))
        return {"results": [{"title": "Sport", "url": "https://sport.com.br",
                             "content": "venceu " * 10}]}

    def web_fetch(self, url):
        self.buscas.append(("fetch", url))
        return {"title": "Pág", "content": "x" * 20000, "links": []}


class _OFakeAsync(_OFake):
    async def _request(self, cls, method, path, *, json=None, stream=False):  # type: ignore[override]
        return _OFake._request(self, cls, method, path, json=json, stream=stream)

    async def web_search(self, query, max_results=5):  # type: ignore[override]
        return _OFake.web_search(self, query, max_results)

    async def web_fetch(self, url):  # type: ignore[override]
        return _OFake.web_fetch(self, url)


def _llm_o(fake, *, async_=False):
    llm = LLM("ollama", "llama3.2", api_key="k", max_retries=0)
    if async_:
        llm.provider._aclient = fake
    else:
        llm.provider._client = fake
    return llm


def _busca_e_resposta():
    return [
        _o_resp(tool_calls=[{"function": {"name": "web_search",
                                          "arguments": {"query": "jogo do sport", "max_results": 3}}}]),
        _o_resp(tool_calls=[{"function": {"name": "web_fetch",
                                          "arguments": {"url": "https://sport.com.br"}}}]),
        _o_resp("O Sport venceu.", prompt=20, out=6),
    ]


def test_ollama_web_search_client_side_loop():
    fake = _OFake(_busca_e_resposta())
    comp = _llm_o(fake).complete("quem ganhou?", tools=[web_search(), web_fetch()])
    assert comp.text == "O Sport venceu."
    assert comp.tool_calls == []
    assert fake.buscas == [("search", "jogo do sport", 3), ("fetch", "https://sport.com.br")]
    # o modelo viu as tools de busca como function tools
    nomes = [t["function"]["name"] for t in fake.chamadas[0]["tools"]]
    assert nomes == ["web_search", "web_fetch"]
    # 2ª chamada já leva o resultado da busca (role tool + tool_name)
    tool_msg = fake.chamadas[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_name"] == "web_search"
    assert "https://sport.com.br" in tool_msg["content"]
    # conteúdo da página truncado no padrão (8000)
    assert len(fake.chamadas[2]["messages"][-1]["content"]) < 8200
    assert [c.type for c in comp.server_tool_calls] == ["web_search", "web_fetch"]
    assert [c.url for c in comp.citations] == ["https://sport.com.br"]
    assert comp.usage["input_tokens"] == 34 and comp.usage["output_tokens"] == 12
    assert comp.usage["server_tool_requests"] == {"web_search": 1, "web_fetch": 1}


def test_ollama_turnos_de_busca_voltam_no_historico():
    fake = _OFake(_busca_e_resposta() + [_o_resp("certo")])
    llm = _llm_o(fake)
    comp = llm.complete("quem ganhou?", tools=[web_search(), web_fetch()])
    hist = [Message("user", "quem ganhou?"), comp.assistant_message(), Message("user", "placar?")]
    llm.complete(None, history=hist)
    msgs = fake.chamadas[-1]["messages"]
    papeis = [m["role"] for m in msgs]
    assert papeis == ["user", "assistant", "tool", "assistant", "tool", "assistant", "user"]


def test_ollama_modelo_chama_tool_do_usuario_junto():
    fake = _OFake([_o_resp(tool_calls=[
        {"function": {"name": "web_search", "arguments": {"query": "q"}}},
        {"function": {"name": "clima", "arguments": {"cidade": "Recife"}}}])])
    comp = _llm_o(fake).complete("x", tools=[web_search(), clima])
    assert [c.name for c in comp.tool_calls] == ["clima"]
    assert comp.finish_reason == "tool_calls"
    assert comp.server_tool_calls[0].type == "web_search"
    assert "ollama_web_turns" in comp.metadata


def test_ollama_limite_de_rodadas_forca_resposta_sem_tools():
    loop = [_o_resp(tool_calls=[{"function": {"name": "web_search", "arguments": {"query": "q"}}}])
            for _ in range(5)]
    fake = _OFake(loop + [_o_resp("final")])
    comp = _llm_o(fake).complete("x", tools=[web_search()])
    assert comp.text == "final"
    assert "tools" not in fake.chamadas[-1]
    assert comp.usage["server_tool_requests"] == {"web_search": 5}


def test_ollama_web_sem_chave_e_colisao_de_nome(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    llm = LLM("ollama", "llama3.2", max_retries=0)
    llm.provider._client = _OFake([])
    with pytest.raises(UnsupportedError, match="OLLAMA_API_KEY"):
        llm.complete("x", tools=[web_search()])

    def web_search_fn(q: str) -> str:
        "minha"
        return q
    web_search_fn.__name__ = "web_search"
    with pytest.raises(UnsupportedError, match="reservado"):
        _llm_o(_OFake([])).complete("x", tools=[web_search(), web_search_fn])


def test_ollama_erro_da_busca_vai_para_o_modelo():
    class _Falha(_OFake):
        def web_search(self, query, max_results=5):
            raise ollama.ResponseError("limite", 429)

    fake = _Falha([_o_resp(tool_calls=[{"function": {"name": "web_search",
                                                     "arguments": {"query": "q"}}}]),
                   _o_resp("não consegui buscar")])
    comp = _llm_o(fake).complete("x", tools=[web_search()])
    assert comp.text == "não consegui buscar"
    assert fake.chamadas[1]["messages"][-1]["content"].startswith("[erro]")
    assert "server_tool_requests" not in comp.usage  # busca falhou: não conta


def test_ollama_stream_com_busca_nao_suportado():
    with pytest.raises(UnsupportedError, match="complete"):
        list(_llm_o(_OFake([])).provider.stream([Message("user", "x")], tools=[web_search()]))


async def test_ollama_async_web_loop():
    fake = _OFakeAsync(_busca_e_resposta())
    comp = await _llm_o(fake, async_=True).acomplete("x", tools=[web_search(), web_fetch()])
    assert comp.text == "O Sport venceu."
    assert [c.type for c in comp.server_tool_calls] == ["web_search", "web_fetch"]


# ============================ CUSTO (tool_fees) ============================

@pytest.fixture
def sem_refresh(monkeypatch):
    """Sem rede e com as tabelas de preço restauradas no fim (register_* é global)."""
    monkeypatch.setenv("JANGADA_NO_PRICE_REFRESH", "1")
    salvo = (pricing._PRICES, pricing._AUDIO_PRICES, pricing._TOOL_FEES)
    yield
    pricing._PRICES, pricing._AUDIO_PRICES, pricing._TOOL_FEES = salvo


BASE = {"input_tokens": 1000, "output_tokens": 1000}


def _delta(model, reqs, provider=None):
    a = pricing.compute_cost(model, BASE, provider=provider)
    b = pricing.compute_cost(model, {**BASE, "server_tool_requests": reqs}, provider=provider)
    return round(b - a, 6)


def test_taxas_confirmadas_por_provider(sem_refresh):
    assert _delta("claude-sonnet-5", {"web_search": 3}) == 0.03          # US$10/1k
    assert _delta("claude-sonnet-5", {"web_fetch": 3}) == 0.0            # sem taxa
    assert _delta("gpt-5", {"web_search": 2, "file_search": 4}) == 0.03  # 10/1k + 2,50/1k
    assert _delta("gemini-3.5-flash", {"web_search": 2}) == 0.028        # 14/1k por query
    assert _delta("gemini-2.5-flash", {"web_search": 5}) == 0.035        # 35/1k por prompt
    assert _delta("mistral-medium-3.5", {"web_search": 1, "image_generation": 2}) == 0.23
    assert _delta("gpt-5", {"desconhecida": 9}) == 0.0


def test_taxa_por_provider_restringe(sem_refresh):
    assert _delta("gemini-2.5-flash", {"web_search": 1}, provider="vertex") == 0.0
    assert _delta("gemini-2.5-flash", {"web_search": 1}, provider="gemini") == 0.035


def test_register_tool_fee_tem_prioridade_e_export_inclui(sem_refresh):
    pricing.register_tool_fee("web_search", 50, model="modelo-teste-fee")
    pricing.register_price("modelo-teste-fee", 1.0, 1.0)
    assert _delta("modelo-teste-fee", {"web_search": 2}) == 0.1
    fees = pricing.export_prices()["tool_fees"]
    assert {"tool": "web_search", "usd_per_1k": 50.0, "model": "modelo-teste-fee"} in fees
    with pytest.raises(ValueError):
        pricing.register_tool_fee("x", 1, unit="hora")


def test_catalogo_tool_fees_malformado_e_ignorado(sem_refresh):
    n = pricing.load_prices({"version": 1, "token": [], "tool_fees": [
        {"tool": "t1", "usd_per_1k": -1}, {"tool": "", "usd_per_1k": 1},
        {"tool": "t2", "usd_per_1k": 1, "unit": "hora"}, "lixo",
        {"tool": "t3", "usd_per_1k": 1000, "model": "(a+)+"}]})
    assert n == 0


def test_custo_do_completion_inclui_taxa(sem_refresh):
    llm, _ = _llm_oai("groq", "groq/compound", _groq_resp_executed())
    pricing.register_price("groq/compound", 1.0, 1.0)
    pricing.register_tool_fee("web_search", 5, model="groq/compound")
    comp = llm.complete("x", tools=[web_search()])
    assert comp.cost == pytest.approx((10 + 5) / 1_000_000 + 0.005)
