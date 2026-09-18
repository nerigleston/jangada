"""Regressões da auditoria 2026-09-17 — adapters OpenAI-compat, Gemini e Mistral.

Sem rede: clientes nativos falsos injetados em `provider._client`/`._aclient`.
"""
from __future__ import annotations

import types as _t

import pytest
from pydantic import BaseModel

from jangada_ai.errors import (
    BadRequestError,
    OutputValidationError,
    ServerError,
    TruncatedError,
    UnsupportedError,
)
from jangada_ai.message import Image, Message, TextPart, ToolCall, ToolCallPart
from jangada_ai.providers.gemini import GeminiProvider, VertexProvider
from jangada_ai.providers.mistral import MistralProvider
from jangada_ai.providers.openai_compat import (
    AzureOpenAIProvider,
    DeepSeekProvider,
    GroqProvider,
    OpenAIProvider,
)
from jangada_ai.tools import to_tool

NS = _t.SimpleNamespace


def _resp(text="ok", *, tool_calls=None, finish="stop", usage=None, parsed=None, refusal=None):
    msg = NS(content=text, tool_calls=tool_calls, parsed=parsed, refusal=refusal)
    return NS(choices=[NS(message=msg, finish_reason=finish)], usage=usage)


class _Chat:
    def __init__(self, result):
        self.result, self.calls = result, []

    def _next(self, kw):
        self.calls.append(kw)
        r = self.result.pop(0) if isinstance(self.result, list) else self.result
        if isinstance(r, Exception):
            raise r
        return r

    def create(self, **kw):
        return self._next(kw)

    parse = create


class _AChat(_Chat):
    async def create(self, **kw):  # type: ignore[override]
        return self._next(kw)

    parse = create


def _openai(result, cls=OpenAIProvider, model="gpt-x"):
    prov = cls(model=model, api_key="k")
    chat = _Chat(result)
    prov._client = NS(chat=NS(completions=chat))
    return prov, chat


# ---------------- OpenAI-compat ----------------

def test_choices_vazio_vira_server_error_normalizado():
    prov, _ = _openai(NS(choices=[], usage=None, error={"message": "upstream caiu"}))
    with pytest.raises(ServerError, match="upstream caiu"):
        prov.complete([Message("user", "oi")])


def test_choices_none_no_mistral_vira_server_error():
    prov = MistralProvider(model="mistral-small", api_key="k")
    prov._client = NS(chat=NS(complete=lambda **kw: NS(choices=None, usage=None)))
    with pytest.raises(ServerError):
        prov.complete([Message("user", "oi")])


def test_stream_pula_chunk_sem_choices_e_guarda_usage():
    chunks = [
        NS(choices=[], usage=None),  # 1º chunk do Azure (content filter)
        NS(choices=[NS(delta=NS(content="Olá"), finish_reason=None)], usage=None),
        NS(choices=[NS(delta=NS(content=None), finish_reason="stop")], usage=None),
        NS(choices=[], usage=NS(prompt_tokens=3, completion_tokens=1,
                                prompt_tokens_details=None, completion_tokens_details=None)),
    ]
    prov, chat = _openai(iter(chunks))
    assert list(prov.stream([Message("user", "oi")])) == ["Olá"]
    assert chat.calls[0]["stream_options"] == {"include_usage": True}
    assert prov.last_stream == {"usage": {"input_tokens": 3, "output_tokens": 1},
                                "finish_reason": "stop"}


def test_stream_groq_nao_pede_include_usage_e_fecha_ao_abandonar():
    class S:
        closed = False

        def __iter__(self):
            yield NS(choices=[NS(delta=NS(content="a"), finish_reason=None)], usage=None)
            yield NS(choices=[NS(delta=NS(content="b"), finish_reason=None)], usage=None)

        def close(self):
            self.closed = True

    s = S()
    prov, chat = _openai(s, cls=GroqProvider)
    gen = prov.stream([Message("user", "oi")])
    assert next(gen) == "a"
    gen.close()  # consumidor abandona
    assert s.closed
    assert "stream_options" not in chat.calls[0]


async def test_astream_pula_chunk_sem_choices():
    async def agen():
        yield NS(choices=[], usage=None)
        yield NS(choices=[NS(delta=NS(content="x"), finish_reason="stop")], usage=None)

    prov = OpenAIProvider(model="gpt-x", api_key="k")
    chat = _AChat(agen())
    prov._aclient = NS(chat=NS(completions=chat))
    assert [c async for c in prov.astream([Message("user", "oi")])] == ["x"]


def test_usage_captura_cache_e_reasoning():
    u = NS(prompt_tokens=100, completion_tokens=50,
           prompt_tokens_details=NS(cached_tokens=80),
           completion_tokens_details=NS(reasoning_tokens=30))
    prov, _ = _openai(_resp(usage=u))
    comp = prov.complete([Message("user", "oi")])
    assert comp.usage == {"input_tokens": 100, "output_tokens": 50,
                          "cache_read_tokens": 80, "reasoning_tokens": 30}


def test_usage_deepseek_cache_hit():
    u = NS(prompt_tokens=10, completion_tokens=2, prompt_cache_hit_tokens=7,
           prompt_tokens_details=None, completion_tokens_details=None)
    prov, _ = _openai(_resp(usage=u), cls=DeepSeekProvider, model="deepseek-v4-flash")
    assert prov.complete([Message("user", "oi")]).usage["cache_read_tokens"] == 7


def test_args_json_invalido_fica_no_metadata():
    tc = NS(id="c1", function=NS(name="f", arguments='{"a": 1'))
    prov, _ = _openai(_resp("", tool_calls=[tc], finish="tool_calls"))
    call = prov.complete([Message("user", "oi")]).tool_calls[0]
    assert call.args == {}
    assert call.metadata == {"raw_arguments": '{"a": 1', "args_error": True}


class _Saida(BaseModel):
    nome: str
    idade: int = 0


def test_length_finish_reason_error_vira_truncated():
    class LengthFinishReasonError(Exception):
        completion = NS(usage=NS(completion_tokens=16))

    prov, _ = _openai(LengthFinishReasonError("cortou"))
    with pytest.raises(TruncatedError, match="16 tokens"):
        prov.parse([Message("user", "oi")], _Saida)


def test_recusa_no_parse_vira_erro_claro():
    prov, _ = _openai(_resp(None, refusal="não posso ajudar"))
    with pytest.raises(OutputValidationError, match="não posso ajudar"):
        prov.parse([Message("user", "oi")], _Saida)


def test_strict_schema_completa_required():
    class Item(BaseModel):
        sku: str
        qtd: int = 1

    class Pedido(BaseModel):
        cliente: str
        obs: str = ""
        itens: list[Item] = []

    s = OpenAIProvider._strict_json_schema(Pedido.model_json_schema())
    assert s["required"] == ["cliente", "obs", "itens"]
    assert s["$defs"]["Item"]["required"] == ["sku", "qtd"]
    assert s["$defs"]["Item"]["additionalProperties"] is False


@pytest.mark.parametrize("msg,esperado", [
    ("This model does not support response format `json_schema`", True),
    ("response_format of type json_schema is not available for this model", True),
    ("invalid schema for response_format: 'required' is required", True),
    ("rate limit exceeded", False),
])
def test_heuristica_fallback_json_object(msg, esperado):
    assert GroqProvider._json_schema_unsupported(Exception(msg)) is esperado


def test_fallback_nao_dispara_em_429():
    e = Exception("response_format not supported")
    e.status_code = 429  # type: ignore[attr-defined]
    assert GroqProvider._json_schema_unsupported(e) is False


# ---------------- Responses API (MCP) ----------------

def _mcp():
    from jangada_ai.mcp import MCPServer

    return MCPServer(url="https://mcp.exemplo/mcp", name="srv")


def _clima(cidade: str) -> str:
    """Clima da cidade."""
    return "sol"


def test_responses_aplica_profile_filtra_params_e_traduz_historico():
    prov = OpenAIProvider(model="gpt-5", api_key="k")
    img = Image.from_bytes(b"\x89PNG", "image/png")
    msgs = [
        Message("system", "seja breve"),
        Message("user", [TextPart("o que é isto?"), img]),
        Message("assistant", [ToolCallPart(id="c1", name="_clima", args={"cidade": "Recife"})]),
        Message.tool_results(ToolCall(id="c1", name="_clima", args={}).result("sol")),
    ]
    kw = prov._responses_kwargs(msgs, {
        "mcp_servers": [_mcp()], "temperature": 0.2, "stop": ["x"], "seed": 1,
        "max_tokens": 99, "tools": [to_tool(_clima)], "tool_choice": "auto"})
    assert "temperature" not in kw and "stop" not in kw and "seed" not in kw
    assert kw["max_output_tokens"] == 99 and "max_completion_tokens" not in kw
    assert kw["instructions"] == "seja breve"
    assert kw["input"][0]["content"][0] == {"type": "input_text", "text": "o que é isto?"}
    assert kw["input"][0]["content"][1]["type"] == "input_image"
    assert kw["input"][1]["type"] == "function_call" and kw["input"][1]["call_id"] == "c1"
    assert kw["input"][2] == {"type": "function_call_output", "call_id": "c1", "output": "sol"}
    assert [t["type"] for t in kw["tools"]] == ["mcp", "function"]
    assert kw["tool_choice"] == "auto"


def test_responses_completion_traz_tool_calls_finish_e_usage():
    prov = OpenAIProvider(model="gpt-x", api_key="k")
    resp = NS(output_text="", status="completed", incomplete_details=None,
              output=[NS(type="function_call", call_id="c9", name="f", arguments='{"a": 1}')],
              usage=NS(input_tokens=5, output_tokens=2,
                       input_tokens_details=NS(cached_tokens=4),
                       output_tokens_details=NS(reasoning_tokens=1)))
    comp = prov._responses_completion(resp)
    assert comp.tool_calls[0].id == "c9" and comp.tool_calls[0].args == {"a": 1}
    assert comp.finish_reason == "tool_calls"
    assert comp.usage == {"input_tokens": 5, "output_tokens": 2,
                          "cache_read_tokens": 4, "reasoning_tokens": 1}
    trunc = NS(output_text="abc", status="incomplete", output=[], usage=None,
               incomplete_details=NS(reason="max_output_tokens"))
    assert prov._responses_completion(trunc).finish_reason == "length"


def test_sessao_mcp_no_openai_e_unsupported():
    prov = OpenAIProvider(model="gpt-x", api_key="k")
    with pytest.raises(UnsupportedError):
        prov._responses_kwargs([Message("user", "oi")], {"mcp_servers": [object()]})


def test_groq_resp_client_respeita_client_kwargs():
    prov = GroqProvider(model="m", api_key="k", timeout=7, http_client=object())
    kw = prov._resp_kwargs()
    assert kw == {"timeout": 7, "base_url": GroqProvider.GROQ_BASE_URL}


def test_azure_responses_usa_endpoint_v1(monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    prov = AzureOpenAIProvider(model="dep", api_key="k",
                               azure_endpoint="https://r.openai.azure.com/", api_version="x")
    kw = prov._v1_kwargs()
    assert kw == {"base_url": "https://r.openai.azure.com/openai/v1/", "api_key": "k"}
    with pytest.raises(UnsupportedError):
        AzureOpenAIProvider(model="dep", api_key="k")._v1_kwargs()


def test_close_fecha_client_da_responses_api():
    fechado = []
    prov = GroqProvider(model="m", api_key="k")
    prov._resp_client = NS(close=lambda: fechado.append(1))
    prov.close()
    assert fechado == [1] and prov._resp_client is None


# ---------------- embeddings em lote ----------------

def _emb_client(calls):
    def create(**kw):
        entrada = kw.get("input") or kw.get("inputs")
        calls.append(len(entrada))
        return NS(data=[NS(embedding=[float(len(t))]) for t in entrada],
                  usage=NS(prompt_tokens=len(entrada), total_tokens=len(entrada)))
    return create


def test_openai_embed_fatia_em_lotes_e_soma_usage():
    calls: list[int] = []
    prov = OpenAIProvider(model="text-embedding-3-small", api_key="k")
    prov._client = NS(embeddings=NS(create=_emb_client(calls)))
    out = prov.embed(["a"] * 600)
    assert calls == [256, 256, 88] and len(out) == 600
    assert out.usage == {"input_tokens": 600}
    calls.clear()
    prov.embed(["a"] * 5, batch_size=2)
    assert calls == [2, 2, 1]
    with pytest.raises(ValueError):
        prov.embed(["a"], batch_size=0)


async def test_mistral_aembed_fatia_em_lotes():
    calls: list[int] = []
    sync = _emb_client(calls)

    async def create_async(**kw):
        return sync(**kw)

    prov = MistralProvider(model="mistral-embed", api_key="k")
    prov._aclient = NS(embeddings=NS(create_async=create_async))  # aclient injetado é respeitado
    out = await prov.aembed(["a"] * 300)
    assert calls == [128, 128, 44] and len(out) == 300


# ---------------- Gemini ----------------

genai = pytest.importorskip("google.genai", reason="google-genai não instalado")


def _titulo(title: str, n: int = 1) -> str:
    """Busca por título."""
    return title


def test_clean_schema_preserva_parametro_chamado_title():
    bruto = {"type": "object", "title": "Args", "additionalProperties": False,
             "properties": {"title": {"type": "string", "title": "Title"},
                            "sub": {"$ref": "#/$defs/title"}},
             "$defs": {"title": {"type": "object", "title": "X",
                                 "properties": {"title": {"type": "integer"}}}},
             "required": ["title"]}
    limpo = GeminiProvider._clean_schema(bruto)
    assert limpo["properties"]["title"] == {"type": "string"}
    assert limpo["$defs"]["title"] == {"type": "object",
                                        "properties": {"title": {"type": "integer"}}}
    assert "title" not in {k for k in limpo if k != "properties"} - {"required"}
    assert "additionalProperties" not in limpo
    # ponta a ponta com to_tool
    t = to_tool(_titulo)
    assert "title" in GeminiProvider._clean_schema(t.parameters)["properties"]


def test_gemini_ids_unicos_em_chamadas_paralelas_e_resposta_pelo_nome():
    prov = GeminiProvider(model="gemini-2.5-flash", api_key="k")
    resp = NS(function_calls=[NS(name="buscar", args={"q": "a"}),
                              NS(name="buscar", args={"q": "b"})],
              usage_metadata=None, text="")
    comp = prov._completion(resp)
    assert [c.id for c in comp.tool_calls] == ["buscar#0", "buscar#1"]
    hist = [Message("user", "oi"), comp.assistant_message(),
            Message.tool_results(*(c.result(c.args["q"]) for c in comp.tool_calls))]
    contents = prov._contents(hist)
    frs = [p.function_response for p in contents[2].parts]
    assert [f.name for f in frs] == ["buscar", "buscar"]
    assert [f.response for f in frs] == [{"result": "a"}, {"result": "b"}]


def test_gemini_usa_fc_id_real_e_devolve_no_function_response():
    prov = GeminiProvider(model="gemini-3-flash", api_key="k")
    comp = prov._completion(NS(function_calls=[NS(name="f", args={}, id="call-xyz")],
                               usage_metadata=None, text=""))
    assert comp.tool_calls[0].id == "call-xyz"
    contents = prov._contents([comp.assistant_message(),
                               Message.tool_results(comp.tool_calls[0].result("r"))])
    assert contents[0].parts[0].function_call.id == "call-xyz"
    fr = contents[1].parts[0].function_response
    assert fr.name == "f" and fr.id == "call-xyz"


def test_gemini_historico_antigo_id_igual_ao_nome():
    prov = GeminiProvider(model="gemini-2.5-flash", api_key="k")
    msg = Message.tool_results(ToolCall(id="buscar", name="buscar", args={}).result("x"))
    assert prov._contents([msg])[0].parts[0].function_response.name == "buscar"


def _gemini(resp, model="gemini-2.5-flash"):
    prov = GeminiProvider(model=model, api_key="k")
    calls: list[dict] = []

    def generate_content(**kw):
        calls.append(kw)
        return resp

    prov._client = NS(models=NS(generate_content=generate_content))
    return prov, calls


def test_gemini_prompt_bloqueado_vira_bad_request_nao_server_error():
    resp = NS(candidates=[], usage_metadata=None, text=None, function_calls=None,
              prompt_feedback=NS(block_reason=NS(name="SAFETY"), block_reason_message=None))
    prov, _ = _gemini(resp)
    with pytest.raises(BadRequestError, match="SAFETY"):
        prov.complete([Message("user", "x")])
    with pytest.raises(BadRequestError):
        prov.parse([Message("user", "x")], _Saida)


def test_gemini_parse_e_transcribe_passam_pelo_guarda_de_resposta_vazia():
    from jangada_ai.message import Audio

    vazio = NS(candidates=[NS(content=None, finish_reason=NS(name="STOP"))],
               usage_metadata=None, text=None, function_calls=None, parsed=None,
               prompt_feedback=None)
    prov, _ = _gemini(vazio)
    with pytest.raises(ServerError):
        prov.parse([Message("user", "x")], _Saida)
    with pytest.raises(ServerError):
        prov.transcribe(Audio.from_bytes(b"x", "audio/mpeg"))


def test_gemini_transcribe_honra_language_e_params():
    from jangada_ai.message import Audio

    resp = NS(candidates=None, usage_metadata=None, text="olá", function_calls=None,
              prompt_feedback=None)
    prov, calls = _gemini(resp)
    comp = prov.transcribe(Audio.from_bytes(b"x", "audio/mpeg"), language="pt",
                           temperature=0, response_format="json")
    assert comp.text == "olá"
    assert "'pt'" in calls[0]["contents"][1].text
    assert calls[0]["config"].temperature == 0


def test_gemini_usage_soma_thinking_e_cache():
    meta = NS(prompt_token_count=100, candidates_token_count=20,
              thoughts_token_count=300, cached_content_token_count=60)
    prov, _ = _gemini(NS(candidates=None, usage_metadata=meta, text="oi",
                         function_calls=None, prompt_feedback=None))
    assert prov.complete([Message("user", "x")]).usage == {
        "input_tokens": 100, "output_tokens": 320,
        "reasoning_tokens": 300, "cache_read_tokens": 60}


def test_gemini_system_nao_string_e_aclient_injetado():
    prov = GeminiProvider(model="gemini-2.5-flash", api_key="k")
    cfg = prov._config([Message("system", [TextPart("regra A")]), Message("user", "x")], {})
    assert cfg.system_instruction == "regra A"
    fake = object()
    prov._aclient = fake
    assert prov.aclient is fake


def test_vertex_location_global_para_gemini3(monkeypatch):
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
    capturado: dict = {}
    monkeypatch.setattr(genai, "Client", lambda **kw: capturado.update(kw) or NS(aio=None))
    VertexProvider(model="gemini-3-flash-preview", project="p")._build_client()
    assert capturado["location"] == "global"
    VertexProvider(model="gemini-2.5-flash", project="p")._build_client()
    assert capturado["location"] == "us-central1"
    VertexProvider(model="gemini-3-pro", project="p", location="europe-west4")._build_client()
    assert capturado["location"] == "europe-west4"
