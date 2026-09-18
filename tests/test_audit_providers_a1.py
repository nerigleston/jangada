"""Regressões da auditoria 2026-09-17 (fork A1): Anthropic, Bedrock, base,
errors e profiles. Sem rede — clientes nativos falsos."""
from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from jangada_ai.errors import (
    APITimeoutError,
    BadRequestError,
    LLMError,
    OutputValidationError,
    ProviderError,
    ServerError,
    classify,
)
from jangada_ai.message import Message, TextPart, ToolCallPart
from jangada_ai.profiles import apply_profile
from jangada_ai.providers.anthropic import AnthropicProvider
from jangada_ai.providers.base import Provider
from jangada_ai.providers.bedrock import BedrockProvider


class P(BaseModel):
    nome: str


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


MSGS = [Message("user", "oi")]


# ------------------------------- Anthropic -------------------------------
def _an_client(resp, texts=("a", "b")):
    class Messages:
        def __init__(self): self.calls = []
        def create(self, **kw):
            self.calls.append(kw)
            return resp
        def stream(self, **kw):
            self.calls.append(kw)
            class Ctx:
                def __enter__(s): return _Obj(text_stream=iter(texts))
                def __exit__(s, *a): return False
            return Ctx()
    m = Messages()
    return _Obj(messages=m), m


def _an_aclient(resp, texts=("a", "b")):
    class Messages:
        def __init__(self): self.calls = []
        async def create(self, **kw):
            self.calls.append(kw)
            return resp
        def stream(self, **kw):
            self.calls.append(kw)
            async def gen():
                for t in texts:
                    yield t
            class Ctx:
                async def __aenter__(s): return _Obj(text_stream=gen())
                async def __aexit__(s, *a): return False
            return Ctx()
    m = Messages()
    return _Obj(messages=m), m


def _an_resp(blocks, **usage):
    u = _Obj(**({"input_tokens": 3, "output_tokens": 7} | usage))
    return _Obj(content=blocks, usage=u, stop_reason="end_turn")


_SAMPLING = dict(temperature=0.2, top_p=0.9, top_k=40)


def _assert_sampling_no_extra_body(kw):
    for k in _SAMPLING:
        assert k not in kw, f"{k} não pode ir como kwarg (anthropic>=1.0 dá TypeError)"
    assert kw["extra_body"] == _SAMPLING


def test_anthropic_sampling_vai_por_extra_body_complete_parse_stream():
    prov = AnthropicProvider(model="claude-sonnet-5")
    tool = _Obj(type="tool_use", id="t", name="extract", input={"nome": "x"})
    prov._client, m = _an_client(_an_resp([_Obj(type="text", text="oi"), tool]))
    prov.complete(MSGS, **_SAMPLING)
    _assert_sampling_no_extra_body(m.calls[-1])
    prov.parse(MSGS, P, **_SAMPLING)
    _assert_sampling_no_extra_body(m.calls[-1])
    assert list(prov.stream(MSGS, **_SAMPLING)) == ["a", "b"]
    _assert_sampling_no_extra_body(m.calls[-1])


async def test_anthropic_sampling_vai_por_extra_body_async():
    prov = AnthropicProvider(model="claude-sonnet-5")
    tool = _Obj(type="tool_use", id="t", name="extract", input={"nome": "x"})
    prov._aclient, m = _an_aclient(_an_resp([tool]))
    await prov.acomplete(MSGS, **_SAMPLING)
    _assert_sampling_no_extra_body(m.calls[-1])
    await prov.aparse(MSGS, P, **_SAMPLING)
    _assert_sampling_no_extra_body(m.calls[-1])
    assert [t async for t in prov.astream(MSGS, **_SAMPLING)] == ["a", "b"]
    _assert_sampling_no_extra_body(m.calls[-1])


def test_anthropic_sem_sampling_nao_cria_extra_body():
    prov = AnthropicProvider(model="claude-sonnet-5")
    prov._client, m = _an_client(_an_resp([_Obj(type="text", text="oi")]))
    prov.complete(MSGS, max_tokens=10)
    assert "extra_body" not in m.calls[-1]


def test_anthropic_parse_sem_tool_use_vira_output_validation():
    prov = AnthropicProvider(model="claude-sonnet-5")
    prov._client, _ = _an_client(_an_resp([_Obj(type="text", text="não posso")]))
    with pytest.raises(OutputValidationError):
        prov.parse(MSGS, P)


async def test_anthropic_aparse_sem_tool_use_nao_vira_runtime_error():
    prov = AnthropicProvider(model="claude-sonnet-5")
    prov._aclient, _ = _an_aclient(_an_resp([]))
    with pytest.raises(OutputValidationError):
        await prov.aparse(MSGS, P)


def test_anthropic_resposta_sem_content_vira_llm_error():
    prov = AnthropicProvider(model="claude-sonnet-5")
    prov._client, _ = _an_client(_Obj(content=None, usage=None))
    with pytest.raises(ServerError):
        prov.complete(MSGS)


def test_anthropic_usage_soma_cache_no_input():
    prov = AnthropicProvider(model="claude-sonnet-5")
    prov._client, _ = _an_client(_an_resp(
        [_Obj(type="text", text="x")],
        cache_creation_input_tokens=100, cache_read_input_tokens=50))
    u = prov.complete(MSGS).usage
    assert u == {"input_tokens": 153, "output_tokens": 7,
                 "cache_read_tokens": 50, "cache_write_tokens": 100}


def test_anthropic_preserva_thinking_no_historico():
    prov = AnthropicProvider(model="claude-sonnet-5")
    blocks = [
        _Obj(type="thinking", thinking="pensando", signature="sig"),
        _Obj(type="redacted_thinking", data="xx"),
        _Obj(type="tool_use", id="t1", name="soma", input={"a": 1}),
    ]
    prov._client, m = _an_client(_an_resp(blocks))
    comp = prov.complete(MSGS)
    hist = [*MSGS, comp.assistant_message()]
    prov.complete(hist)
    content = m.calls[-1]["messages"][-1]["content"]
    assert content[0] == {"type": "thinking", "thinking": "pensando", "signature": "sig"}
    assert content[1] == {"type": "redacted_thinking", "data": "xx"}
    assert content[2]["type"] == "tool_use"


def test_anthropic_parse_desliga_thinking():
    prov = AnthropicProvider(model="claude-sonnet-5")
    tool = _Obj(type="tool_use", id="t", name="extract", input={"nome": "x"})
    prov._client, m = _an_client(_an_resp([tool]))
    prov.parse(MSGS, P, thinking={"type": "enabled", "budget_tokens": 2000})
    assert "thinking" not in m.calls[-1]
    prov.complete(MSGS, thinking={"type": "enabled", "budget_tokens": 2000})
    assert "thinking" in m.calls[-1]


def test_anthropic_system_em_parts_nao_e_descartado():
    prov = AnthropicProvider(model="claude-sonnet-5")
    prov._client, m = _an_client(_an_resp([_Obj(type="text", text="x")]))
    prov.complete([Message("system", [TextPart("seja breve")]), Message("user", "oi")])
    assert m.calls[-1]["system"] == "seja breve"


# -------------------------------- Bedrock --------------------------------
def _br_resp(content, stop="end_turn", usage=None):
    return {"output": {"message": {"role": "assistant", "content": content}},
            "stopReason": stop, "usage": usage or {"inputTokens": 3, "outputTokens": 7}}


class _BrStream:
    def __init__(self, events, fail_at=None):
        self.events, self.fail_at, self.closed = events, fail_at, False
    def __iter__(self):
        for i, e in enumerate(self.events):
            if i == self.fail_at:
                raise _Throttle()
            yield e
    def close(self): self.closed = True


class _Throttle(Exception):
    response = {"ResponseMetadata": {"HTTPStatusCode": 429}}


def _br_client(resp=None, stream=None):
    class Client:
        def __init__(self): self.calls = []
        def converse(self, **kw):
            self.calls.append(kw)
            return resp
        def converse_stream(self, **kw):
            self.calls.append(kw)
            return {"stream": stream}
    return Client()


def test_bedrock_parse_sem_tool_use_vira_output_validation():
    prov = BedrockProvider(model="m")
    prov._client = _br_client(_br_resp([{"text": "recuso"}]))
    with pytest.raises(OutputValidationError):
        prov.parse(MSGS, P)


def test_bedrock_resposta_vazia_vira_llm_error():
    prov = BedrockProvider(model="m")
    prov._client = _br_client({})
    with pytest.raises(LLMError):
        prov.complete(MSGS)


async def test_bedrock_astream_classifica_erro_no_meio_e_fecha():
    from jangada_ai.errors import RateLimitError

    st = _BrStream([{"contentBlockDelta": {"delta": {"text": "a"}}}, {}], fail_at=1)
    prov = BedrockProvider(model="m")
    prov._client = _br_client(stream=st)
    got = []
    with pytest.raises(RateLimitError):
        async for t in prov.astream(MSGS):
            got.append(t)
    assert got == ["a"] and st.closed


def test_bedrock_stream_fecha_ao_terminar():
    st = _BrStream([{"contentBlockDelta": {"delta": {"text": "a"}}}])
    prov = BedrockProvider(model="m")
    prov._client = _br_client(stream=st)
    assert list(prov.stream(MSGS)) == ["a"] and st.closed


def test_bedrock_tool_choice_none_nao_envia_tools():
    from jangada_ai.tools import to_tool

    def soma(a: int) -> int:
        "soma"
        return a

    prov = BedrockProvider(model="m")
    prov._client = c = _br_client(_br_resp([{"text": "x"}]))
    prov.complete(MSGS, tools=[to_tool(soma)], tool_choice="none")
    assert "toolConfig" not in c.calls[-1]
    prov.complete(MSGS, tools=[to_tool(soma)], tool_choice="auto")
    assert c.calls[-1]["toolConfig"]["toolChoice"] == {"auto": {}}


def test_bedrock_repassa_campos_toplevel_e_texto_vazio():
    prov = BedrockProvider(model="m")
    prov._client = c = _br_client(_br_resp([{"text": "x"}]))
    prov.complete([Message("system", [TextPart("sys")]), Message("user", "")],
                  additionalModelRequestFields={"top_k": 5},
                  guardrailConfig={"guardrailIdentifier": "g"})
    kw = c.calls[-1]
    assert kw["additionalModelRequestFields"] == {"top_k": 5}
    assert kw["guardrailConfig"] == {"guardrailIdentifier": "g"}
    assert kw["system"] == [{"text": "sys"}]
    assert kw["messages"][0]["content"] == [{"text": " "}]


def test_bedrock_usage_soma_cache():
    prov = BedrockProvider(model="m")
    prov._client = _br_client(_br_resp([{"text": "x"}], usage={
        "inputTokens": 3, "outputTokens": 7, "cacheReadInputTokens": 10, "cacheWriteInputTokens": 20}))
    assert prov.complete(MSGS).usage == {
        "input_tokens": 33, "output_tokens": 7, "cache_read_tokens": 10, "cache_write_tokens": 20}


# ---------------------------------- base ----------------------------------
class _Closable:
    def __init__(self): self.closed = 0
    def close(self): self.closed += 1


class _AClosable:
    def __init__(self): self.closed = 0
    async def aclose(self): self.closed += 1


async def test_provider_close_e_aclose_idempotentes():
    prov = AnthropicProvider(model="x")
    c, a = _Closable(), _AClosable()
    prov._client, prov._aclient = c, a
    prov.close()
    prov.close()
    assert c.closed == 1 and prov._client is None and prov._aclient is None
    prov._client, prov._aclient = c, a
    await prov.aclose()
    await prov.aclose()
    assert c.closed == 2 and a.closed == 1


def test_provider_cliente_preguicoso_constroi_uma_vez_entre_threads():
    import threading
    import time

    built = []

    class Lento(AnthropicProvider):
        def _build_client(self):
            time.sleep(0.05)
            built.append(1)
            return object()

    prov = Lento(model="x")
    ts = [threading.Thread(target=lambda: prov.client) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(built) == 1


# --------------------------------- errors ---------------------------------
class _E(Exception):
    def __init__(self, status):
        super().__init__("x")
        self.status_code = status


@pytest.mark.parametrize("status,cls", [(408, APITimeoutError), (409, ServerError), (413, BadRequestError)])
def test_classify_status_novos(status, cls):
    assert isinstance(classify(_E(status), "p"), cls)


def test_classify_validation_error_request_vs_saida():
    try:
        P.model_validate({})
    except ValidationError as e:
        assert isinstance(classify(e, "p"), OutputValidationError)  # default retrocompat
        assert isinstance(classify(e, "p", request=True), BadRequestError)


# -------------------------------- profiles --------------------------------
def test_profile_vertex_herda_regras_do_gemini():
    out, _ = apply_profile("vertex", "gemini-3-pro", {"thinking_budget": 9000, "temperature": 1})
    assert out == {"thinking_level": "HIGH"}


def test_profile_azure_herda_openai_e_profile_model():
    out, _ = apply_profile("azure", "gpt-5", {"max_tokens": 10, "temperature": 1})
    assert out == {"max_completion_tokens": 10}
    out, _ = apply_profile("azure", "meu-deploy", {"max_tokens": 10}, profile_model="gpt-5-mini")
    assert out == {"max_completion_tokens": 10}


@pytest.mark.parametrize("model", ["o1", "o3-mini", "o4-mini", "o3"])
def test_profile_serie_o(model):
    out, avisos = apply_profile("openai", model, {"max_tokens": 10, "temperature": 0.1, "top_p": 1})
    assert out == {"max_completion_tokens": 10} and avisos


def test_profile_serie_o_nao_casa_outros():
    out, _ = apply_profile("openai", "omni-moderation", {"max_tokens": 10})
    assert out == {"max_tokens": 10}


def test_profile_minimal_no_25_pro_nao_vira_zero():
    out, _ = apply_profile("gemini", "gemini-2.5-pro", {"thinking_level": "MINIMAL"})
    assert out["thinking_budget"] == 128
    out, _ = apply_profile("gemini", "gemini-2.5-flash", {"thinking_level": "MINIMAL"})
    assert out["thinking_budget"] == 0


def test_profile_transform_de_um_argumento_continua_valendo():
    from jangada_ai import profiles

    n = len(profiles._RULES)
    try:
        profiles.register_profile("zz", r"^m$", profiles.Profile(
            transform=lambda p: [p.pop("a", None) and "" or "ok"]))
        out, avisos = apply_profile("zz", "m", {"a": 1})
        assert out == {} and avisos
    finally:
        del profiles._RULES[: len(profiles._RULES) - n]
