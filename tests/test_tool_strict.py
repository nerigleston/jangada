"""`Tool.strict`: strict tool use por ferramenta, tradução por provider (sync e async)."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from jangada_ai import LLM, Message, Tool, to_tool
from jangada_ai.providers.anthropic import AnthropicProvider
from jangada_ai.providers.openai_compat import (
    DeepSeekProvider,
    GroqProvider,
    OpenAIProvider,
)
from jangada_ai.tools import strict_schema


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def reservar(destino: str, passageiros: int, classe: str = "economica") -> str:
    """Reserva um voo."""
    return "ok"


MSGS = [Message("user", "reserve")]


# ------------------------- Tool / to_tool -------------------------

def test_padrao_e_none():
    assert to_tool(reservar).strict is None


def test_to_tool_strict_em_callable_pydantic_dict_e_tool():
    class Busca(BaseModel):
        termo: str

    assert to_tool(reservar, strict=True).strict is True
    assert to_tool(Busca, strict=True).strict is True
    d = {"name": "x", "parameters": {"type": "object", "properties": {}}, "strict": True}
    assert to_tool(d).strict is True
    t = Tool("x", "", {"type": "object", "properties": {}})
    novo = to_tool(t, strict=True)
    assert novo.strict is True and t.strict is None  # não muta o original


def test_to_tool_strict_em_tool_nativa_levanta():
    from jangada_ai import web_search

    with pytest.raises(TypeError):
        to_tool(web_search(), strict=True)


def test_strict_schema_recursivo():
    schema = {"type": "object", "properties": {
        "a": {"type": "string"},
        "b": {"type": "object", "properties": {"c": {"type": "integer"}}},
    }, "required": ["a"]}
    s = strict_schema(schema)
    assert s["additionalProperties"] is False
    assert s["properties"]["b"]["additionalProperties"] is False
    assert s["required"] == ["a"]  # sem all_required, não mexe
    s2 = strict_schema(schema, all_required=True)
    assert s2["required"] == ["a", "b"]
    assert s2["properties"]["b"]["required"] == ["c"]
    assert "additionalProperties" not in schema  # não muta a entrada


# ------------------------- Anthropic -------------------------

def test_anthropic_envia_strict_e_schema_fechado():
    prov = AnthropicProvider(model="claude-opus-4-8", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": [to_tool(reservar, strict=True)]})
    spec = kw["tools"][0]
    assert spec["strict"] is True
    assert spec["input_schema"]["additionalProperties"] is False
    assert spec["input_schema"]["required"] == ["destino", "passageiros"]  # opcional segue opcional


def test_anthropic_sem_strict_nao_envia_o_campo():
    prov = AnthropicProvider(model="claude-opus-4-8", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": [to_tool(reservar)]})
    assert "strict" not in kw["tools"][0]
    assert "additionalProperties" not in kw["tools"][0]["input_schema"]


def test_anthropic_strict_false_explicito():
    prov = AnthropicProvider(model="claude-opus-4-8", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": [to_tool(reservar, strict=False)]})
    assert kw["tools"][0]["strict"] is False


# ------------------------- OpenAI (chat e Responses) -------------------------

class _Endpoint:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def create(self, **kw):
        self.calls.append(kw)
        return self.resp


def _openai():
    prov = OpenAIProvider(model="gpt-4o-mini", api_key="k")
    ep = _Endpoint(_Obj(choices=[_Obj(message=_Obj(content="ok", tool_calls=None),
                                      finish_reason="stop")], usage=None))

    class _AsyncCompletions:
        async def create(self, **kw):
            return ep.create(**kw)

    prov._client = _Obj(chat=_Obj(completions=ep))
    prov._aclient = _Obj(chat=_Obj(completions=_AsyncCompletions()))
    llm = LLM("openai", "gpt-4o-mini", api_key="k")
    llm.provider = prov
    return llm, ep


def _confere_openai(fn):
    assert fn["strict"] is True
    assert fn["parameters"]["additionalProperties"] is False
    # OpenAI exige todas as propriedades em `required`
    assert fn["parameters"]["required"] == ["destino", "passageiros", "classe"]


def test_openai_complete_envia_strict():
    llm, ep = _openai()
    llm.complete("reserve", tools=[to_tool(reservar, strict=True)])
    _confere_openai(ep.calls[-1]["tools"][0]["function"])


async def test_openai_acomplete_envia_strict():
    llm, ep = _openai()
    await llm.acomplete("reserve", tools=[to_tool(reservar, strict=True)])
    _confere_openai(ep.calls[-1]["tools"][0]["function"])


def test_openai_padrao_nao_envia_strict():
    llm, ep = _openai()
    llm.complete("reserve", tools=[reservar])
    fn = ep.calls[-1]["tools"][0]["function"]
    assert "strict" not in fn and "additionalProperties" not in fn["parameters"]


def test_openai_responses_envia_strict():
    prov = OpenAIProvider(model="gpt-4o-mini", api_key="k")
    kw = prov._responses_kwargs(MSGS, {"tools": [to_tool(reservar, strict=True)]})
    _confere_openai(kw["tools"][0])
    kw = prov._responses_kwargs(MSGS, {"tools": [to_tool(reservar, strict=False)]})
    assert kw["tools"][0]["strict"] is False


@pytest.mark.parametrize("cls, model", [(GroqProvider, "openai/gpt-oss-120b"),
                                        (DeepSeekProvider, "deepseek-chat")])
def test_groq_e_deepseek_descartam(cls, model):
    prov = cls(model=model, api_key="k")
    kw = prov._kwargs(MSGS, {"tools": [to_tool(reservar, strict=True)]})
    fn = kw["tools"][0]["function"]
    assert "strict" not in fn and "additionalProperties" not in fn["parameters"]


# ------------------------- Mistral / Gemini -------------------------

def test_mistral_chat_e_conversations_enviam_strict():
    from jangada_ai.providers.mistral import MistralProvider

    prov = MistralProvider(model="mistral-large-latest", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": [to_tool(reservar, strict=True)]})
    _confere_openai(kw["tools"][0]["function"])
    conv, _ = prov._conv_kwargs(MSGS, {"tools": [to_tool(reservar, strict=True)]})
    _confere_openai(conv["tools"][0]["function"])


def test_gemini_ignora_strict():
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider

    prov = GeminiProvider(model="gemini-2.5-flash", api_key="k")
    cfg = prov._tools_config({"tools": [to_tool(reservar, strict=True)]})
    assert "strict" not in str(cfg)
