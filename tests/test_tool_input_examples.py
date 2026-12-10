"""`Tool.input_examples`: exemplos de entrada por ferramenta, tradução por provider (sync e async)."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from jangada_ai import LLM, Message, Tool, to_tool
from jangada_ai.providers.anthropic import AnthropicProvider
from jangada_ai.providers.openai_compat import GroqProvider, OpenAIProvider
from jangada_ai.tools import description_with_examples


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def reservar(destino: str, passageiros: int, classe: str = "economica") -> str:
    """Reserva um voo."""
    return "ok"


EXEMPLOS = [{"destino": "Recife", "passageiros": 2},
            {"destino": "Lisboa", "passageiros": 1, "classe": "executiva"}]
MSGS = [Message("user", "reserve")]


# ------------------------- Tool / to_tool -------------------------

def test_padrao_e_none():
    assert to_tool(reservar).input_examples is None


def test_to_tool_input_examples_em_callable_pydantic_dict_e_tool():
    class Busca(BaseModel):
        termo: str

    assert to_tool(reservar, input_examples=EXEMPLOS).input_examples == EXEMPLOS
    assert to_tool(Busca, input_examples=[{"termo": "x"}]).input_examples == [{"termo": "x"}]
    d = {"name": "x", "parameters": {"type": "object", "properties": {}},
         "input_examples": [{"a": 1}]}
    assert to_tool(d).input_examples == [{"a": 1}]
    t = Tool("x", "", {"type": "object", "properties": {}})
    novo = to_tool(t, input_examples=[{"a": 1}])
    assert novo.input_examples == [{"a": 1}] and t.input_examples is None  # não muta


def test_combina_com_strict():
    t = to_tool(reservar, strict=True, input_examples=EXEMPLOS)
    assert t.strict is True and t.input_examples == EXEMPLOS


def test_formato_invalido_levanta():
    with pytest.raises(TypeError):
        to_tool(reservar, input_examples={"destino": "Recife"})
    with pytest.raises(TypeError):
        to_tool(reservar, input_examples=["Recife"])
    with pytest.raises(TypeError):
        to_tool({"name": "x", "input_examples": "nada"})


def test_tool_nativa_levanta():
    from jangada_ai import web_search

    with pytest.raises(TypeError):
        to_tool(web_search(), input_examples=[{"q": "x"}])


def test_description_with_examples():
    t = to_tool(reservar, input_examples=EXEMPLOS)
    desc = description_with_examples(t)
    assert desc.startswith("Reserva um voo.\n\nExemplos de entrada:\n")
    assert '{"destino": "Recife", "passageiros": 2}' in desc
    assert desc.endswith('"classe": "executiva"}')
    assert description_with_examples(to_tool(reservar)) == "Reserva um voo."
    sem_desc = Tool("x", "", {"type": "object", "properties": {}}, input_examples=[{"a": "ç"}])
    assert description_with_examples(sem_desc) == 'Exemplos de entrada:\n{"a": "ç"}'


# ------------------------- Anthropic (campo nativo) -------------------------

def test_anthropic_envia_campo_nativo_e_descricao_intacta():
    prov = AnthropicProvider(model="claude-opus-4-8", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": [to_tool(reservar, input_examples=EXEMPLOS)]})
    spec = kw["tools"][0]
    assert spec["input_examples"] == EXEMPLOS
    assert spec["description"] == "Reserva um voo."


def test_anthropic_sem_exemplos_nao_envia_o_campo():
    prov = AnthropicProvider(model="claude-opus-4-8", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": [to_tool(reservar)]})
    assert "input_examples" not in kw["tools"][0]
    kw = prov._kwargs(MSGS, {"tools": [to_tool(reservar, input_examples=[])]})
    assert "input_examples" not in kw["tools"][0]


# ------------------------- OpenAI (chat e Responses): descrição -------------------------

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


def _confere_descricao(fn):
    assert "input_examples" not in fn
    assert "Exemplos de entrada:" in fn["description"]
    assert '"Lisboa"' in fn["description"]


def test_openai_complete_poe_exemplos_na_descricao():
    llm, ep = _openai()
    llm.complete("reserve", tools=[to_tool(reservar, input_examples=EXEMPLOS)])
    _confere_descricao(ep.calls[-1]["tools"][0]["function"])


async def test_openai_acomplete_poe_exemplos_na_descricao():
    llm, ep = _openai()
    await llm.acomplete("reserve", tools=[to_tool(reservar, input_examples=EXEMPLOS)])
    _confere_descricao(ep.calls[-1]["tools"][0]["function"])


def test_openai_responses_poe_exemplos_na_descricao():
    prov = OpenAIProvider(model="gpt-4o-mini", api_key="k")
    kw = prov._responses_kwargs(MSGS, {"tools": [to_tool(reservar, input_examples=EXEMPLOS)]})
    _confere_descricao(kw["tools"][0])


def test_groq_poe_exemplos_na_descricao():
    prov = GroqProvider(model="openai/gpt-oss-120b", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": [to_tool(reservar, input_examples=EXEMPLOS)]})
    _confere_descricao(kw["tools"][0]["function"])


def test_openai_sem_exemplos_descricao_intacta():
    llm, ep = _openai()
    llm.complete("reserve", tools=[reservar])
    assert ep.calls[-1]["tools"][0]["function"]["description"] == "Reserva um voo."


# ------------------------- Mistral / Gemini / Bedrock / Ollama -------------------------

def test_mistral_chat_e_conversations():
    from jangada_ai.providers.mistral import MistralProvider

    prov = MistralProvider(model="mistral-large-latest", api_key="k")
    t = to_tool(reservar, input_examples=EXEMPLOS)
    kw = prov._kwargs(MSGS, {"tools": [t]})
    _confere_descricao(kw["tools"][0]["function"])
    conv, _ = prov._conv_kwargs(MSGS, {"tools": [t]})
    _confere_descricao(conv["tools"][0]["function"])


def test_gemini_poe_exemplos_na_descricao():
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider

    prov = GeminiProvider(model="gemini-2.5-flash", api_key="k")
    cfg = prov._tools_config({"tools": [to_tool(reservar, input_examples=EXEMPLOS)]})
    decl = cfg["tools"][0].function_declarations[0]
    assert "Exemplos de entrada:" in decl.description


def test_bedrock_poe_exemplos_na_descricao():
    from jangada_ai.providers.bedrock import BedrockProvider

    prov = BedrockProvider(model="anthropic.claude-x", api_key="k")
    cfg = prov._tool_config([to_tool(reservar, input_examples=EXEMPLOS)], None)
    assert "Exemplos de entrada:" in cfg["tools"][0]["toolSpec"]["description"]


def test_ollama_poe_exemplos_na_descricao():
    from jangada_ai.providers.ollama import OllamaProvider

    specs = OllamaProvider._format_tools([to_tool(reservar, input_examples=EXEMPLOS)])
    _confere_descricao(specs[0]["function"])
