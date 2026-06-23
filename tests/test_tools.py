"""Tool/function calling (baixo nível) no dialeto OpenAI/Groq + schema de tools."""
from __future__ import annotations

from jangada_ai import LLM, Message, ToolCall, to_tool
from jangada_ai.message import Completion, ToolCallPart, ToolResultPart
from jangada_ai.providers.openai_compat import OpenAIProvider


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _client(resp):
    class Endpoint:
        def __init__(self): self.calls = []
        def create(self, **kw):
            self.calls.append(kw)
            return resp
    ep = Endpoint()
    return _Obj(chat=_Obj(completions=ep)), ep


# ----------------- schema a partir de função -----------------

def get_weather(city: str, units: str = "metric") -> str:
    """Retorna o clima de uma cidade.

    Detalhes extras ignorados na descrição.
    """
    return "ok"


def test_schema_derivado_da_funcao():
    tool = to_tool(get_weather)
    assert tool.name == "get_weather"
    assert tool.description == "Retorna o clima de uma cidade."
    assert tool.parameters["properties"]["city"] == {"type": "string"}
    assert tool.parameters["properties"]["units"] == {"type": "string"}
    assert tool.parameters["required"] == ["city"]  # units tem default -> opcional


def test_dict_e_aceito_como_tool():
    tool = to_tool({"name": "x", "description": "d", "parameters": {"type": "object", "properties": {}}})
    assert tool.name == "x"


# ----------------- request: tools formatadas -----------------

def test_complete_envia_tools_no_formato_openai():
    prov = OpenAIProvider(model="gpt-4o-mini")
    msg = _Obj(content="", tool_calls=None)
    prov._client, ep = _client(_Obj(choices=[_Obj(message=msg)], usage=None))
    llm = LLM("openai", "gpt-4o-mini")
    llm.provider = prov  # injeta o provider com cliente fake
    llm.complete("clima?", tools=[get_weather], tool_choice="auto")
    kw = ep.calls[-1]
    assert kw["tool_choice"] == "auto"
    fn = kw["tools"][0]["function"]
    assert kw["tools"][0]["type"] == "function"
    assert fn["name"] == "get_weather"
    assert "city" in fn["parameters"]["properties"]


def test_tool_choice_por_nome_vira_objeto():
    prov = OpenAIProvider(model="gpt-4o-mini")
    msg = _Obj(content="", tool_calls=None)
    prov._client, ep = _client(_Obj(choices=[_Obj(message=msg)], usage=None))
    llm = LLM("openai", "gpt-4o-mini")
    llm.provider = prov
    llm.complete("clima?", tools=[get_weather], tool_choice="get_weather")
    assert ep.calls[-1]["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}


# ----------------- response: tool_calls parseadas -----------------

def test_resposta_com_tool_calls_vira_completion_tool_calls():
    prov = OpenAIProvider(model="gpt-4o-mini")
    tc = _Obj(id="call_1", function=_Obj(name="get_weather", arguments='{"city": "Recife"}'))
    msg = _Obj(content=None, tool_calls=[tc])
    prov._client, _ = _client(_Obj(choices=[_Obj(message=msg)], usage=None))
    comp = prov.complete([Message("user", "clima em Recife?")])
    assert len(comp.tool_calls) == 1
    call = comp.tool_calls[0]
    assert isinstance(call, ToolCall)
    assert call.name == "get_weather" and call.args == {"city": "Recife"}


# ----------------- round-trip do histórico -----------------

def test_historico_com_tool_call_e_result_traduz_certo():
    prov = OpenAIProvider(model="gpt-4o-mini")
    comp = Completion(text="", model="m", provider="openai",
                      tool_calls=[ToolCall(id="call_1", name="get_weather", args={"city": "Recife"})])
    assistant = comp.assistant_message()
    result = Message.tool_results(comp.tool_calls[0].result("25°C, ensolarado"))

    msgs = prov._msgs([Message("user", "clima?"), assistant, result])
    # 1) user, 2) assistant com tool_calls, 3) tool com tool_call_id
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert msgs[2] == {"role": "tool", "tool_call_id": "call_1", "content": "25°C, ensolarado"}


# ----------------- tool pré-pronta: Tavily (schema, sem rede) -----------------

def test_tavily_tem_schema_valido():
    from jangada_ai.prebuilt import tavily_search
    tool = to_tool(tavily_search)
    assert tool.name == "tavily_search"
    assert "query" in tool.parameters["properties"]
    assert tool.parameters["required"] == ["query"]   # só query é obrigatório
    assert "Tavily" in tool.description or "web" in tool.description.lower()
