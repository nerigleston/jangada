"""Tool/function calling (baixo nível) no dialeto OpenAI/Groq + schema de tools."""
from __future__ import annotations

from typing import Literal

from jangada_ai import LLM, Message, ToolCall, to_tool
from jangada_ai.message import Completion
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


# ----------------- Anthropic -----------------

def _anthropic_client(resp):
    class Messages:
        def __init__(self): self.calls = []
        def create(self, **kw):
            self.calls.append(kw)
            return resp
    m = Messages()
    return _Obj(messages=m), m


def test_anthropic_envia_tools_e_parseia_tool_use():
    from jangada_ai.providers.anthropic import AnthropicProvider
    prov = AnthropicProvider(model="claude-opus-4-8")
    block = _Obj(type="tool_use", id="t1", name="get_weather", input={"city": "Recife"})
    prov._client, m = _anthropic_client(_Obj(content=[block], usage=_Obj(input_tokens=1, output_tokens=2)))
    comp = prov.complete([Message("user", "clima?")], tools=[to_tool(get_weather)], tool_choice="auto")
    assert comp.tool_calls[0].name == "get_weather"
    assert comp.tool_calls[0].args == {"city": "Recife"}
    kw = m.calls[-1]
    assert kw["tools"][0]["input_schema"]["properties"]["city"]
    assert kw["tool_choice"] == {"type": "auto"}


def test_anthropic_round_trip_tool_result_vira_user():
    from jangada_ai.providers.anthropic import AnthropicProvider
    prov = AnthropicProvider(model="claude-opus-4-8")
    comp = Completion(text="", model="m", provider="anthropic",
                      tool_calls=[ToolCall(id="t1", name="get_weather", args={"city": "Recife"})])
    result = Message.tool_results(comp.tool_calls[0].result("25°C"))
    _, convo = prov._split([Message("user", "clima?"), comp.assistant_message(), result])
    # assistant com tool_use; resultado vira role 'user' com bloco tool_result
    assert convo[1]["role"] == "assistant"
    assert convo[1]["content"][0]["type"] == "tool_use"
    assert convo[2]["role"] == "user"
    assert convo[2]["content"][0] == {"type": "tool_result", "tool_use_id": "t1", "content": "25°C"}


# ----------------- Gemini (precisa do SDK p/ os types) -----------------

class TestGeminiTools:
    def setup_method(self):
        import pytest
        pytest.importorskip("google.genai", reason="google-genai não instalado")

    def _client(self, resp):
        class Models:
            def __init__(self): self.calls = []
            def generate_content(self, **kw):
                self.calls.append(kw)
                return resp
        m = Models()
        return _Obj(models=m), m

    def test_envia_function_declarations_e_parseia_function_calls(self):
        from jangada_ai.providers.gemini import GeminiProvider
        prov = GeminiProvider(model="gemini-2.5-flash")
        resp = _Obj(function_calls=[_Obj(name="get_weather", args={"city": "Recife"})],
                    usage_metadata=_Obj(prompt_token_count=1, candidates_token_count=2), text="")
        prov._client, m = self._client(resp)
        comp = prov.complete([Message("user", "clima?")], tools=[to_tool(get_weather)], tool_choice="auto")
        assert comp.tool_calls[0].name == "get_weather"
        assert comp.tool_calls[0].args == {"city": "Recife"}
        assert comp.tool_calls[0].id == "get_weather#0"  # sem fc.id: id sintético "nome#i"
        cfg = m.calls[-1]["config"]
        assert cfg.tools  # tem function_declarations

    def test_tool_result_vira_role_user_nao_tool(self):
        # Regressão: a API do Gemini não tem role nativo pra tool_result — só
        # aceita "user"/"model" em Content. Um role="tool" aqui passa
        # despercebido em modelos com validação frouxa (gemini-3-flash-preview)
        # e estoura 400 INVALID_ARGUMENT ("Role 'tool' is not supported") em
        # modelos com validação estrita (gemini-3.8-flash). Resultado de
        # ferramenta deve virar role="user" (mesmo tratamento do Anthropic).
        from jangada_ai.providers.gemini import GeminiProvider

        prov = GeminiProvider(model="gemini-3.8-flash")
        call = ToolCall(id="buscar_produto", name="buscar_produto", args={})
        msg = Message.tool_results(call.result("melatonina 5mg"))
        assert msg.role == "tool"  # normalizado da jangada, não o nativo do provider

        contents = prov._contents([msg])
        assert contents[0].role == "user"

    def test_preserva_thought_signature_no_historico_multiturno(self):
        # Gemini 3.x anexa um thought_signature opaco a cada function call e o
        # exige de volta (sem alteração) quando o histórico é reenviado. A jangada
        # deve extraí-lo das parts, guardá-lo em ToolCall.metadata e reanexá-lo na
        # Part de saída — senão a 2ª rodada quebra com 400 INVALID_ARGUMENT.
        import types as _t

        from google.genai import types

        from jangada_ai.providers.gemini import GeminiProvider

        prov = GeminiProvider(model="gemini-3-flash-preview")
        fc_part = types.Part(
            function_call=types.FunctionCall(name="buscar_produto", args={"q": "melatonina"}),
            thought_signature=b"SIG-ABC",
        )
        cand = _t.SimpleNamespace(
            content=types.Content(role="model", parts=[fc_part]), finish_reason=None)
        resp = _t.SimpleNamespace(candidates=[cand], usage_metadata=None,
                                  function_calls=[fc_part.function_call], text="")

        comp = prov._completion(resp)
        # 1) o signature foi extraído das parts e guardado no metadata
        assert comp.tool_calls[0].metadata["gemini_thought_signature"] == b"SIG-ABC"
        # 2) sobrevive à reconstrução do assistant_message (-> ToolCallPart)
        amsg = comp.assistant_message()
        assert amsg.content[0].metadata["gemini_thought_signature"] == b"SIG-ABC"
        # 3) é reanexado na Part nativa ao remontar o histórico p/ a próxima rodada
        contents = prov._contents([amsg])
        assert contents[0].parts[0].thought_signature == b"SIG-ABC"

    def test_sem_signature_metadata_vazio_e_part_sem_signature(self):
        # gemini-2.5 não usa thought_signature: metadata fica vazio e a Part de
        # saída não ganha thought_signature (caminho inalterado).
        import types as _t

        from google.genai import types

        from jangada_ai.providers.gemini import GeminiProvider

        prov = GeminiProvider(model="gemini-2.5-flash")
        fc = types.Part(function_call=types.FunctionCall(name="f", args={}))
        cand = _t.SimpleNamespace(
            content=types.Content(role="model", parts=[fc]), finish_reason=None)
        resp = _t.SimpleNamespace(candidates=[cand], usage_metadata=None,
                                  function_calls=[fc.function_call], text="")
        comp = prov._completion(resp)
        assert comp.tool_calls[0].metadata == {}
        contents = prov._contents([comp.assistant_message()])
        assert contents[0].parts[0].thought_signature is None


# ----------------- Gemini: limpeza de schema (Pydantic -> FunctionDeclaration) -----------------

def test_gemini_clean_schema_remove_chaves_nao_suportadas():
    from jangada_ai.providers.gemini import GeminiProvider
    schema = {
        "type": "object", "title": "Pessoa", "additionalProperties": False,
        "$schema": "http://json-schema.org/draft/2020-12/schema",
        "properties": {"nome": {"type": "string", "title": "Nome"}},
        "required": ["nome"],
    }
    out = GeminiProvider._clean_schema(schema)
    assert "title" not in out and "additionalProperties" not in out and "$schema" not in out
    assert "title" not in out["properties"]["nome"]      # recursivo
    assert out["properties"]["nome"]["type"] == "string"  # preserva o resto
    assert out["required"] == ["nome"]


# ----------------- tool pré-pronta: Tavily (schema, sem rede) -----------------

def test_tavily_tem_schema_valido():
    from jangada_ai.prebuilt import tavily_search
    tool = to_tool(tavily_search)
    assert tool.name == "tavily_search"
    assert "query" in tool.parameters["properties"]
    assert tool.parameters["required"] == ["query"]   # só query é obrigatório
    assert "Tavily" in tool.description or "web" in tool.description.lower()


def test_tavily_enums_atualizados():
    # os valores aceitos devem acompanhar a API atual do Tavily (topic 'finance',
    # search_depth 'fast'/'ultra-fast') e chegar ao modelo como enum no schema.
    from jangada_ai.prebuilt import tavily_search
    props = to_tool(tavily_search).parameters["properties"]
    assert set(props["topic"]["enum"]) == {"general", "news", "finance"}
    assert set(props["search_depth"]["enum"]) == {"basic", "advanced", "fast", "ultra-fast"}


def test_literal_vira_enum_no_schema():
    def buscar(termo: str, ordem: Literal["asc", "desc"] = "asc", n: Literal[1, 2, 3] = 1):
        """Doc."""

    props = to_tool(buscar).parameters["properties"]
    assert props["ordem"] == {"type": "string", "enum": ["asc", "desc"]}
    assert props["n"] == {"type": "integer", "enum": [1, 2, 3]}  # literais int
