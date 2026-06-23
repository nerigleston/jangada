"""Groq: parse() cai para JSON Object mode quando o modelo não tem json_schema."""
from __future__ import annotations

from pydantic import BaseModel

from jangada_ai import Message
from jangada_ai.providers.openai_compat import GroqProvider


class Pessoa(BaseModel):
    nome: str
    idade: int


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _msg_resp(content):
    return _Obj(choices=[_Obj(message=_Obj(content=content, tool_calls=None))], usage=None)


def _groq_with_unsupported_json_schema():
    """Cliente fake: erra em json_schema, responde JSON em json_object mode."""
    calls = []

    class Completions:
        def create(self, **kw):
            calls.append(kw)
            rf = kw.get("response_format") or {}
            if rf.get("type") == "json_schema":
                raise Exception(
                    "Error code: 400 - This model does not support response format `json_schema`."
                )
            return _msg_resp('{"nome": "Ana", "idade": 30}')

    prov = GroqProvider(model="llama-3.3-70b-versatile")
    prov._client = _Obj(chat=_Obj(completions=Completions()))
    return prov, calls


def test_strict_json_schema_adiciona_additional_properties_recursivo():
    from jangada_ai.providers.openai_compat import _OpenAICompatible

    schema = {
        "type": "object",
        "properties": {
            "nome": {"type": "string"},
            "endereco": {"type": "object", "properties": {"rua": {"type": "string"}}},
        },
        "$defs": {"Item": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    }
    out = _OpenAICompatible._strict_json_schema(schema)
    assert out["additionalProperties"] is False                       # raiz
    assert out["properties"]["endereco"]["additionalProperties"] is False  # aninhado
    assert out["$defs"]["Item"]["additionalProperties"] is False      # $defs
    assert out["properties"]["nome"]["type"] == "string"              # não-objeto intacto


def test_parse_cai_para_json_object_quando_json_schema_nao_suportado():
    prov, calls = _groq_with_unsupported_json_schema()
    comp = prov.parse([Message("user", "extraia: Ana tem 30")], Pessoa)

    assert comp.parsed.nome == "Ana" and comp.parsed.idade == 30
    # 1ª tentativa: json_schema; 2ª (fallback): json_object com o schema injetado
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"] == {"type": "json_object"}
    sys_msgs = [m["content"] for m in calls[1]["messages"] if m["role"] == "system"]
    assert any("JSON" in s and "Schema" in s for s in sys_msgs)


def test_parse_erro_que_nao_e_json_schema_nao_faz_fallback():
    """Erro genérico (ex.: auth) deve propagar, não tentar json_object."""
    import pytest

    from jangada_ai.errors import LLMError

    class Completions:
        def __init__(self): self.n = 0
        def create(self, **kw):
            self.n += 1
            raise Exception("Error code: 401 - invalid api key")

    prov = GroqProvider(model="llama-3.3-70b-versatile")
    ep = Completions()
    prov._client = _Obj(chat=_Obj(completions=ep))
    with pytest.raises(LLMError):
        prov.parse([Message("user", "x")], Pessoa)
    assert ep.n == 1  # não tentou de novo


async def test_aparse_tambem_cai_para_json_object():
    calls = []

    class Completions:
        async def create(self, **kw):
            calls.append(kw)
            rf = kw.get("response_format") or {}
            if rf.get("type") == "json_schema":
                raise Exception("400 - does not support response format `json_schema`")
            return _msg_resp('{"nome": "Bia", "idade": 25}')

    prov = GroqProvider(model="llama-3.3-70b-versatile")
    prov._aclient = _Obj(chat=_Obj(completions=Completions()))
    comp = await prov.aparse([Message("user", "extraia")], Pessoa)
    assert comp.parsed.nome == "Bia"
    assert calls[1]["response_format"] == {"type": "json_object"}
