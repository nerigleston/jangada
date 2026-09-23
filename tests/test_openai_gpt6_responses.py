"""Modelos novos da OpenAI (achados no Jangada Studio, set/2026):
- gpt-6-*: mesma regra do gpt-5 (max_completion_tokens, sem temperature);
- modelos que recusam function tools no chat.completions e pedem a Responses
  API: a jangada troca de rota sozinha e lembra do modelo (sync e async).
"""
from __future__ import annotations

import pytest

from jangada_ai.errors import BadRequestError
from jangada_ai.message import Message
from jangada_ai.profiles import apply_profile
from jangada_ai.providers import openai_compat
from jangada_ai.providers.openai_compat import OpenAIProvider
from jangada_ai.tools import normalize_tools


def clima(cidade: str) -> str:
    """Clima de uma cidade."""
    return "sol"


@pytest.mark.parametrize("model", ["gpt-5", "gpt-5.6-luna", "gpt-6-sol", "gpt-6", "gpt-10-x"])
def test_gpt5_em_diante_usa_max_completion_tokens(model):
    out, _ = apply_profile("openai", model, {"max_tokens": 10, "temperature": 0.2})
    assert out == {"max_completion_tokens": 10}


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-4.1", "gpt-3.5-turbo", "gpt-5-chat-latest"])
def test_fora_da_regra(model):
    out, _ = apply_profile("openai", model, {"max_tokens": 10})
    assert out == {"max_tokens": 10}


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Recusa(Exception):
    status_code = 400

    def __init__(self):
        super().__init__(
            "Error code: 400 - Function tools with reasoning_effort are not supported for "
            "gpt-5.6-luna in /v1/chat/completions. To use function tools, use /v1/responses "
            "or set reasoning_effort to 'none'."
        )


_RESP = _Obj(
    output=[{"type": "function_call", "call_id": "c1", "name": "clima", "arguments": '{"cidade": "Recife"}'}],
    output_text="", status="completed", usage={"input_tokens": 5, "output_tokens": 2},
)


def _prov(model="gpt-5.6-luna"):
    openai_compat._TOOLS_VIA_RESPONSES.discard(model)
    prov = OpenAIProvider(model=model, api_key="k")
    log = {"chat": 0, "responses": 0}

    class Chat:
        def create(self, **kw):
            log["chat"] += 1
            raise _Recusa()

    class AChat:
        async def create(self, **kw):
            log["chat"] += 1
            raise _Recusa()

    class Resp:
        def create(self, **kw):
            log["responses"] += 1
            return _RESP

    class AResp:
        async def create(self, **kw):
            log["responses"] += 1
            return _RESP

    prov._client = _Obj(chat=_Obj(completions=Chat()), responses=Resp())
    prov._aclient = _Obj(chat=_Obj(completions=AChat()), responses=AResp())
    return prov, log


def test_tools_recusadas_no_chat_vao_pela_responses_e_o_modelo_fica_lembrado():
    prov, log = _prov()
    comp = prov.complete([Message("user", "clima?")], tools=normalize_tools([clima]))
    assert comp.tool_calls[0].name == "clima" and comp.tool_calls[0].args == {"cidade": "Recife"}
    assert log == {"chat": 1, "responses": 1}
    prov.complete([Message("user", "de novo")], tools=normalize_tools([clima]))
    assert log == {"chat": 1, "responses": 2}  # não tenta o chat de novo


async def test_async_tambem():
    prov, log = _prov()
    comp = await prov.acomplete([Message("user", "clima?")], tools=normalize_tools([clima]))
    assert comp.tool_calls[0].args == {"cidade": "Recife"}
    assert log == {"chat": 1, "responses": 1}


def test_sem_tools_o_erro_continua_sendo_erro():
    prov, _ = _prov()
    with pytest.raises(BadRequestError):
        prov.complete([Message("user", "oi")])


def test_groq_nao_tem_responses_e_nao_troca():
    from jangada_ai.providers.openai_compat import GroqProvider

    prov = GroqProvider(model="x", api_key="k")

    class Chat:
        def create(self, **kw):
            raise _Recusa()

    prov._client = _Obj(chat=_Obj(completions=Chat()))
    with pytest.raises(BadRequestError):
        prov.complete([Message("user", "x")], tools=normalize_tools([clima]))
