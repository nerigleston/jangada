"""OmniRoute / JangadaRouter: gateway self-hosted que fala chat.completions.
Endereço por base_url= > OMNIROUTE_BASE_URL > localhost:20128/v1; chave opcional."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from jangada_ai import LLM
from jangada_ai.message import Message
from jangada_ai.providers.openai_compat import OmniRouteProvider
from jangada_ai.providers.registry import get_provider


class Pessoa(BaseModel):
    nome: str


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


MSGS = [Message("user", "oi")]


class _Endpoint:
    def __init__(self, resps):
        self.resps = list(resps)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        r = self.resps.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class _AEndpoint(_Endpoint):
    async def create(self, **kw):  # type: ignore[override]
        return _Endpoint.create(self, **kw)


def _resp(content="olá"):
    msg = _Obj(content=content, tool_calls=None)
    u = _Obj(prompt_tokens=10, completion_tokens=4)
    return _Obj(choices=[_Obj(message=msg, finish_reason="stop")], usage=u)


def _prov(model="openai/gpt-5.5", ep=None, **kw):
    p = OmniRouteProvider(model, **kw)
    if ep is not None:
        p._client = _Obj(chat=_Obj(completions=ep))
    return p


@pytest.fixture
def capture_sdk(monkeypatch):
    """Troca as classes do SDK por fakes que guardam os kwargs do construtor."""
    seen: list[dict] = []

    class Fake:
        def __init__(self, **kw):
            seen.append(kw)

    monkeypatch.setattr(OmniRouteProvider, "_import", lambda self, name: Fake)
    return seen


# ============================ registry ============================

def test_registry_resolve_omniroute():
    assert get_provider("omniroute") is OmniRouteProvider
    assert get_provider("OmniRoute") is OmniRouteProvider


def test_aparece_em_available_providers():
    from jangada_ai import available_providers

    assert "omniroute" in available_providers()


# ============================ endereço e chave ============================

def test_padrao_localhost_sem_chave(monkeypatch, capture_sdk):
    monkeypatch.delenv("OMNIROUTE_BASE_URL", raising=False)
    monkeypatch.delenv("OMNIROUTE_API_KEY", raising=False)
    _prov()._build_client()
    assert capture_sdk[0]["base_url"] == "http://localhost:20128/v1"
    assert capture_sdk[0]["api_key"] == OmniRouteProvider.NO_KEY


def test_env_define_endereco_e_chave(monkeypatch, capture_sdk):
    monkeypatch.setenv("OMNIROUTE_BASE_URL", "https://router.exemplo.com/v1/")
    monkeypatch.setenv("OMNIROUTE_API_KEY", "sk-router")
    _prov()._build_async_client()
    assert capture_sdk[0]["base_url"] == "https://router.exemplo.com/v1"
    assert capture_sdk[0]["api_key"] == "sk-router"


def test_base_url_e_api_key_do_construtor_vencem_env(monkeypatch, capture_sdk):
    monkeypatch.setenv("OMNIROUTE_BASE_URL", "https://env/v1")
    monkeypatch.setenv("OMNIROUTE_API_KEY", "env-key")
    _prov(api_key="minha", base_url="http://10.0.0.5:20128/v1", timeout=30)._build_client()
    kw = capture_sdk[0]
    assert kw["base_url"] == "http://10.0.0.5:20128/v1"
    assert kw["api_key"] == "minha"
    assert kw["timeout"] == 30


# ============================ chamadas ============================

def test_complete_manda_model_do_catalogo():
    ep = _Endpoint([_resp("oi!")])
    comp = _prov("anthropic/claude-sonnet-5-5", ep).complete(MSGS)
    assert comp.text == "oi!"
    assert ep.calls[0]["model"] == "anthropic/claude-sonnet-5-5"


async def test_acomplete():
    ep = _AEndpoint([_resp("assíncrono")])
    p = OmniRouteProvider("combo-barato")
    p._aclient = _Obj(chat=_Obj(completions=ep))
    comp = await p.acomplete(MSGS)
    assert comp.text == "assíncrono"
    assert ep.calls[0]["model"] == "combo-barato"


def test_parse_usa_json_schema_sem_helper():
    ep = _Endpoint([_resp('{"nome": "Ana"}')])
    comp = _prov(ep=ep).parse(MSGS, Pessoa)
    assert comp.parsed == Pessoa(nome="Ana")
    assert ep.calls[0]["response_format"]["type"] == "json_schema"


async def test_aparse():
    ep = _AEndpoint([_resp('{"nome": "Bia"}')])
    p = OmniRouteProvider("openai/gpt-5.5")
    p._aclient = _Obj(chat=_Obj(completions=ep))
    comp = await p.aparse(MSGS, Pessoa)
    assert comp.parsed == Pessoa(nome="Bia")


def test_stream_pede_usage():
    kw = _prov()._stream_kwargs(MSGS, {})
    assert kw["stream"] is True
    assert kw["stream_options"] == {"include_usage": True}


def test_llm_de_ponta_a_ponta(monkeypatch):
    ep = _Endpoint([_resp("via router")])
    llm = LLM("omniroute", "openai/gpt-5.5")
    llm.provider._client = _Obj(chat=_Obj(completions=ep))
    assert llm.complete("oi").text == "via router"


def test_custo_por_id_do_catalogo_e_none_para_combo():
    from jangada_ai.pricing import compute_cost

    u = {"input_tokens": 1000, "output_tokens": 1000}
    assert compute_cost("openai/gpt-5.5", u, provider="omniroute") is not None
    assert compute_cost("combo-padrao", u, provider="omniroute") is None
