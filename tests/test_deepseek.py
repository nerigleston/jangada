"""DeepSeek: fala chat.completions num base_url próprio (mesma receita do
OpenRouter). Sem JSON Schema estrito, sem Responses API com MCP, sem
transcrição — e o quirk do modo `thinking` (precisa ir em `extra_body`)."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from jangada_ai import MCPServer
from jangada_ai.errors import UnsupportedError
from jangada_ai.message import Image, Message, TextPart
from jangada_ai.providers.openai_compat import DeepSeekProvider
from jangada_ai.providers.registry import get_provider


class Pessoa(BaseModel):
    nome: str


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


MSGS = [Message("system", "seja breve"), Message("user", "oi")]
SRV = MCPServer(url="https://mcp.exemplo/sse", name="docs", authorization_token="t0k")


def _oa_client(resp):
    """Cliente fake com chat.completions.create (e .parse, não usado aqui)."""
    class Endpoint:
        def __init__(self):
            self.calls = []

        def create(self, **kw):
            self.calls.append(kw)
            if isinstance(resp, Exception):
                raise resp
            return resp

    ep = Endpoint()
    return _Obj(chat=_Obj(completions=ep)), ep


def _oa_resp(content="olá", finish_reason="stop"):
    msg = _Obj(content=content, tool_calls=None)
    u = _Obj(prompt_tokens=10, completion_tokens=4)
    return _Obj(choices=[_Obj(message=msg, finish_reason=finish_reason)], usage=u)


# ============================ registry / identidade ============================

def test_registry_resolve_deepseek():
    assert get_provider("deepseek") is DeepSeekProvider
    assert get_provider("DEEPSEEK") is DeepSeekProvider  # case-insensitive


def test_deepseek_aparece_em_available_providers():
    from jangada_ai import available_providers

    assert "deepseek" in available_providers()


def test_deepseek_identidade():
    prov = DeepSeekProvider(model="deepseek-v4-flash")
    assert prov.name == "deepseek"
    assert prov.env_key == "DEEPSEEK_API_KEY"
    assert prov.supports_parse_helper is False


def test_deepseek_build_client_usa_base_url_proprio(monkeypatch):
    captured_sync, captured_async = {}, {}

    class FakeSync:
        def __init__(self, **kw):
            captured_sync.update(kw)

    class FakeAsync:
        def __init__(self, **kw):
            captured_async.update(kw)

    prov = DeepSeekProvider(model="deepseek-v4-flash", api_key="k")
    monkeypatch.setattr(
        prov, "_import", lambda name: FakeSync if name == "OpenAI" else FakeAsync
    )
    prov.client  # propriedades lazy — força a construção
    prov.aclient
    assert captured_sync == {"base_url": DeepSeekProvider.BASE_URL, "api_key": "k"}
    assert captured_async == {"base_url": DeepSeekProvider.BASE_URL, "api_key": "k"}


# ================================== complete ==================================

def test_deepseek_complete_mapeia_texto_e_usage():
    prov = DeepSeekProvider(model="deepseek-v4-flash")
    prov._client, ep = _oa_client(_oa_resp("resposta"))
    comp = prov.complete(MSGS, temperature=0.3, top_k=9)
    assert comp.text == "resposta" and comp.provider == "deepseek"
    assert comp.usage == {"input_tokens": 10, "output_tokens": 4}
    sent = ep.calls[-1]
    assert sent["model"] == "deepseek-v4-flash" and sent["temperature"] == 0.3
    assert "top_k" not in sent  # descartado no dialeto chat.completions


def test_deepseek_vision_usa_image_url_data_uri():
    prov = DeepSeekProvider(model="deepseek-v4-flash-vision-exp")
    prov._client, ep = _oa_client(_oa_resp())
    img = Image.from_bytes(b"\x89PNG", "image/png")
    prov.complete([Message("user", [TextPart("o que é isto?"), img])])
    parts = ep.calls[-1]["messages"][-1]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


async def test_deepseek_acomplete():
    prov = DeepSeekProvider(model="deepseek-v4-flash")

    class AEndpoint:
        async def create(self, **kw):
            return _oa_resp("async ok")

    prov._aclient = _Obj(chat=_Obj(completions=AEndpoint()))
    comp = await prov.acomplete(MSGS)
    assert comp.text == "async ok"


# ---- quirk: modo `thinking` precisa ir em extra_body ----

def test_deepseek_thinking_vai_para_extra_body():
    prov = DeepSeekProvider(model="deepseek-v4-pro")
    prov._client, ep = _oa_client(_oa_resp())
    # `thinking=` chega aqui como um param direto do provider (é o que `extra=`
    # da LLM faz por baixo dos panos: mescla no **params antes de chamar o provider).
    prov.complete(MSGS, thinking={"type": "enabled", "reasoning_effort": "high"})
    sent = ep.calls[-1]
    assert "thinking" not in sent  # não pode ir solto (o SDK oficial rejeitaria)
    assert sent["extra_body"] == {"thinking": {"type": "enabled", "reasoning_effort": "high"}}


def test_deepseek_sem_thinking_nao_cria_extra_body():
    prov = DeepSeekProvider(model="deepseek-v4-flash")
    prov._client, ep = _oa_client(_oa_resp())
    prov.complete(MSGS)
    assert "extra_body" not in ep.calls[-1]


# ---- structured output: direto pro JSON Object mode, sem tentar json_schema ----

def test_deepseek_parse_vai_direto_para_json_object():
    prov = DeepSeekProvider(model="deepseek-v4-flash")
    prov._client, ep = _oa_client(_oa_resp('{"nome": "Ana"}'))
    comp = prov.parse(MSGS, Pessoa)
    assert comp.parsed == Pessoa(nome="Ana")
    assert len(ep.calls) == 1  # sem tentativa de json_schema antes
    assert ep.calls[-1]["response_format"] == {"type": "json_object"}
    sys_msgs = [m["content"] for m in ep.calls[-1]["messages"] if m["role"] == "system"]
    assert any("JSON" in s and "Schema" in s for s in sys_msgs)


async def test_deepseek_aparse_vai_direto_para_json_object():
    calls = []

    class Endpoint:
        async def create(self, **kw):
            calls.append(kw)
            return _oa_resp('{"nome": "Bia"}')

    prov = DeepSeekProvider(model="deepseek-v4-flash")
    prov._aclient = _Obj(chat=_Obj(completions=Endpoint()))
    comp = await prov.aparse(MSGS, Pessoa)
    assert comp.parsed == Pessoa(nome="Bia")
    assert len(calls) == 1
    assert calls[-1]["response_format"] == {"type": "json_object"}


def test_deepseek_parse_truncado_levanta_erro_claro():
    from jangada_ai.errors import TruncatedError

    prov = DeepSeekProvider(model="deepseek-v4-flash")
    prov._client, _ = _oa_client(_oa_resp('{"nome": "A', finish_reason="length"))
    with pytest.raises(TruncatedError):
        prov.parse(MSGS, Pessoa)


# ---- sem Responses API com MCP remoto ----

def test_deepseek_mcp_remoto_nao_suportado():
    prov = DeepSeekProvider(model="deepseek-v4-flash")
    with pytest.raises(UnsupportedError, match="Responses API"):
        prov.complete(MSGS, mcp_servers=[SRV])


async def test_deepseek_amcp_remoto_nao_suportado():
    prov = DeepSeekProvider(model="deepseek-v4-flash")
    with pytest.raises(UnsupportedError, match="Responses API"):
        await prov.acomplete(MSGS, mcp_servers=[SRV])


# ---- sem endpoint de transcrição ----

def test_deepseek_transcricao_nao_suportada():
    from jangada_ai.message import Audio

    prov = DeepSeekProvider(model="deepseek-v4-flash")
    with pytest.raises(UnsupportedError, match="transcrição"):
        prov.transcribe(Audio.from_bytes(b"snd", "audio/wav", name="a.wav"))


async def test_deepseek_atranscricao_nao_suportada():
    from jangada_ai.message import Audio

    prov = DeepSeekProvider(model="deepseek-v4-flash")
    with pytest.raises(UnsupportedError, match="transcrição"):
        await prov.atranscribe(Audio.from_bytes(b"snd", "audio/wav", name="a.wav"))


# ================================== streaming ==================================

def test_deepseek_stream_concatena_deltas():
    class Endpoint:
        def create(self, **kw):
            assert kw["stream"] is True

            def gen():
                for texto in ("ol", "á!"):
                    yield _Obj(choices=[_Obj(delta=_Obj(content=texto))])

            return gen()

    prov = DeepSeekProvider(model="deepseek-v4-flash")
    prov._client = _Obj(chat=_Obj(completions=Endpoint()))
    assert "".join(prov.stream(MSGS)) == "olá!"
