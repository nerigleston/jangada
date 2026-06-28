"""Testes dos providers novos (Azure OpenAI, AWS Bedrock, Vertex AI) com clientes
nativos FALSOS — sem rede e sem exigir os SDKs reais.

- Azure: reusa `_OpenAICompatible`; injetamos um client fake estilo OpenAI.
- Bedrock: client fake com `converse`/`converse_stream` (shape da Converse API).
- Vertex: herda `GeminiProvider`; verificamos roteamento e construção do client
  (monkeypatch em `google.genai.Client`).
"""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from jangada_ai.message import Image, Message, TextPart
from jangada_ai.providers.bedrock import BedrockProvider
from jangada_ai.providers.openai_compat import AzureOpenAIProvider
from jangada_ai.providers.registry import get_provider


class P(BaseModel):
    nome: str


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


MSGS = [Message("system", "seja breve"), Message("user", "oi")]


# ============================ registry / roteamento ============================

def test_registry_resolve_novos_providers():
    from jangada_ai.providers.gemini import VertexProvider

    assert get_provider("azure") is AzureOpenAIProvider
    assert get_provider("bedrock") is BedrockProvider
    assert get_provider("vertex") is VertexProvider
    # case-insensitive
    assert get_provider("AZURE") is AzureOpenAIProvider


def test_novos_providers_aparecem_em_available():
    from jangada_ai import available_providers

    disp = available_providers()
    assert {"azure", "bedrock", "vertex"} <= set(disp)


# ================================ Azure OpenAI ================================

def _oa_client(resp):
    class Endpoint:
        def __init__(self):
            self.calls = []

        def _ret(self, kw):
            self.calls.append(kw)
            if isinstance(resp, Exception):
                raise resp
            return resp

        def create(self, **kw):
            return self._ret(kw)

        def parse(self, **kw):
            return self._ret(kw)

    ep = Endpoint()
    return _Obj(chat=_Obj(completions=ep)), ep


def _oa_resp(content="olá", parsed=None):
    msg = _Obj(content=content, parsed=parsed)
    u = _Obj(prompt_tokens=10, completion_tokens=4)
    return _Obj(choices=[_Obj(message=msg, finish_reason="stop")], usage=u)


def test_azure_identidade_e_env():
    prov = AzureOpenAIProvider(model="meu-deploy")
    assert prov.name == "azure"
    assert prov.env_key == "AZURE_OPENAI_API_KEY"
    assert prov.supports_parse_helper is True


def test_azure_complete_roteia_via_chat_completions():
    prov = AzureOpenAIProvider(model="meu-deploy")
    prov._client, ep = _oa_client(_oa_resp("resposta"))
    comp = prov.complete(MSGS, temperature=0.3)
    assert comp.text == "resposta" and comp.provider == "azure"
    # o "model" enviado é o nome do deployment
    assert ep.calls[-1]["model"] == "meu-deploy"
    assert ep.calls[-1]["temperature"] == 0.3


def test_azure_parse_usa_helper_nativo():
    prov = AzureOpenAIProvider(model="meu-deploy")
    prov._client, ep = _oa_client(_oa_resp(parsed=P(nome="Ana")))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Ana")
    assert ep.calls[-1]["response_format"] is P


async def test_azure_acomplete():
    prov = AzureOpenAIProvider(model="meu-deploy")

    class AEndpoint:
        async def create(self, **kw):
            return _oa_resp("async ok")

    prov._aclient = _Obj(chat=_Obj(completions=AEndpoint()))
    comp = await prov.acomplete(MSGS)
    assert comp.text == "async ok"


def test_azure_kwargs_monta_endpoint_e_versao(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://ex.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
    monkeypatch.delenv("OPENAI_API_VERSION", raising=False)
    prov = AzureOpenAIProvider(model="meu-deploy")
    kw = prov._azure_kwargs()
    assert kw["azure_endpoint"] == "https://ex.openai.azure.com"
    assert kw["api_key"] == "k"
    assert kw["api_version"] == AzureOpenAIProvider.DEFAULT_API_VERSION


# ================================== Bedrock ==================================

def _bedrock_client(resp, *, stream_events=None):
    class Client:
        def __init__(self):
            self.calls = []

        def converse(self, **kw):
            self.calls.append(kw)
            if isinstance(resp, Exception):
                raise resp
            return resp

        def converse_stream(self, **kw):
            self.calls.append(kw)
            return {"stream": iter(stream_events or [])}

    c = Client()
    return c, c


def _bedrock_resp(content, stop="end_turn"):
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "usage": {"inputTokens": 12, "outputTokens": 5},
        "stopReason": stop,
    }


def test_bedrock_identidade():
    prov = BedrockProvider(model="anthropic.claude-3-5-sonnet-20240620-v1:0")
    assert prov.name == "bedrock"
    assert prov.env_key is None


def test_bedrock_complete_traduz_system_e_usage():
    prov = BedrockProvider(model="anthropic.claude-3-haiku-20240307-v1:0")
    prov._client, c = _bedrock_client(_bedrock_resp([{"text": "resposta"}]))
    comp = prov.complete(MSGS, temperature=0.2, max_tokens=128, stop="FIM", top_k=9)
    assert comp.text == "resposta"
    assert comp.usage == {"input_tokens": 12, "output_tokens": 5}
    kw = c.calls[-1]
    assert kw["system"] == [{"text": "seja breve"}]
    assert kw["messages"] == [{"role": "user", "content": [{"text": "oi"}]}]
    inf = kw["inferenceConfig"]
    assert inf["temperature"] == 0.2 and inf["maxTokens"] == 128
    assert inf["stopSequences"] == ["FIM"]  # str normalizado para lista
    assert "topK" not in inf  # top_k não vai pro inferenceConfig


def test_bedrock_vision_vira_bloco_image():
    prov = BedrockProvider(model="anthropic.claude-3-5-sonnet-20240620-v1:0")
    prov._client, c = _bedrock_client(_bedrock_resp([{"text": "x"}]))
    img = Image.from_bytes(b"abc", "image/jpeg")
    prov.complete([Message("user", [TextPart("veja"), img])])
    blocks = c.calls[-1]["messages"][-1]["content"]
    assert blocks[0] == {"text": "veja"}
    assert blocks[1]["image"]["format"] == "jpeg"
    assert blocks[1]["image"]["source"]["bytes"] == b"abc"


def test_bedrock_parse_tool_forcing():
    prov = BedrockProvider(model="anthropic.claude-3-5-sonnet-20240620-v1:0")
    content = [{"toolUse": {"toolUseId": "t1", "name": "extract", "input": {"nome": "Bia"}}}]
    prov._client, c = _bedrock_client(_bedrock_resp(content, stop="tool_use"))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Bia")
    tc = c.calls[-1]["toolConfig"]
    assert tc["toolChoice"] == {"tool": {"name": "extract"}}
    assert tc["tools"][0]["toolSpec"]["name"] == "extract"


def test_bedrock_tool_calls_mapeados():
    prov = BedrockProvider(model="anthropic.claude-3-5-sonnet-20240620-v1:0")
    content = [{"toolUse": {"toolUseId": "abc", "name": "clima", "input": {"cidade": "SP"}}}]
    prov._client, _ = _bedrock_client(_bedrock_resp(content, stop="tool_use"))

    def clima(cidade: str) -> str:
        """Clima."""
        return "sol"

    from jangada_ai.tools import to_tool

    comp = prov.complete(MSGS, tools=[to_tool(clima)], tool_choice="auto")
    assert comp.tool_calls[0].name == "clima"
    assert comp.tool_calls[0].args == {"cidade": "SP"}
    assert comp.tool_calls[0].id == "abc"


def test_bedrock_max_tokens_vira_length():
    prov = BedrockProvider(model="anthropic.claude-3-haiku-20240307-v1:0")
    prov._client, _ = _bedrock_client(_bedrock_resp([{"text": "x"}], stop="max_tokens"))
    comp = prov.complete(MSGS)
    assert comp.finish_reason == "length"


def test_bedrock_stream():
    events = [
        {"contentBlockDelta": {"delta": {"text": "a"}}},
        {"contentBlockDelta": {"delta": {"text": "b"}}},
        {"messageStop": {"stopReason": "end_turn"}},  # ignorado (sem texto)
    ]
    prov = BedrockProvider(model="anthropic.claude-3-haiku-20240307-v1:0")
    prov._client, _ = _bedrock_client(None, stream_events=events)
    assert list(prov.stream(MSGS)) == ["a", "b"]


async def test_bedrock_acomplete_via_thread():
    prov = BedrockProvider(model="anthropic.claude-3-haiku-20240307-v1:0")
    prov._client, _ = _bedrock_client(_bedrock_resp([{"text": "async"}]))
    comp = await prov.acomplete(MSGS)
    assert comp.text == "async"


async def test_bedrock_astream_via_thread():
    events = [
        {"contentBlockDelta": {"delta": {"text": "x"}}},
        {"contentBlockDelta": {"delta": {"text": "y"}}},
    ]
    prov = BedrockProvider(model="anthropic.claude-3-haiku-20240307-v1:0")
    prov._client, _ = _bedrock_client(None, stream_events=events)
    out = [chunk async for chunk in prov.astream(MSGS)]
    assert out == ["x", "y"]


def test_bedrock_erro_botocore_normaliza_status():
    from jangada_ai.errors import RateLimitError

    class ClientError(Exception):
        def __init__(self):
            super().__init__("throttled")
            self.response = {"ResponseMetadata": {"HTTPStatusCode": 429}}

    prov = BedrockProvider(model="anthropic.claude-3-haiku-20240307-v1:0")
    prov._client, _ = _bedrock_client(ClientError())
    with pytest.raises(RateLimitError):
        prov.complete(MSGS)


def test_bedrock_mcp_server_side_nao_suportado():
    from jangada_ai.errors import UnsupportedError
    from jangada_ai.mcp import MCPServer

    prov = BedrockProvider(model="anthropic.claude-3-haiku-20240307-v1:0")
    prov._client, _ = _bedrock_client(_bedrock_resp([{"text": "x"}]))
    with pytest.raises(UnsupportedError):
        prov.complete(MSGS, mcp_servers=[MCPServer(url="https://ex.com/mcp", name="ex")])


# =================================== Vertex ===================================

def test_vertex_herda_gemini_e_sem_api_key():
    from jangada_ai.providers.gemini import GeminiProvider, VertexProvider

    assert issubclass(VertexProvider, GeminiProvider)
    prov = VertexProvider(model="gemini-2.5-flash")
    assert prov.name == "vertex"
    assert prov.env_key is None
    assert prov._resolve_api_key() is None


def test_vertex_build_client_usa_vertexai(monkeypatch):
    pytest.importorskip("google.genai")
    from google import genai

    capturado = {}

    def fake_client(**kw):
        capturado.update(kw)
        return _Obj(aio=_Obj())

    monkeypatch.setattr(genai, "Client", fake_client)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "meu-projeto")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    from jangada_ai.providers.gemini import VertexProvider

    prov = VertexProvider(model="gemini-2.5-flash")
    _ = prov.client
    assert capturado["vertexai"] is True
    assert capturado["project"] == "meu-projeto"
    assert capturado["location"] == "us-central1"
