"""Testes do provider Mistral (SDK oficial ``mistralai``) com cliente nativo
FALSO — sem rede e sem exigir o SDK real.

O cliente fake imita a superfície usada: ``chat.complete``/``complete_async``,
``chat.parse``/``parse_async``, ``chat.stream``/``stream_async`` (eventos com
``.data.choices[0].delta.content``) e ``embeddings.create``/``create_async``.
"""
from __future__ import annotations

import json

import pytest
from pydantic import BaseModel

from jangada_ai.errors import UnsupportedError
from jangada_ai.message import Image, Message, TextPart
from jangada_ai.providers.mistral import MistralProvider
from jangada_ai.providers.registry import get_provider
from jangada_ai.tools import to_tool


class P(BaseModel):
    nome: str


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


MSGS = [Message("system", "seja breve"), Message("user", "oi")]


def _resp(content="olá", *, tool_calls=None, parsed=None, finish="stop"):
    msg = _Obj(content=content, tool_calls=tool_calls, parsed=parsed)
    u = _Obj(prompt_tokens=10, completion_tokens=4)
    return _Obj(choices=[_Obj(message=msg, finish_reason=finish)], usage=u)


def _events(*chunks):
    return [_Obj(data=_Obj(choices=[_Obj(delta=_Obj(content=c))])) for c in chunks]


class _Chat:
    def __init__(self, resp=None, *, events=None):
        self.resp, self.events, self.calls = resp, events, []

    def _ret(self, kw):
        self.calls.append(kw)
        if isinstance(self.resp, Exception):
            raise self.resp
        return self.resp

    def complete(self, **kw):
        return self._ret(kw)

    async def complete_async(self, **kw):
        return self._ret(kw)

    def parse(self, **kw):
        return self._ret(kw)

    async def parse_async(self, **kw):
        return self._ret(kw)

    def stream(self, **kw):
        self.calls.append(kw)
        return iter(self.events or [])

    async def stream_async(self, **kw):
        self.calls.append(kw)

        async def _gen():
            for e in self.events or []:
                yield e

        return _gen()


class _OCR:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def process(self, **kw):
        self.calls.append(kw)
        return self.resp

    async def process_async(self, **kw):
        self.calls.append(kw)
        return self.resp


class _Transcriptions:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def complete(self, **kw):
        self.calls.append(kw)
        return self.resp

    async def complete_async(self, **kw):
        self.calls.append(kw)
        return self.resp


def _client(resp=None, *, events=None, embed=None, ocr=None, transcript=None):
    chat = _Chat(resp, events=events)
    emb = _Obj(
        create=lambda **kw: _Obj(data=[_Obj(embedding=v) for v in (embed or [])]),
    )

    async def _create_async(**kw):
        return _Obj(data=[_Obj(embedding=v) for v in (embed or [])])

    emb.create_async = _create_async
    ocr_ep = _OCR(ocr)
    audio = _Obj(transcriptions=_Transcriptions(transcript))
    return _Obj(chat=chat, embeddings=emb, ocr=ocr_ep, audio=audio), chat


def _ocr_resp():
    img = _Obj(id="img-0", top_left_x=1, top_left_y=2, bottom_right_x=3,
               bottom_right_y=4, image_base64="QUJD")
    dim = _Obj(dpi=200, height=2200, width=1700)
    page = _Obj(index=0, markdown="# Título\nconteúdo", images=[img], dimensions=dim)
    return _Obj(pages=[page], usage_info=_Obj(pages_processed=1))


# ============================ identidade / registry ============================

def test_registry_e_identidade():
    assert get_provider("mistral") is MistralProvider
    assert get_provider("MISTRAL") is MistralProvider
    prov = MistralProvider(model="mistral-large-latest")
    assert prov.name == "mistral"
    assert prov.env_key == "MISTRAL_API_KEY"


def test_aparece_em_available():
    from jangada_ai import available_providers

    assert "mistral" in available_providers()


# ================================ complete ================================

def test_complete_traduz_e_usage():
    prov = MistralProvider(model="mistral-large-latest")
    prov._client, chat = _client(_resp("resposta"))
    comp = prov.complete(MSGS, temperature=0.3, max_tokens=128, seed=7, top_k=9)
    assert comp.text == "resposta" and comp.provider == "mistral"
    assert comp.usage == {"input_tokens": 10, "output_tokens": 4}
    kw = chat.calls[-1]
    assert kw["model"] == "mistral-large-latest"
    assert kw["temperature"] == 0.3 and kw["max_tokens"] == 128
    assert kw["random_seed"] == 7   # seed -> random_seed
    assert "top_k" not in kw        # Mistral não tem top_k
    assert kw["messages"][0] == {"role": "system", "content": "seja breve"}


async def test_acomplete():
    prov = MistralProvider(model="mistral-small-latest")
    prov._client, _ = _client(_resp("async ok"))
    comp = await prov.acomplete(MSGS)
    assert comp.text == "async ok"


def test_vision_vira_image_url():
    prov = MistralProvider(model="mistral-medium-latest")
    prov._client, chat = _client(_resp("x"))
    img = Image.from_bytes(b"abc", "image/jpeg")
    prov.complete([Message("user", [TextPart("veja"), img])])
    parts = chat.calls[-1]["messages"][-1]["content"]
    assert parts[0] == {"type": "text", "text": "veja"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"].startswith("data:image/jpeg;base64,")


# ================================ tools ================================

def test_tool_calls_mapeados():
    tc = _Obj(id="abc", function=_Obj(name="clima", arguments='{"cidade": "SP"}'))
    prov = MistralProvider(model="mistral-large-latest")
    prov._client, chat = _client(_resp("", tool_calls=[tc], finish="tool_calls"))

    def clima(cidade: str) -> str:
        """Clima."""
        return "sol"

    comp = prov.complete(MSGS, tools=[to_tool(clima)], tool_choice="auto")
    assert comp.tool_calls[0].name == "clima"
    assert comp.tool_calls[0].args == {"cidade": "SP"}
    assert comp.tool_calls[0].id == "abc"
    kw = chat.calls[-1]
    assert kw["tools"][0]["function"]["name"] == "clima"
    assert kw["tool_choice"] == "auto"


def test_tool_choice_nome_vira_funcao_forcada():
    prov = MistralProvider(model="mistral-large-latest")
    prov._client, chat = _client(_resp("x"))

    def clima(cidade: str) -> str:
        """Clima."""
        return "sol"

    prov.complete(MSGS, tools=[to_tool(clima)], tool_choice="clima")
    assert chat.calls[-1]["tool_choice"] == {"type": "function", "function": {"name": "clima"}}


# ================================ structured ================================

def test_parse_usa_helper_nativo():
    prov = MistralProvider(model="mistral-large-latest")
    prov._client, chat = _client(_resp("{}", parsed=P(nome="Ana")))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Ana")
    assert chat.calls[-1]["response_format"] is P


async def test_aparse():
    prov = MistralProvider(model="mistral-large-latest")
    prov._client, _ = _client(_resp("{}", parsed=P(nome="Bia")))
    comp = await prov.aparse(MSGS, P)
    assert comp.parsed == P(nome="Bia")


def test_parse_trunca_levanta():
    from jangada_ai.errors import TruncatedError

    prov = MistralProvider(model="mistral-large-latest")
    prov._client, _ = _client(_resp("{", parsed=None, finish="length"))
    with pytest.raises(TruncatedError):
        prov.parse(MSGS, P)


# ================================ streaming ================================

def test_stream():
    prov = MistralProvider(model="mistral-small-latest")
    prov._client, _ = _client(events=_events("a", "b", None, "c"))
    assert list(prov.stream(MSGS)) == ["a", "b", "c"]


async def test_astream():
    prov = MistralProvider(model="mistral-small-latest")
    prov._client, _ = _client(events=_events("x", "y"))
    out = [chunk async for chunk in prov.astream(MSGS)]
    assert out == ["x", "y"]


# ================================ embeddings ================================

def test_embed():
    prov = MistralProvider(model="mistral-embed")
    prov._client, _ = _client(embed=[[0.1, 0.2], [0.3, 0.4]])
    out = prov.embed(["a", "b"])
    assert out == [[0.1, 0.2], [0.3, 0.4]]


async def test_aembed():
    prov = MistralProvider(model="mistral-embed")
    prov._client, _ = _client(embed=[[1.0]])
    assert await prov.aembed(["a"]) == [[1.0]]


# ================================ MCP / erros ================================

def test_mcp_server_side_nao_suportado():
    from jangada_ai.mcp import MCPServer

    prov = MistralProvider(model="mistral-large-latest")
    prov._client, _ = _client(_resp("x"))
    with pytest.raises(UnsupportedError):
        prov.complete(MSGS, mcp_servers=[MCPServer(url="https://ex.com/mcp", name="ex")])


def test_erro_normalizado():
    from jangada_ai.errors import LLMError

    prov = MistralProvider(model="mistral-large-latest")
    prov._client, _ = _client(RuntimeError("boom"))
    with pytest.raises(LLMError):
        prov.complete(MSGS)


# ================================ OCR ================================

def test_ocr_url_e_resultado():
    prov = MistralProvider(model="mistral-ocr-latest")
    prov._client, _ = _client(ocr=_ocr_resp())
    res = prov.ocr("https://ex.com/doc.pdf", include_images=True)
    assert res.provider == "mistral"
    assert res.text == "# Título\nconteúdo"
    assert res.usage == {"pages": 1}
    p = res.pages[0]
    assert p.index == 0 and p.markdown.startswith("# Título")
    assert p.dimensions == {"dpi": 200, "height": 2200, "width": 1700}
    img = p.images[0]
    assert (img.top_left_x, img.bottom_right_y) == (1, 4)
    assert img.base64 == "QUJD"
    kw = prov._client.ocr.calls[-1]
    assert kw["document"] == {"type": "document_url", "document_url": "https://ex.com/doc.pdf"}
    assert kw["include_image_base64"] is True


def test_ocr_bytes_vira_base64_document():
    prov = MistralProvider(model="mistral-ocr-latest")
    prov._client, _ = _client(ocr=_ocr_resp())
    prov.ocr(b"%PDF-1.4 fake", pages=[0, 1])
    kw = prov._client.ocr.calls[-1]
    assert kw["document"]["type"] == "document_url"
    assert kw["document"]["document_url"].startswith("data:application/pdf;base64,")
    assert kw["pages"] == [0, 1]


def test_ocr_imagepart_vira_image_url():
    prov = MistralProvider(model="mistral-ocr-latest")
    prov._client, _ = _client(ocr=_ocr_resp())
    prov.ocr(Image.from_bytes(b"abc", "image/png"))
    doc = prov._client.ocr.calls[-1]["document"]
    assert doc["type"] == "image_url"
    assert doc["image_url"].startswith("data:image/png;base64,")


async def test_aocr():
    prov = MistralProvider(model="mistral-ocr-latest")
    prov._client, _ = _client(ocr=_ocr_resp())
    res = await prov.aocr("https://ex.com/doc.pdf")
    assert res.pages[0].markdown.startswith("# Título")


def test_ocr_via_llm_e_provider_sem_ocr_levanta():
    from jangada_ai.errors import UnsupportedError as UE
    from jangada_ai.providers.openai_compat import OpenAIProvider

    prov = OpenAIProvider(model="gpt-4o")
    with pytest.raises(UE):
        prov.ocr("https://ex.com/doc.pdf")


# ================================ transcrição ================================

def test_transcribe():
    from jangada_ai.message import Audio

    prov = MistralProvider(model="voxtral-mini-latest")
    prov._client, _ = _client(transcript=_Obj(text="olá mundo", usage=_Obj(audio_seconds=12.0)))
    comp = prov.transcribe(Audio.from_bytes(b"\x00\x01", "audio/mp3", name="a.mp3"))
    assert comp.text == "olá mundo"
    assert comp.usage == {"audio_seconds": 12.0}
    kw = prov._client.audio.transcriptions.calls[-1]
    assert kw["model"] == "voxtral-mini-latest"
    assert kw["file"]["file_name"] == "a.mp3"


async def test_atranscribe():
    from jangada_ai.message import Audio

    prov = MistralProvider(model="voxtral-mini-latest")
    prov._client, _ = _client(transcript=_Obj(text="async áudio"))
    comp = await prov.atranscribe(Audio.from_bytes(b"\x00", "audio/wav", name="b.wav"))
    assert comp.text == "async áudio"


def test_historico_tool_result_vira_msg_role_tool():
    from jangada_ai.message import ToolCallPart, ToolResultPart

    prov = MistralProvider(model="mistral-large-latest")
    prov._client, chat = _client(_resp("ok"))
    msgs = [
        Message("user", "qual o clima?"),
        Message("assistant", [ToolCallPart(id="c1", name="clima", args={"cidade": "SP"})]),
        Message("tool", [ToolResultPart(tool_call_id="c1", content="sol")]),
    ]
    prov.complete(msgs)
    enviados = chat.calls[-1]["messages"]
    assert enviados[1]["tool_calls"][0]["id"] == "c1"
    assert json.loads(enviados[1]["tool_calls"][0]["function"]["arguments"]) == {"cidade": "SP"}
    assert enviados[2] == {"role": "tool", "tool_call_id": "c1", "content": "sol"}
