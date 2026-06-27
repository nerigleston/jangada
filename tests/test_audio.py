"""Testes da transcrição de áudio (LLM.transcribe + providers)."""
from __future__ import annotations

import pytest

from jangada_ai import LLM, Audio, AudioPart
from jangada_ai.errors import UnsupportedError
from jangada_ai.message import Completion
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register


class _STTProvider(Provider):
    """Provider fake que suporta transcrição (ecoa as opções recebidas)."""
    name = "stt"

    def _build_client(self): return None
    def _build_async_client(self): return None
    def complete(self, *a, **k): ...
    async def acomplete(self, *a, **k): ...
    def parse(self, *a, **k): ...
    async def aparse(self, *a, **k): ...
    def stream(self, *a, **k): yield ""
    async def astream(self, *a, **k): yield ""

    def transcribe(self, audio: AudioPart, **opts) -> Completion:
        txt = f"texto[{audio.name}|{audio.mime_type}|{opts.get('language', '-')}]"
        return Completion(text=txt, model=self.model, provider=self.name)

    async def atranscribe(self, audio, **opts):
        return self.transcribe(audio, **opts)


@pytest.fixture(autouse=True)
def _register_stt():
    register("stt", lambda: _STTProvider)


# ----------------- coerção do áudio -----------------

def test_transcribe_de_caminho(tmp_path):
    f = tmp_path / "fala.mp3"
    f.write_bytes(b"id3-fake")
    comp = LLM("stt", "whisper-x").transcribe(str(f))
    assert "fala.mp3" in comp.text
    assert "audio/mpeg" in comp.text   # mime inferido pela extensão


def test_transcribe_de_audiopart_e_opcoes():
    audio = Audio.from_bytes(b"\x00\x01", "audio/wav", name="x.wav")
    comp = LLM("stt", "whisper-x").transcribe(audio, language="pt")
    assert "x.wav" in comp.text
    assert "pt" in comp.text


@pytest.mark.asyncio
async def test_atranscribe():
    audio = Audio.from_bytes(b"\x00", "audio/wav", name="a.wav")
    comp = await LLM("stt", "m").atranscribe(audio)
    assert "a.wav" in comp.text


# ----------------- provider sem suporte -----------------

def test_provider_sem_suporte_levanta_unsupported():
    # FakeProvider (conftest) não implementa transcribe -> default da base
    audio = Audio.from_bytes(b"\x00", "audio/wav")
    with pytest.raises(UnsupportedError, match="não suporta transcrição"):
        LLM("fake", "m").transcribe(audio)


def test_bytes_crus_sem_audio_helper_falham():
    # bytes sem mime não podem ser coagidos; exige Audio/AudioPart
    with pytest.raises(Exception):
        LLM("stt", "m").transcribe(b"bytes-sem-mime")


# ----------------- duração -> custo por minuto (adapter OpenAI/Groq) -----------------

class _Resp:
    def __init__(self, text="ok", duration=None, usage=None):
        self.text = text
        if duration is not None:
            self.duration = duration
        if usage is not None:
            self.usage = usage


def _openai_adapter(model="whisper-1"):
    from jangada_ai.providers.openai_compat import OpenAIProvider
    return OpenAIProvider(model=model, api_key="x")


def test_audio_seconds_do_response_verbose_json():
    # response com duration (verbose_json) -> usage['audio_seconds']
    comp = _openai_adapter()._audio_completion(_Resp(duration=120.0))
    assert comp.usage["audio_seconds"] == 120.0
    from jangada_ai.pricing import compute_cost
    assert round(compute_cost("whisper-1", comp.usage), 6) == round(2 * 0.006, 6)


def test_audio_seconds_do_audiopart_quando_response_nao_traz():
    audio = Audio.from_bytes(b"\x00", "audio/mpeg", name="a.mp3", duration=30.0)
    comp = _openai_adapter()._audio_completion(_Resp(), audio)
    assert comp.usage["audio_seconds"] == 30.0


def test_sem_duracao_fica_sem_audio_seconds():
    comp = _openai_adapter()._audio_completion(_Resp())
    assert comp.usage is None or "audio_seconds" not in comp.usage
