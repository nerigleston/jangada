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
