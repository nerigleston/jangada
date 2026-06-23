"""Capacidades opcionais reais: embeddings, transcrição e vision.

Embeddings: só OpenAI e Gemini. Transcrição e vision precisam de um arquivo —
defina `LIVE_AUDIO_FILE` / `LIVE_IMAGE_FILE` para habilitá-los (senão, skip).
"""
from __future__ import annotations

import os

import pytest

from ._live import live_embedder, live_llm

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_embed_um_e_lista(provider):
    emb = live_embedder(provider)
    vec = emb.embed("jangada é uma camada fina sobre LLMs")
    assert isinstance(vec, list) and isinstance(vec[0], float)

    vecs = emb.embed(["a", "b", "c"])
    assert len(vecs) == 3 and all(isinstance(v, list) for v in vecs)


@pytest.mark.parametrize("provider", ["openai", "groq", "gemini"])
def test_transcribe(provider):
    caminho = os.environ.get("LIVE_AUDIO_FILE")
    if not caminho:
        pytest.skip("defina LIVE_AUDIO_FILE=/caminho/audio.mp3 para testar transcrição")
    # modelo de STT por env (defaults razoáveis por provider)
    stt_model = os.environ.get(f"{provider.upper()}_STT_MODEL") or {
        "openai": "gpt-4o-transcribe",
        "groq": "whisper-large-v3-turbo",
        "gemini": "gemini-2.5-flash",
    }[provider]
    os.environ[f"{provider.upper()}_MODEL"] = stt_model
    llm = live_llm(provider)
    out = llm.transcribe(caminho)
    assert out.text.strip()


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic", "groq"])
def test_vision(provider):
    caminho = os.environ.get("LIVE_IMAGE_FILE")
    if not caminho:
        pytest.skip("defina LIVE_IMAGE_FILE=/caminho/img.png para testar vision")
    llm = live_llm(provider)
    out = llm.complete("Descreva a imagem em uma frase curta.", images=[caminho])
    assert out.text.strip()
