"""Capacidades opcionais reais: embeddings, transcrição e vision.

Embeddings: só OpenAI e Gemini. Transcrição e vision precisam de um arquivo —
defina `LIVE_AUDIO_FILE` / `LIVE_IMAGE_FILE` para habilitá-los (senão, skip).
"""
from __future__ import annotations

import os

import pytest

from ._live import live_embedder, live_llm, live_stt

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("provider", ["openai", "gemini", "mistral"])
def test_embed_um_e_lista(provider):
    emb = live_embedder(provider)
    vec = emb.embed("jangada é uma camada fina sobre LLMs")
    assert isinstance(vec, list) and isinstance(vec[0], float)

    vecs = emb.embed(["a", "b", "c"])
    assert len(vecs) == 3 and all(isinstance(v, list) for v in vecs)


@pytest.mark.parametrize("provider", ["openai", "groq", "gemini", "mistral"])
def test_transcribe(provider):
    caminho = os.environ.get("LIVE_AUDIO_FILE")
    if not caminho:
        pytest.skip("defina LIVE_AUDIO_FILE=/caminho/audio.mp3 para testar transcrição")
    llm = live_stt(provider)
    out = llm.transcribe(caminho)
    assert out.text.strip()


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic", "groq", "mistral"])
def test_vision(provider):
    caminho = os.environ.get("LIVE_IMAGE_FILE")
    if not caminho:
        pytest.skip("defina LIVE_IMAGE_FILE=/caminho/img.png para testar vision")
    llm = live_llm(provider)
    out = llm.complete("Descreva a imagem em uma frase curta.", images=[caminho])
    assert out.text.strip()
