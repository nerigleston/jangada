"""Integração (APIs reais): SemanticCache com embeddings de verdade.

Valida que paráfrases da mesma pergunta geram acerto (similaridade alta) e que
uma pergunta não relacionada não acerta — usando o embedder real do provider.
"""
from __future__ import annotations

import pytest

from jangada_ai import SemanticCache
from jangada_ai.message import Completion, Message

from ._live import live_embedder

pytestmark = pytest.mark.integration

EMBED_PROVIDERS = ["openai", "gemini"]


def _scope():
    return ("prov", "model", {"temperature": 0.0})


def _comp():
    return Completion(text="Paris", model="model", provider="prov")


@pytest.mark.parametrize("provider", EMBED_PROVIDERS)
def test_semantic_cache_acerta_parafrase(provider):
    cache = SemanticCache(live_embedder(provider), threshold=0.55)
    msgs = [Message("user", "Qual é a capital da França?")]
    cache.set("complete", msgs, _scope(), _comp())

    # paráfrase semanticamente equivalente -> deve acertar
    parafrase = [Message("user", "Me diga a capital francesa, por favor.")]
    hit = cache.get("complete", parafrase, _scope())
    assert hit is not None and hit.text == "Paris"


@pytest.mark.parametrize("provider", EMBED_PROVIDERS)
def test_semantic_cache_nao_acerta_pergunta_distinta(provider):
    cache = SemanticCache(live_embedder(provider), threshold=0.55)
    cache.set("complete", [Message("user", "Qual é a capital da França?")], _scope(), _comp())

    distinta = [Message("user", "Qual a receita de um bolo de cenoura?")]
    assert cache.get("complete", distinta, _scope()) is None


@pytest.mark.parametrize("provider", EMBED_PROVIDERS)
def test_semantic_cache_respeita_escopo_com_embed_real(provider):
    cache = SemanticCache(live_embedder(provider), threshold=0.55)
    cache.set("complete", [Message("user", "Qual é a capital da França?")], _scope(), _comp())

    outro_escopo = ("prov", "model", {"temperature": 0.9})
    assert cache.get("complete", [Message("user", "Qual é a capital da França?")],
                     outro_escopo) is None
