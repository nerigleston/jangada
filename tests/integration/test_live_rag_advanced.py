"""RAG avançado com APIs reais: semantic chunking, reranking, multi-query,
parent-document, contextual compression e indexação incremental.

Embedder/chat: OpenAI (precisa de OPENAI_API_KEY). Reranking via Cohere/Voyage só
roda com COHERE_API_KEY / VOYAGE_API_KEY (senão, pula). Veja CLAUDE.md.
"""
from __future__ import annotations

import os

import pytest

from jangada_ai.rag import RAG, InMemoryVectorStore, Reranker, semantic_chunker

from ._live import live_embedder, live_llm

pytestmark = pytest.mark.integration

DOCS = [
    "Backup incremental copia apenas o que mudou desde o último backup completo, "
    "economizando espaço e tempo. É indicado para bases grandes que mudam pouco.",
    "Backup completo copia todos os dados toda vez. É mais lento e ocupa mais espaço, "
    "mas a restauração é direta, sem depender de uma cadeia de incrementais.",
    "Para restaurar um backup incremental, você precisa do último completo mais todos "
    "os incrementais na ordem. Teste a restauração periodicamente.",
    "O gato preto dorme tranquilo no telhado quente durante a tarde de verão.",
]


def _rag(**kw):
    return RAG(live_embedder("openai"), InMemoryVectorStore(),
              chat=live_llm("openai"), chunk_size=200, overlap=20, **kw)


def test_semantic_chunking_real():
    emb = live_embedder("openai")
    rag = RAG(emb, InMemoryVectorStore(), chunker=semantic_chunker(emb, max_chars=300))
    n = rag.add_texts([" ".join(DOCS)])
    assert n >= 2  # quebrou por assunto


def test_reranker_fn_real_retrieval():
    rag = _rag(reranker=Reranker.fn(
        lambda q, docs: [1.0 if "incremental" in d.lower() else 0.0 for d in docs]
    ))
    rag.add_texts(DOCS)
    out = rag.search("o que é backup incremental?", k=2, mode="hybrid")
    assert out and "incremental" in out[0].chunk.content.lower()


def test_multi_query_real():
    rag = _rag()
    rag.add_texts(DOCS)
    out = rag.search("como economizar espaço no backup?", k=3, mode="hybrid",
                     strategy="multi_query", n_queries=3)
    assert out
    assert any("incremental" in r.chunk.content.lower() for r in out)


def test_parent_document_real():
    rag = _rag()
    rag.add_texts([" ".join(DOCS)], document_id="kb", parent_chunk_size=400)
    out = rag.search("backup incremental", k=2, mode="vector", strategy="parent_document")
    assert out and len(out[0].chunk.content) > 50  # devolveu o trecho-pai


def test_compress_real():
    rag = _rag()
    rag.add_texts(DOCS)
    out = rag.search("o que é backup incremental?", k=3, mode="hybrid", compress=True)
    assert out  # algum trecho sobreviveu à compressão


def test_incremental_real():
    emb = live_embedder("openai")
    rag = RAG(emb, InMemoryVectorStore(), chunk_size=1000)
    r1 = rag.sync_texts(["parágrafo A sobre backup", "parágrafo B sobre restore"], document_id="kb")
    assert r1["added"] == 2
    r2 = rag.sync_texts(["parágrafo A sobre backup", "parágrafo B alterado", "C novo"], document_id="kb")
    assert r2["added"] == 2 and r2["removed"] == 1 and r2["unchanged"] == 1


def test_ask_com_reranker_e_multi_query_real():
    rag = _rag(reranker=Reranker.fn(lambda q, docs: [float(len(d)) for d in docs]))
    rag.add_texts(DOCS)
    ans = rag.ask("como funciona o backup incremental?", k=3, strategy="multi_query")
    assert ans.text and ans.sources


@pytest.mark.skipif(not os.getenv("COHERE_API_KEY"), reason="defina COHERE_API_KEY")
def test_reranker_cohere_real():
    rag = _rag(reranker=Reranker.cohere())
    rag.add_texts(DOCS)
    out = rag.search("o que é backup incremental?", k=2, mode="hybrid")
    assert out and "incremental" in out[0].chunk.content.lower()


@pytest.mark.skipif(not os.getenv("VOYAGE_API_KEY"), reason="defina VOYAGE_API_KEY")
def test_reranker_voyage_real():
    rag = _rag(reranker=Reranker.voyage())
    rag.add_texts(DOCS)
    out = rag.search("o que é backup incremental?", k=2, mode="hybrid")
    assert out and "incremental" in out[0].chunk.content.lower()
