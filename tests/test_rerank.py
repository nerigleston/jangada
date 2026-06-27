"""Reranking de RAG: reordena candidatos por relevância (sem deps externas)."""
from __future__ import annotations

from jangada_ai.rag import RAG, Reranker, InMemoryVectorStore
from jangada_ai.rag.store import Chunk, SearchResult


def _results(*pares):
    return [SearchResult(chunk=Chunk(content=c), score=s) for c, s in pares]


def test_reranker_fn_reordena_e_corta():
    # scorer: relevância = comprimento do doc (só p/ teste determinístico)
    rr = Reranker.fn(lambda q, docs: [float(len(d)) for d in docs])
    res = _results(("curto", 0.9), ("documento bem maior", 0.1), ("médio doc", 0.5))
    out = rr.rerank("q", res, top_n=2)
    assert [r.chunk.content for r in out] == ["documento bem maior", "médio doc"]
    assert out[0].score == float(len("documento bem maior"))  # score vira o do reranker


def test_reranker_lista_vazia():
    rr = Reranker.fn(lambda q, docs: [1.0] * len(docs))
    assert rr.rerank("q", []) == []


class _FakeEmbedder:
    def embed(self, texts, *, task=None):
        single = isinstance(texts, str)
        seq = [texts] if single else list(texts)
        vets = [[t.lower().count(v) * 1.0 for v in "aeiou"] for t in seq]
        return vets[0] if single else vets


def test_rag_search_usa_reranker():
    # reranker que prioriza quem contém a palavra "rato"
    rr = Reranker.fn(lambda q, docs: [1.0 if "rato" in d else 0.0 for d in docs])
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), reranker=rr, chunk_size=80, overlap=0)
    rag.add_texts([
        "o gato preto dorme no telhado quente da casa azul",
        "o gato e o rato brincam juntos no quintal verde",
        "o cachorro late alto para o carteiro na rua",
    ])
    out = rag.search("gato", k=1, mode="vector")
    assert len(out) == 1
    assert "rato" in out[0].chunk.content   # reranker trouxe o trecho com 'rato' ao topo


def test_rag_rerank_false_desliga():
    rr = Reranker.fn(lambda q, docs: [0.0 for _ in docs])  # zeraria tudo se usado
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), reranker=rr, chunk_size=80, overlap=0)
    rag.add_texts(["o gato preto", "o rato cinza"])
    out = rag.search("gato", k=2, mode="vector", rerank=False)
    assert len(out) == 2   # passou direto pela busca normal, sem o reranker
