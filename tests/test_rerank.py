"""Reranking de RAG: reordena candidatos por relevância (sem deps externas)."""
from __future__ import annotations

import sys
import types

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


class _FakeRerankResp:
    def __init__(self, n):
        Res = types.SimpleNamespace
        self.results = [Res(index=i, relevance_score=1.0 / (i + 1)) for i in range(n)]


def _fake_module(name, capture, *, client_attr, rerank_is_method):
    """Cria um módulo SDK falso que captura o `model` passado ao rerank."""
    mod = types.ModuleType(name)

    class _Client:
        def __init__(self, *a, **k):
            pass

        def rerank(self, *a, **k):
            capture["model"] = k.get("model")
            docs = k.get("documents") or (a[1] if len(a) > 1 else [])
            return _FakeRerankResp(len(docs))

    setattr(mod, client_attr, _Client)
    return mod


def test_voyage_default_model_atual(monkeypatch):
    """O default do Voyage acompanha o modelo atual recomendado (rerank-2.5)."""
    capture: dict = {}
    monkeypatch.setitem(
        sys.modules, "voyageai", _fake_module("voyageai", capture, client_attr="Client", rerank_is_method=True)
    )
    monkeypatch.setenv("VOYAGE_API_KEY", "x")
    Reranker.voyage().rerank("q", _results(("a", 0.1), ("b", 0.2)))
    assert capture["model"] == "rerank-2.5"


def test_cohere_default_model_atual(monkeypatch):
    """O default do Cohere é o `rerank-v3.5` (estável; v4.0 fica opcional)."""
    capture: dict = {}
    monkeypatch.setitem(
        sys.modules, "cohere", _fake_module("cohere", capture, client_attr="ClientV2", rerank_is_method=True)
    )
    monkeypatch.setenv("COHERE_API_KEY", "x")
    Reranker.cohere().rerank("q", _results(("a", 0.1), ("b", 0.2)))
    assert capture["model"] == "rerank-v3.5"


def test_rag_rerank_false_desliga():
    rr = Reranker.fn(lambda q, docs: [0.0 for _ in docs])  # zeraria tudo se usado
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), reranker=rr, chunk_size=80, overlap=0)
    rag.add_texts(["o gato preto", "o rato cinza"])
    out = rag.search("gato", k=2, mode="vector", rerank=False)
    assert len(out) == 2   # passou direto pela busca normal, sem o reranker
