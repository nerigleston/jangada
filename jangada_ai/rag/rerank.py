"""Reranking: reordena os trechos recuperados por relevância à pergunta.

O retriever (vetorial/híbrido) é bom em *recall* (trazer candidatos), mas a ordem
nem sempre é a melhor. O reranker — um modelo treinado para "este trecho responde
a esta pergunta?" — reordena e fica com os melhores. É o maior salto de qualidade
de RAG por esforço.

    from jangada_ai.rag import RAG, Reranker, vector_store

    rag = RAG(emb, vector_store("memory"), chat=chat,
              reranker=Reranker.cohere())     # busca mais e reordena

Construtores:
- `Reranker.cohere(model=...)` / `Reranker.voyage(model=...)` — APIs dedicadas
  (lazy import; extra `jangada-ai[rerank]`).
- `Reranker.fn(func)` — qualquer scorer `(query, [docs]) -> [scores]` (ex.: um
  cross-encoder local ou um LLM seu).
"""
from __future__ import annotations

import os
from typing import Any, Callable

from .store import SearchResult

Scorer = Callable[[str, list[str]], list[float]]


class Reranker:
    """Reordena `SearchResult`s por relevância. Use os construtores abaixo."""

    def __init__(self, scorer: Scorer) -> None:
        self._scorer = scorer

    def rerank(
        self, query: str, results: list[SearchResult], *, top_n: int | None = None
    ) -> list[SearchResult]:
        """Pontua cada trecho com o scorer, reordena (desc) e corta em `top_n`.
        O `score` de cada resultado passa a ser o do reranker."""
        if not results:
            return results
        scores = self._scorer(query, [r.chunk.content for r in results])
        ordenados = sorted(zip(results, scores), key=lambda t: t[1], reverse=True)
        out: list[SearchResult] = []
        for r, s in ordenados:
            r.score = float(s)
            out.append(r)
        return out[:top_n] if top_n else out

    # ----- construtores -----

    @classmethod
    def fn(cls, func: Scorer) -> "Reranker":
        """Scorer customizado: `func(query, [docs]) -> [scores]` (maior = melhor)."""
        return cls(func)

    @classmethod
    def cohere(cls, model: str = "rerank-v3.5", *, api_key: str | None = None) -> "Reranker":
        """Cohere Rerank. Requer `cohere` (extra `[rerank]`) e COHERE_API_KEY."""

        def scorer(query: str, docs: list[str]) -> list[float]:
            try:
                import cohere  # lazy
            except ImportError as exc:
                raise ImportError('Instale: pip install "jangada-ai[rerank]" (cohere)') from exc

            key = api_key or os.getenv("COHERE_API_KEY")
            client = cohere.ClientV2(key) if hasattr(cohere, "ClientV2") else cohere.Client(key)
            resp = client.rerank(model=model, query=query, documents=docs)
            scores = [0.0] * len(docs)
            for r in resp.results:
                scores[r.index] = float(r.relevance_score)
            return scores

        return cls(scorer)

    @classmethod
    def voyage(cls, model: str = "rerank-2.5", *, api_key: str | None = None) -> "Reranker":
        """Voyage Rerank. Requer `voyageai` (extra `[rerank]`) e VOYAGE_API_KEY."""

        def scorer(query: str, docs: list[str]) -> list[float]:
            try:
                import voyageai  # lazy
            except ImportError as exc:
                raise ImportError('Instale: pip install "jangada-ai[rerank]" (voyageai)') from exc

            client = voyageai.Client(api_key=api_key or os.getenv("VOYAGE_API_KEY"))
            resp = client.rerank(query, docs, model=model)
            scores = [0.0] * len(docs)
            for r in resp.results:
                scores[r.index] = float(r.relevance_score)
            return scores

        return cls(scorer)
