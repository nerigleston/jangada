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

import asyncio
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
        if len(scores) != len(results):
            raise ValueError(
                f"o reranker devolveu {len(scores)} scores para {len(results)} trechos"
            )
        ordenados = sorted(zip(results, scores), key=lambda t: t[1], reverse=True)
        # resultados NOVOS (não muta os SearchResult recebidos)
        out = [SearchResult(chunk=r.chunk, score=float(s)) for r, s in ordenados]
        return out[:top_n] if top_n else out

    async def arerank(
        self, query: str, results: list[SearchResult], *, top_n: int | None = None
    ) -> list[SearchResult]:
        """Versão async de `rerank` (o scorer — SDK síncrono — roda em thread)."""
        return await asyncio.to_thread(self.rerank, query, results, top_n=top_n)

    # ----- construtores -----

    @classmethod
    def fn(cls, func: Scorer) -> "Reranker":
        """Scorer customizado: `func(query, [docs]) -> [scores]` (maior = melhor)."""
        return cls(func)

    @classmethod
    def cohere(cls, model: str = "rerank-v3.5", *, api_key: str | None = None) -> "Reranker":
        """Cohere Rerank. Requer `cohere` (extra `[rerank]`) e COHERE_API_KEY.
        Padrão `rerank-v3.5` (estável); a família nova é opt-in:
        `model="rerank-v4.0-pro"` (qualidade) ou `"rerank-v4.0-fast"` (latência)."""
        cache: dict[str, Any] = {}

        def scorer(query: str, docs: list[str]) -> list[float]:
            if "client" not in cache:  # 1 cliente por Reranker (reusa conexão)
                try:
                    import cohere  # lazy
                except ImportError as exc:
                    raise ImportError('Instale: pip install "jangada-ai[rerank]" (cohere)') from exc
                key = api_key or os.getenv("COHERE_API_KEY")
                cache["client"] = (
                    cohere.ClientV2(key) if hasattr(cohere, "ClientV2") else cohere.Client(key)
                )
            try:
                resp = cache["client"].rerank(model=model, query=query, documents=docs)
            except Exception as e:
                raise _classify(e, "cohere") from e
            scores = [0.0] * len(docs)
            for r in resp.results:
                scores[r.index] = float(r.relevance_score)
            return scores

        return cls(scorer)

    @classmethod
    def voyage(cls, model: str = "rerank-2.5", *, api_key: str | None = None) -> "Reranker":
        """Voyage Rerank. Requer `voyageai` (extra `[rerank]`) e VOYAGE_API_KEY."""

        cache: dict[str, Any] = {}

        def scorer(query: str, docs: list[str]) -> list[float]:
            if "client" not in cache:
                try:
                    import voyageai  # lazy
                except ImportError as exc:
                    raise ImportError('Instale: pip install "jangada-ai[rerank]" (voyageai)') from exc
                cache["client"] = voyageai.Client(api_key=api_key or os.getenv("VOYAGE_API_KEY"))
            try:
                resp = cache["client"].rerank(query, docs, model=model)
            except Exception as e:
                raise _classify(e, "voyage") from e
            scores = [0.0] * len(docs)
            for r in resp.results:
                scores[r.index] = float(r.relevance_score)
            return scores

        return cls(scorer)


def _classify(e: Exception, provider: str) -> Exception:
    """Traduz o erro nativo do SDK de rerank para o `LLMError` normalizado."""
    from ..errors import classify

    return classify(e, provider)
