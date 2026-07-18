"""Vector store: tipos, base com busca híbrida (RRF), store em memória e factory.

A busca híbrida combina o ranking VETORIAL (similaridade do embedding) com o
ranking de TEXTO (full-text/keyword) via **Reciprocal Rank Fusion (RRF)** — cada
adapter só implementa `_vector_search` e `_text_search`; a fusão é comum.

O factory `vector_store(url)` escolhe o adapter pela string de conexão:
- `postgresql://` / `postgres://`  -> pgvector (Postgres)
- `mongodb://` / `mongodb+srv://`  -> MongoDB
- `memory`                          -> store em memória (sem dependências)
"""
from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

Mode = Literal["vector", "text", "hybrid"]

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenização simples para busca lexical: minúsculas, sem pontuação."""
    return [t for t in _PUNCT.sub(" ", text.lower()).split() if t]


@dataclass
class Chunk:
    content: str
    embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    document_id: str | None = None
    index: int = 0
    id: str | None = None
    hash: str | None = None  # hash do conteúdo (indexação incremental)


def content_hash(text: str) -> str:
    """Hash estável do conteúdo de um chunk (para dedup/indexação incremental)."""
    import hashlib

    return hashlib.sha1(text.encode("utf-8")).hexdigest()


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


def cosine(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return num / (na * nb) if na and nb else 0.0


def _rrf(
    vec: list[Chunk], txt: list[Chunk], k: int,
    rrf_k: int = 60, weights: tuple[float, float] = (1.0, 1.0),
) -> list[SearchResult]:
    """Funde dois rankings por Reciprocal Rank Fusion (com pesos por ranking)."""
    scores: dict[int, float] = {}
    ref: dict[int, Chunk] = {}
    for ranking, w in ((vec, weights[0]), (txt, weights[1])):
        for rank, chunk in enumerate(ranking):
            key = id(chunk)
            ref[key] = chunk
            scores[key] = scores.get(key, 0.0) + w / (rrf_k + rank)
    ordenado = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [SearchResult(chunk=ref[key], score=s) for key, s in ordenado[:k]]


# Cada busca devolve (chunk, score) — score é a similaridade real (cosseno/rank),
# para o `min_score` ter significado.
Scored = list[tuple[Chunk, float]]


class VectorStore(ABC):
    """Contrato do vector store. Adapters implementam setup/add + as 2 buscas."""

    @abstractmethod
    def setup(self, dim: int) -> None:
        """Cria tabela/coleção e índices (idempotente)."""

    @abstractmethod
    def add(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def _vector_search(self, embedding: list[float], k: int, filter: dict | None = None) -> Scored: ...

    @abstractmethod
    def _text_search(self, query: str, k: int, filter: dict | None = None) -> Scored: ...

    def search(
        self,
        *,
        embedding: list[float] | None = None,
        query: str | None = None,
        k: int = 5,
        mode: Mode = "hybrid",
        filter: dict | None = None,
        min_score: float | None = None,
        rrf_k: int = 60,
        weights: tuple[float, float] = (1.0, 1.0),
    ) -> list[SearchResult]:
        if mode == "vector":
            if embedding is None:
                raise ValueError("modo 'vector' exige embedding")
            res = [SearchResult(c, s) for c, s in self._vector_search(embedding, k, filter)]
        elif mode == "text":
            if not query:
                raise ValueError("modo 'text' exige query")
            res = [SearchResult(c, s) for c, s in self._text_search(query, k, filter)]
        else:  # híbrido
            if embedding is None or not query:
                raise ValueError("modo 'hybrid' exige embedding e query")
            vec = self._vector_search(embedding, k * 2, filter)
            txt = self._text_search(query, k * 2, filter)
            res = _rrf([c for c, _ in vec], [c for c, _ in txt], k, rrf_k, weights)
        if min_score is not None:
            res = [r for r in res if r.score >= min_score]
        return res[:k]

    @staticmethod
    def _matches(chunk: Chunk, filter: dict | None) -> bool:
        return all(chunk.metadata.get(key) == val for key, val in (filter or {}).items())

    # ----- indexação incremental (opt-in; nem todo store suporta) -----
    def existing_hashes(self, document_id: str) -> set[str]:
        """Hashes já indexados deste documento. Use para `RAG.sync_*`."""
        raise NotImplementedError(
            f"{type(self).__name__} ainda não suporta indexação incremental"
        )

    def delete_missing(self, document_id: str, keep_hashes: set[str]) -> int:
        """Remove os chunks do documento cujo hash NÃO está em `keep_hashes`."""
        raise NotImplementedError(
            f"{type(self).__name__} ainda não suporta indexação incremental"
        )

    def update_existing(self, chunks: list[Chunk]) -> None:
        """Atualiza campos mutáveis de chunks preservados, sem reembeddar."""

    def sync_chunks(
        self,
        document_id: str,
        chunks: list[Chunk],
        embed: Callable[[list[Chunk]], None],
    ) -> dict[str, int]:
        """Sincronização incremental genérica; stores podem torná-la atômica."""
        novos_hashes = {c.hash for c in chunks if c.hash}
        existentes = self.existing_hashes(document_id)
        a_inserir = [c for c in chunks if c.hash not in existentes]
        if a_inserir:
            embed(a_inserir)
            self.add(a_inserir)
        self.update_existing(chunks)
        removidos = self.delete_missing(document_id, novos_hashes)
        return {
            "added": len(a_inserir),
            "removed": removidos,
            "unchanged": len(chunks) - len(a_inserir),
        }


class InMemoryVectorStore(VectorStore):
    """Store em memória (sem dependências). Busca lexical com **BM25**
    (`rank_bm25`, se instalado — `jangada-ai[rag]`) ou contagem de termos como
    fallback. Bom para testes e bases pequenas/médias."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def setup(self, dim: int) -> None:  # nada a criar
        pass

    def add(self, chunks: list[Chunk]) -> None:
        self._chunks.extend(chunks)

    def existing_hashes(self, document_id: str) -> set[str]:
        return {c.hash for c in self._chunks if c.document_id == document_id and c.hash}

    def delete_missing(self, document_id: str, keep_hashes: set[str]) -> int:
        antes = len(self._chunks)
        self._chunks = [
            c
            for c in self._chunks
            if c.document_id != document_id or (c.hash in keep_hashes)
        ]
        return antes - len(self._chunks)

    def update_existing(self, chunks: list[Chunk]) -> None:
        novos = {(c.document_id, c.hash): c for c in chunks if c.hash}
        for atual in self._chunks:
            novo = novos.get((atual.document_id, atual.hash))
            if novo is not None:
                atual.content = novo.content
                atual.metadata = dict(novo.metadata)
                atual.index = novo.index

    def _vector_search(self, embedding, k, filter=None):
        com_vetor = [
            (c, cosine(embedding, c.embedding))
            for c in self._chunks if c.embedding and self._matches(c, filter)
        ]
        com_vetor.sort(key=lambda cs: cs[1], reverse=True)
        return com_vetor[:k]

    def _text_search(self, query, k, filter=None):
        cand = [c for c in self._chunks if self._matches(c, filter)]
        if not cand:
            return []
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            return self._text_search_naive(cand, query, k)
        bm25 = BM25Okapi([tokenize(c.content) for c in cand])
        scores = bm25.get_scores(tokenize(query))
        ranked = sorted(zip(cand, scores), key=lambda cs: cs[1], reverse=True)
        return [(c, float(s)) for c, s in ranked[:k] if s > 0]

    @staticmethod
    def _text_search_naive(cand: list[Chunk], query: str, k: int) -> Scored:
        termos = tokenize(query)
        marcados = [(c, float(sum(tokenize(c.content).count(t) for t in termos))) for c in cand]
        marcados = [(c, s) for c, s in marcados if s > 0]
        marcados.sort(key=lambda cs: cs[1], reverse=True)
        return marcados[:k]


def vector_store(url: str | None = None, **kwargs: Any) -> VectorStore:
    """Cria o vector store a partir da STRING DE CONEXÃO (detecta pelo esquema).

    - postgresql:// | postgres://  -> PgVectorStore
    - mongodb:// | mongodb+srv://  -> MongoVectorStore
    - "memory" | None              -> InMemoryVectorStore
    """
    if not url or url == "memory":
        return InMemoryVectorStore()
    if url.startswith(("postgresql://", "postgres://")):
        from .pgvector import PgVectorStore

        return PgVectorStore(url, **kwargs)
    if url.startswith(("mongodb://", "mongodb+srv://")):
        from .mongo import MongoVectorStore

        return MongoVectorStore(url, **kwargs)
    raise ValueError(f"String de conexão não reconhecida para vector store: {url!r}")
