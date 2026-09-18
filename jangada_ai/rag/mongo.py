"""Vector store em MongoDB. Precisa de `pymongo`.

Busca vetorial via Atlas `$vectorSearch` (exige um índice de vector search no
Atlas); se não houver Atlas, faz fallback para cosseno client-side (varre a
coleção — ok para bases pequenas). Busca de texto via índice `$text`.
"""
from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlparse

from .store import Chunk, VectorStore, cosine

_log = logging.getLogger("jangada_ai.rag")


class MongoVectorStore(VectorStore):
    """Vector store em MongoDB.

    `filter_fields`: chaves de metadata usadas em `filter=` na busca. O Atlas
    `$vectorSearch` só filtra por campos declarados como `type: "filter"` no
    índice — declare-os aqui ANTES do `setup()` (ex.: `filter_fields=["tenant"]`).
    Use `close()` ou `with MongoVectorStore(...) as store:` para fechar o cliente.
    """

    def __init__(
        self,
        uri: str,
        db: str | None = None,
        collection: str = "jangada_chunks",
        *,
        vector_index: str = "vector_index",
        filter_fields: list[str] | tuple[str, ...] = (),
    ) -> None:
        self.uri = uri
        self.db_name = db or (urlparse(uri).path.lstrip("/") or "jangada")
        self.collection_name = collection
        self.vector_index = vector_index
        self.filter_fields = list(filter_fields)
        self._client: Any = None
        self._col: Any = None

    def _collection(self) -> Any:
        if self._col is None:
            try:
                from pymongo import MongoClient
            except ImportError as exc:  # pragma: no cover
                raise ImportError("Instale: pip install 'jangada-ai[rag]' (pymongo)") from exc
            self._client = MongoClient(self.uri)
            self._col = self._client[self.db_name][self.collection_name]
        return self._col

    def close(self) -> None:
        """Fecha o `MongoClient` (reabre sozinho no próximo uso)."""
        if self._client is not None:
            self._client.close()
        self._client = None
        self._col = None

    def __enter__(self) -> "MongoVectorStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @staticmethod
    def _operation_failure() -> type[BaseException]:
        try:
            from pymongo.errors import OperationFailure

            return OperationFailure
        except ImportError:  # pragma: no cover
            return RuntimeError

    def setup(self, dim: int) -> None:
        col = self._collection()
        col.create_index([("content", "text")])  # busca de texto ($text)
        fields: list[dict] = [
            {"type": "vector", "path": "embedding", "numDimensions": dim, "similarity": "cosine"}
        ]
        # $vectorSearch com `filter` exige os campos declarados como "filter" no índice
        fields += [{"type": "filter", "path": f"metadata.{f}"} for f in self.filter_fields]
        try:  # índice de vector search do Atlas (best-effort)
            col.create_search_index({
                "name": self.vector_index,
                "type": "vectorSearch",
                "definition": {"fields": fields},
            })
        except Exception as e:  # pragma: no cover - sem Atlas / já existe
            _log.info("MongoVectorStore: índice de vector search não criado (%s)", e)

    def add(self, chunks: list[Chunk]) -> None:
        col = self._collection()
        docs = [
            {"content": c.content, "embedding": c.embedding, "metadata": c.metadata or {},
             "document_id": c.document_id, "idx": c.index, "hash": c.hash}
            for c in chunks
        ]
        if docs:
            col.insert_many(docs)

    def _doc_to_chunk(self, d: dict) -> Chunk:
        return Chunk(content=d.get("content", ""), metadata=d.get("metadata", {}),
                     document_id=d.get("document_id"), index=d.get("idx", 0),
                     id=str(d.get("_id")), hash=d.get("hash"))

    @staticmethod
    def _meta(filter: dict | None) -> dict:
        return {f"metadata.{key}": val for key, val in (filter or {}).items()}

    def _vector_search(self, embedding, k, filter=None):
        col = self._collection()
        meta = self._meta(filter)
        try:
            stage: dict = {"index": self.vector_index, "path": "embedding",
                           "queryVector": embedding, "numCandidates": k * 10, "limit": k}
            if meta:
                stage["filter"] = meta
            cursor = col.aggregate([
                {"$vectorSearch": stage},
                {"$addFields": {"_score": {"$meta": "vectorSearchScore"}}},
            ])
            return [(self._doc_to_chunk(d), float(d.get("_score", 0.0))) for d in cursor]
        except self._operation_failure() as e:
            # Só erro de OPERAÇÃO (sem Atlas / índice ausente / filtro não declarado)
            # cai no scan; auth/rede sobem normalmente. Scan varre a coleção inteira.
            _log.warning(
                "MongoVectorStore: $vectorSearch indisponível (%s); usando cosseno "
                "client-side (varre a coleção — lento em bases grandes)", e,
            )
            docs = list(col.find({"embedding": {"$exists": True, "$ne": None}, **meta}))
            scored = [(d, cosine(embedding, d["embedding"])) for d in docs]
            scored.sort(key=lambda ds: ds[1], reverse=True)
            return [(self._doc_to_chunk(d), s) for d, s in scored[:k]]

    def _text_search(self, query, k, filter=None):
        col = self._collection()
        q = {"$text": {"$search": query}, **self._meta(filter)}
        cursor = (
            col.find(q, {"score": {"$meta": "textScore"}, "content": 1, "metadata": 1,
                         "document_id": 1, "idx": 1, "hash": 1})
            .sort([("score", {"$meta": "textScore"})])
            .limit(k)
        )
        return [(self._doc_to_chunk(d), float(d.get("score", 0.0))) for d in cursor]
