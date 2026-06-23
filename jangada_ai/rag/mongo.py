"""Vector store em MongoDB. Precisa de `pymongo`.

Busca vetorial via Atlas `$vectorSearch` (exige um índice de vector search no
Atlas); se não houver Atlas, faz fallback para cosseno client-side (varre a
coleção — ok para bases pequenas). Busca de texto via índice `$text`.
"""
from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from .store import Chunk, VectorStore, cosine


class MongoVectorStore(VectorStore):
    def __init__(
        self,
        uri: str,
        db: str | None = None,
        collection: str = "jangada_chunks",
        *,
        vector_index: str = "vector_index",
    ) -> None:
        self.uri = uri
        self.db_name = db or (urlparse(uri).path.lstrip("/") or "jangada")
        self.collection_name = collection
        self.vector_index = vector_index
        self._col: Any = None

    def _collection(self) -> Any:
        if self._col is None:
            try:
                from pymongo import MongoClient
            except ImportError as exc:  # pragma: no cover
                raise ImportError("Instale: pip install 'jangada-ai[rag]' (pymongo)") from exc
            self._col = MongoClient(self.uri)[self.db_name][self.collection_name]
        return self._col

    def setup(self, dim: int) -> None:
        col = self._collection()
        col.create_index([("content", "text")])  # busca de texto ($text)
        try:  # índice de vector search do Atlas (best-effort)
            col.create_search_index({
                "name": self.vector_index,
                "type": "vectorSearch",
                "definition": {"fields": [
                    {"type": "vector", "path": "embedding", "numDimensions": dim, "similarity": "cosine"}
                ]},
            })
        except Exception:  # pragma: no cover - sem Atlas / já existe
            pass

    def add(self, chunks: list[Chunk]) -> None:
        col = self._collection()
        docs = [
            {"content": c.content, "embedding": c.embedding, "metadata": c.metadata or {},
             "document_id": c.document_id, "idx": c.index}
            for c in chunks
        ]
        if docs:
            col.insert_many(docs)

    def _doc_to_chunk(self, d: dict) -> Chunk:
        return Chunk(content=d.get("content", ""), metadata=d.get("metadata", {}),
                     document_id=d.get("document_id"), index=d.get("idx", 0), id=str(d.get("_id")))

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
        except Exception:  # fallback: cosseno client-side
            docs = list(col.find({"embedding": {"$exists": True}, **meta}))
            scored = [(d, cosine(embedding, d["embedding"])) for d in docs]
            scored.sort(key=lambda ds: ds[1], reverse=True)
            return [(self._doc_to_chunk(d), s) for d, s in scored[:k]]

    def _text_search(self, query, k, filter=None):
        col = self._collection()
        q = {"$text": {"$search": query}, **self._meta(filter)}
        cursor = (
            col.find(q, {"score": {"$meta": "textScore"}, "content": 1, "metadata": 1,
                         "document_id": 1, "idx": 1})
            .sort([("score", {"$meta": "textScore"})])
            .limit(k)
        )
        return [(self._doc_to_chunk(d), float(d.get("score", 0.0))) for d in cursor]
