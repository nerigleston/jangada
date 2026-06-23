"""Vector store em Postgres + pgvector. Só precisa de `psycopg` (v3).

Busca vetorial por distância cosseno (`<=>`) e busca de texto por full-text
(`tsvector`/`plainto_tsquery`). A fusão híbrida (RRF) fica na base.
"""
from __future__ import annotations

import json
from typing import Any

from .store import Chunk, VectorStore


def _vec(embedding: list[float]) -> str:
    return "[" + ",".join(f"{x:.8g}" for x in embedding) + "]"


class PgVectorStore(VectorStore):
    def __init__(self, dsn: str, table: str = "jangada_chunks") -> None:
        self.dsn = dsn
        self.table = table
        self._conn: Any = None

    def _connect(self) -> Any:
        if self._conn is None or getattr(self._conn, "closed", True):
            try:
                import psycopg
            except ImportError as exc:  # pragma: no cover
                raise ImportError("Instale: pip install 'jangada-ai[rag]' (psycopg)") from exc
            self._conn = psycopg.connect(self.dsn, autocommit=True)
        return self._conn

    def setup(self, dim: int) -> None:
        conn = self._connect()
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    id          bigserial PRIMARY KEY,
                    document_id text,
                    idx         int,
                    content     text NOT NULL,
                    embedding   vector({dim}),
                    metadata    jsonb DEFAULT '{{}}'::jsonb,
                    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED
                )
            """)
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_tsv_idx ON {self.table} USING gin (tsv)"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_emb_idx ON {self.table} "
                f"USING hnsw (embedding vector_cosine_ops)"
            )

    def add(self, chunks: list[Chunk]) -> None:
        conn = self._connect()
        with conn.cursor() as cur:
            for c in chunks:
                cur.execute(
                    f"INSERT INTO {self.table} (document_id, idx, content, embedding, metadata) "
                    f"VALUES (%s, %s, %s, %s::vector, %s::jsonb)",
                    (c.document_id, c.index, c.content,
                     _vec(c.embedding) if c.embedding else None,
                     json.dumps(c.metadata or {})),
                )

    def _scored(self, rows) -> list[tuple[Chunk, float]]:
        out = []
        for cid, doc_id, idx, content, metadata, score in rows:
            out.append((Chunk(content=content, metadata=metadata or {}, document_id=doc_id,
                              index=idx or 0, id=str(cid)), float(score)))
        return out

    def _filter_sql(self, filter: dict | None, params: list) -> str:
        if not filter:
            return ""
        params.append(json.dumps(filter))
        return " AND metadata @> %s::jsonb"

    def _vector_search(self, embedding, k, filter=None):
        conn = self._connect()
        params: list = [_vec(embedding)]  # score
        where = self._filter_sql(filter, params).replace(" AND ", " WHERE ", 1)
        params.append(_vec(embedding))  # order
        params.append(k)
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT id, document_id, idx, content, metadata, "
                f"1 - (embedding <=> %s::vector) AS score FROM {self.table}"
                f"{where} ORDER BY embedding <=> %s::vector LIMIT %s",
                params,
            )
            return self._scored(cur.fetchall())

    def _text_search(self, query, k, filter=None):
        conn = self._connect()
        params: list = [query, query]  # %s do ts_rank (score) e do WHERE tsquery
        where = " WHERE tsv @@ plainto_tsquery('simple', %s)"
        extra = self._filter_sql(filter, params)  # " AND metadata @> %s::jsonb"
        params.append(k)
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT id, document_id, idx, content, metadata, "
                f"ts_rank(tsv, plainto_tsquery('simple', %s)) AS score FROM {self.table}"
                f"{where}{extra} ORDER BY score DESC LIMIT %s",
                params,
            )
            return self._scored(cur.fetchall())
