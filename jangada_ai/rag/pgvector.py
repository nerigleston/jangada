"""Vector store em Postgres + pgvector. Só precisa de `psycopg` (v3).

Busca vetorial por distância cosseno (`<=>`) e busca de texto por full-text
(`tsvector`/`plainto_tsquery`). A fusão híbrida (RRF) fica na base.
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Callable

from .store import Chunk, VectorStore, content_hash


def _vec(embedding: list[float]) -> str:
    return "[" + ",".join(f"{x:.8g}" for x in embedding) + "]"


class PgVectorStore(VectorStore):
    """Vector store em Postgres (pgvector) + full-text search.

    `text_config` é a configuração de busca textual do Postgres (regconfig) usada
    no `tsvector`/`tsquery`. O padrão `'simple'` não faz stemming nem remove
    stopwords; para conteúdo em português use `text_config="portuguese"` (stemming
    PT + stopwords), o que melhora a parte lexical da busca híbrida. A config é
    fixada na **criação** da tabela (a coluna `tsv` é GENERATED), então defina-a
    antes do primeiro `setup`; mudar depois exige recriar a coluna.
    """

    def __init__(self, dsn: str, table: str = "jangada_chunks", *,
                 text_config: str = "simple") -> None:
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", text_config):
            raise ValueError(f"text_config inválido (regconfig do Postgres): {text_config!r}")
        self.dsn = dsn
        self.table = table
        self.text_config = text_config
        self._conn: Any = None
        self._incremental_ready = False
        self._sync_lock = threading.RLock()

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
                    hash        text,
                    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('{self.text_config}', content)) STORED
                )
            """)
            self._migrate_incremental_schema(cur)
            self._incremental_ready = True
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_tsv_idx ON {self.table} USING gin (tsv)"
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_emb_idx ON {self.table} "
                f"USING hnsw (embedding vector_cosine_ops)"
            )

    def _migrate_incremental_schema(self, cur: Any) -> None:
        """Adiciona/backfill hash, saneia duplicatas e cria unicidade parcial."""
        cur.execute(f"ALTER TABLE {self.table} ADD COLUMN IF NOT EXISTS hash text")
        cur.execute(
            f"SELECT id, content FROM {self.table} "
            "WHERE document_id IS NOT NULL AND hash IS NULL"
        )
        for row_id, content in cur.fetchall():
            cur.execute(
                f"UPDATE {self.table} SET hash = %s WHERE id = %s",
                (content_hash(content), row_id),
            )
        cur.execute(f"""
            DELETE FROM {self.table} newer
            USING {self.table} older
            WHERE newer.id > older.id
              AND newer.document_id = older.document_id
              AND newer.hash = older.hash
              AND newer.document_id IS NOT NULL
              AND newer.hash IS NOT NULL
        """)
        cur.execute(f"""
            CREATE UNIQUE INDEX IF NOT EXISTS {self.table}_document_hash_idx
            ON {self.table} (document_id, hash)
            WHERE document_id IS NOT NULL AND hash IS NOT NULL
        """)

    def _ensure_incremental_schema(self) -> None:
        if self._incremental_ready:
            return
        conn = self._connect()
        with conn.cursor() as cur:
            self._migrate_incremental_schema(cur)
        self._incremental_ready = True

    def add(self, chunks: list[Chunk]) -> None:
        conn = self._connect()
        with conn.cursor() as cur:
            for c in chunks:
                cur.execute(
                    f"INSERT INTO {self.table} "
                    f"(document_id, idx, content, embedding, metadata, hash) "
                    f"VALUES (%s, %s, %s, %s::vector, %s::jsonb, %s) "
                    f"ON CONFLICT (document_id, hash) "
                    f"WHERE document_id IS NOT NULL AND hash IS NOT NULL DO NOTHING",
                    (c.document_id, c.index, c.content,
                     _vec(c.embedding) if c.embedding else None,
                     json.dumps(c.metadata or {}), c.hash),
                )

    def existing_hashes(self, document_id: str) -> set[str]:
        conn = self._connect()
        self._ensure_incremental_schema()
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT hash FROM {self.table} "
                "WHERE document_id = %s AND hash IS NOT NULL",
                (document_id,),
            )
            return {row[0] for row in cur.fetchall()}

    def delete_missing(self, document_id: str, keep_hashes: set[str]) -> int:
        conn = self._connect()
        self._ensure_incremental_schema()
        with conn.cursor() as cur:
            if keep_hashes:
                cur.execute(
                    f"DELETE FROM {self.table} "
                    "WHERE document_id = %s AND NOT (hash = ANY(%s))",
                    (document_id, list(keep_hashes)),
                )
            else:
                cur.execute(
                    f"DELETE FROM {self.table} WHERE document_id = %s",
                    (document_id,),
                )
            return max(0, cur.rowcount)

    def update_existing(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        conn = self._connect()
        self._ensure_incremental_schema()
        with conn.cursor() as cur:
            for chunk in chunks:
                cur.execute(
                    f"UPDATE {self.table} SET idx = %s, content = %s, metadata = %s::jsonb "
                    "WHERE document_id = %s AND hash = %s",
                    (chunk.index, chunk.content, json.dumps(chunk.metadata or {}),
                     chunk.document_id, chunk.hash),
                )

    def sync_chunks(
        self,
        document_id: str,
        chunks: list[Chunk],
        embed: Callable[[list[Chunk]], None],
    ) -> dict[str, int]:
        """Sincroniza uma versão sob transação e advisory lock por documento."""
        with self._sync_lock:
            return self._sync_chunks_locked(document_id, chunks, embed)

    def _sync_chunks_locked(
        self,
        document_id: str,
        chunks: list[Chunk],
        embed: Callable[[list[Chunk]], None],
    ) -> dict[str, int]:
        conn = self._connect()
        novos_hashes = {c.hash for c in chunks if c.hash}
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass(%s)", (self.table,))
            row = cur.fetchone()
            tabela_existe = bool(row and row[0])
        if not tabela_existe:
            if not chunks:
                return {"added": 0, "removed": 0, "unchanged": 0}
            # Para criar vector(dim), a dimensão precisa ser conhecida primeiro.
            # Se embedding falhar, nenhuma tabela/versão anterior é tocada.
            embed(chunks)
        else:
            self._ensure_incremental_schema()

        with conn.transaction():
            with conn.cursor() as cur:
                # Mesmo document_id é serializado; documentos distintos seguem paralelos.
                cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (document_id,),
                )
                cur.execute(
                    f"SELECT hash FROM {self.table} "
                    "WHERE document_id = %s AND hash IS NOT NULL",
                    (document_id,),
                )
                existentes = {row[0] for row in cur.fetchall()}
                a_inserir = [c for c in chunks if c.hash not in existentes]

                # A falha de embedding aborta antes de qualquer mutação da versão atual.
                if a_inserir and tabela_existe:
                    embed(a_inserir)

                for chunk in chunks:
                    if chunk.hash in existentes:
                        cur.execute(
                            f"UPDATE {self.table} SET idx = %s, content = %s, "
                            "metadata = %s::jsonb WHERE document_id = %s AND hash = %s",
                            (chunk.index, chunk.content, json.dumps(chunk.metadata or {}),
                             document_id, chunk.hash),
                        )
                    else:
                        cur.execute(
                            f"INSERT INTO {self.table} "
                            "(document_id, idx, content, embedding, metadata, hash) "
                            "VALUES (%s, %s, %s, %s::vector, %s::jsonb, %s) "
                            "ON CONFLICT (document_id, hash) "
                            "WHERE document_id IS NOT NULL AND hash IS NOT NULL DO UPDATE "
                            "SET idx = EXCLUDED.idx, content = EXCLUDED.content, "
                            "metadata = EXCLUDED.metadata",
                            (document_id, chunk.index, chunk.content,
                             _vec(chunk.embedding) if chunk.embedding else None,
                             json.dumps(chunk.metadata or {}), chunk.hash),
                        )

                if novos_hashes:
                    cur.execute(
                        f"DELETE FROM {self.table} WHERE document_id = %s "
                        "AND NOT (hash = ANY(%s))",
                        (document_id, list(novos_hashes)),
                    )
                else:
                    cur.execute(
                        f"DELETE FROM {self.table} WHERE document_id = %s",
                        (document_id,),
                    )
                removidos = max(0, cur.rowcount)

        return {
            "added": len(a_inserir),
            "removed": removidos,
            "unchanged": len(chunks) - len(a_inserir),
        }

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
        where = f" WHERE tsv @@ plainto_tsquery('{self.text_config}', %s)"
        extra = self._filter_sql(filter, params)  # " AND metadata @> %s::jsonb"
        params.append(k)
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT id, document_id, idx, content, metadata, "
                f"ts_rank(tsv, plainto_tsquery('{self.text_config}', %s)) AS score FROM {self.table}"
                f"{where}{extra} ORDER BY score DESC LIMIT %s",
                params,
            )
            return self._scored(cur.fetchall())
