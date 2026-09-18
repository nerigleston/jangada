"""Vector store em Postgres + pgvector. Só precisa de `psycopg` (v3).

Busca vetorial por distância cosseno (`<=>`) e busca de texto por full-text
(`tsvector`/`plainto_tsquery`). A fusão híbrida (RRF) fica na base.
"""
from __future__ import annotations

import functools
import json
import logging
import re
import threading
import warnings
from typing import Any, Callable

from .store import Chunk, VectorStore, content_hash


_log = logging.getLogger("jangada_ai.rag")
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_MAX_VECTOR_INDEX_DIM = 2000    # limite do HNSW com o tipo `vector`
_MAX_HALFVEC_INDEX_DIM = 4000   # limite do HNSW com `halfvec` (pgvector >= 0.7)


def _vec(embedding: list[float]) -> str:
    return "[" + ",".join(f"{x:.8g}" for x in embedding) + "]"


def _locked(fn):
    """Serializa o uso da conexão ÚNICA entre threads (psycopg não intercala
    comandos de threads diferentes com segurança dentro de uma transação)."""

    @functools.wraps(fn)
    def wrapper(self, *a, **kw):
        with self._sync_lock:
            return fn(self, *a, **kw)

    return wrapper


class PgVectorStore(VectorStore):
    """Vector store em Postgres (pgvector) + full-text search.

    `text_config` é a configuração de busca textual do Postgres (regconfig) usada
    no `tsvector`/`tsquery`. O padrão `'simple'` não faz stemming nem remove
    stopwords; para conteúdo em português use `text_config="portuguese"` (stemming
    PT + stopwords), o que melhora a parte lexical da busca híbrida. A config é
    fixada na **criação** da tabela (a coluna `tsv` é GENERATED), então defina-a
    antes do primeiro `setup`; mudar depois exige recriar a coluna.

    Dimensões: até 2000 usa índice HNSW em `vector`. De 2001 a 4000 (ex.:
    `gemini-embedding-001`/`text-embedding-3-large` com 3072) o índice é criado
    sobre `embedding::halfvec(dim)` (pgvector >= 0.7) e a busca usa a mesma
    expressão. Acima de 4000 (ou pgvector antigo) segue SEM índice vetorial, com
    aviso (busca exata, mais lenta) — prefira reduzir com `dimensions=` no embed.

    `table` aceita `tabela` ou `schema.tabela` (só identificadores simples).
    Use `close()` ou `with PgVectorStore(...) as store:` para fechar a conexão.
    """

    def __init__(self, dsn: str, table: str = "jangada_chunks", *,
                 text_config: str = "simple") -> None:
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", text_config):
            raise ValueError(f"text_config inválido (regconfig do Postgres): {text_config!r}")
        if not re.fullmatch(rf"{_IDENT}(\.{_IDENT})?", table):
            # `table` é interpolado no SQL: só identificador simples (ou schema.tabela)
            raise ValueError(f"nome de tabela inválido: {table!r}")
        self.dsn = dsn
        self.table = table
        self._idx = table.split(".")[-1]  # nome de índice não leva schema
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

    def close(self) -> None:
        """Fecha a conexão (reabre sozinha no próximo uso)."""
        with self._sync_lock:
            if self._conn is not None and not getattr(self._conn, "closed", True):
                self._conn.close()
            self._conn = None

    def __enter__(self) -> "PgVectorStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @staticmethod
    def _dist(dim: int) -> str:
        """Expressão de distância (com 2 `%s`→1 por uso) coerente com o índice."""
        if _MAX_VECTOR_INDEX_DIM < dim <= _MAX_HALFVEC_INDEX_DIM:
            return f"(embedding::halfvec({dim})) <=> %s::halfvec({dim})"
        return "embedding <=> %s::vector"

    def _create_vector_index(self, cur: Any, dim: int) -> None:
        nome = f"{self._idx}_emb_idx"
        if dim <= _MAX_VECTOR_INDEX_DIM:
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS {nome} ON {self.table} "
                f"USING hnsw (embedding vector_cosine_ops)"
            )
            return
        if dim <= _MAX_HALFVEC_INDEX_DIM:
            try:
                cur.execute(
                    f"CREATE INDEX IF NOT EXISTS {nome} ON {self.table} "
                    f"USING hnsw ((embedding::halfvec({dim})) halfvec_cosine_ops)"
                )
                return
            except Exception as e:  # pgvector < 0.7 não tem halfvec
                motivo = f"halfvec indisponível ({e})"
        else:
            motivo = f"{dim} dimensões excede o limite do HNSW ({_MAX_HALFVEC_INDEX_DIM})"
        warnings.warn(
            f"PgVectorStore: sem índice vetorial em {self.table} — {motivo}. A busca "
            "funciona (exata), porém lenta em bases grandes; reduza com dimensions= "
            "no embedding ou atualize o pgvector.",
            stacklevel=3,
        )

    @_locked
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
                f"CREATE INDEX IF NOT EXISTS {self._idx}_tsv_idx ON {self.table} USING gin (tsv)"
            )
            self._create_vector_index(cur, dim)

    def _migrate_incremental_schema(self, cur: Any) -> None:
        """Adiciona/backfill de `hash` e cria a unicidade parcial `(document_id, hash)`.

        Idempotente e BARATA nas execuções seguintes: o backfill só roda se houver
        linha sem hash (checagem `LIMIT 1`, em lotes — nunca carrega a tabela), e o
        saneamento de duplicatas só roda UMA vez, quando o índice único ainda não
        existe (é pré-requisito para criá-lo). Com o índice criado, duplicata não
        entra mais, então nada é apagado em `setup()` posteriores."""
        cur.execute(f"ALTER TABLE {self.table} ADD COLUMN IF NOT EXISTS hash text")
        while True:
            cur.execute(
                f"SELECT id, content FROM {self.table} "
                "WHERE document_id IS NOT NULL AND hash IS NULL ORDER BY id LIMIT 500"
            )
            lote = cur.fetchall()
            if not lote:
                break
            for row_id, content in lote:
                cur.execute(
                    f"UPDATE {self.table} SET hash = %s WHERE id = %s",
                    (content_hash(content), row_id),
                )
        nome = f"{self._idx}_document_hash_idx"
        schema = self.table.split(".")[0] + "." if "." in self.table else ""
        cur.execute("SELECT to_regclass(%s)", (f"{schema}{nome}",))
        row = cur.fetchone()
        if row and row[0]:
            return  # índice já existe: não há duplicata possível, nada a sanear
        cur.execute(f"""
            DELETE FROM {self.table} newer
            USING {self.table} older
            WHERE newer.id > older.id
              AND newer.document_id = older.document_id
              AND newer.hash = older.hash
              AND newer.document_id IS NOT NULL
              AND newer.hash IS NOT NULL
        """)
        apagadas = max(0, getattr(cur, "rowcount", 0) or 0)
        if apagadas:
            _log.warning(
                "PgVectorStore: migração removeu %d chunk(s) duplicado(s) (mesmo "
                "document_id+hash) de %s para criar o índice único", apagadas, self.table,
            )
        cur.execute(f"""
            CREATE UNIQUE INDEX IF NOT EXISTS {nome}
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

    @_locked
    def add(self, chunks: list[Chunk]) -> int:
        """Insere e devolve quantos chunks ENTRARAM de fato. A identidade é
        `(document_id, hash)`: conteúdo repetido no mesmo documento é gravado uma
        vez só (o `ON CONFLICT DO NOTHING` descarta o resto) — a contagem reflete isso."""
        conn = self._connect()
        inseridos = 0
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
                rc = getattr(cur, "rowcount", 1)
                inseridos += rc if isinstance(rc, int) and rc >= 0 else 1
        return inseridos

    @_locked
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

    @_locked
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

    @_locked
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
            # Embedding é chamada de REDE: faz ANTES de abrir a transação/pegar o
            # advisory lock (não segura lock nem transação esperando o provider).
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT hash FROM {self.table} "
                    "WHERE document_id = %s AND hash IS NOT NULL",
                    (document_id,),
                )
                ja = {row[0] for row in cur.fetchall()}
            pendentes = [c for c in chunks if c.hash not in ja and not c.embedding]
            if pendentes:
                embed(pendentes)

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

                # Revalidação sob o lock: só sobra algo sem vetor se outro processo
                # apagou chunks entre a leitura e o lock (raro) — embeda o restante.
                # A falha de embedding aborta antes de qualquer mutação da versão atual.
                faltando = [c for c in a_inserir if not c.embedding]
                if faltando:
                    embed(faltando)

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
                              index=idx or 0, id=str(cid)), float(score or 0.0)))
        return out

    def _filter_sql(self, filter: dict | None, params: list) -> str:
        if not filter:
            return ""
        params.append(json.dumps(filter))
        return " AND metadata @> %s::jsonb"

    @_locked
    def _vector_search(self, embedding, k, filter=None):
        conn = self._connect()
        dist = self._dist(len(embedding))
        params: list = [_vec(embedding)]  # score
        # chunk sem vetor (embedding NULL) não entra: score viria NULL -> float(None)
        where = " WHERE embedding IS NOT NULL" + self._filter_sql(filter, params)
        params.append(_vec(embedding))  # order
        params.append(k)
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT id, document_id, idx, content, metadata, "
                f"1 - ({dist}) AS score FROM {self.table}"
                f"{where} ORDER BY {dist} LIMIT %s",
                params,
            )
            return self._scored(cur.fetchall())

    @_locked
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
