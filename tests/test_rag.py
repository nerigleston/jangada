"""RAG: chunking, vector store (memória), busca híbrida e orquestrador."""
from __future__ import annotations

import pytest

from jangada_ai.message import Completion
from jangada_ai.rag import (
    RAG,
    Chunk,
    InMemoryVectorStore,
    chunk_text,
    vector_store,
)


# ----------------- chunking -----------------

def test_chunk_text_quebra_com_overlap():
    texto = "palavra " * 500  # ~4000 chars
    chunks = chunk_text(texto, size=1000, overlap=200)
    assert len(chunks) >= 4
    assert all(len(c) <= 1000 for c in chunks)


def test_chunk_text_vazio():
    assert chunk_text("   ") == []


def test_chunk_text_menor_que_size():
    assert chunk_text("curto") == ["curto"]


# ----------------- InMemoryVectorStore -----------------

def _chunks():
    return [
        Chunk(content="o gato preto dorme", embedding=[1.0, 0.0, 0.0]),
        Chunk(content="o cachorro late alto", embedding=[0.0, 1.0, 0.0]),
        Chunk(content="o gato e o rato", embedding=[0.9, 0.1, 0.0]),
    ]


def test_busca_vetorial_ordena_por_cosseno():
    store = InMemoryVectorStore()
    store.add(_chunks())
    res = store.search(embedding=[1.0, 0.0, 0.0], k=2, mode="vector")
    assert "gato preto" in res[0].chunk.content   # mais próximo
    assert len(res) == 2


def test_busca_texto_por_palavra():
    store = InMemoryVectorStore()
    store.add(_chunks())
    res = store.search(query="cachorro", k=3, mode="text")
    assert res and "cachorro" in res[0].chunk.content


def test_busca_hibrida_funde_os_dois():
    store = InMemoryVectorStore()
    store.add(_chunks())
    res = store.search(embedding=[1.0, 0.0, 0.0], query="gato", k=3, mode="hybrid")
    assert res  # RRF retorna resultados de ambos os rankings


# ----------------- factory por string de conexão -----------------

def test_factory_detecta_pelo_esquema():
    from jangada_ai.rag.pgvector import PgVectorStore
    from jangada_ai.rag.mongo import MongoVectorStore

    assert isinstance(vector_store("memory"), InMemoryVectorStore)
    assert isinstance(vector_store(None), InMemoryVectorStore)
    assert isinstance(vector_store("postgresql://u:p@h/db"), PgVectorStore)
    assert isinstance(vector_store("mongodb+srv://u:p@h/db"), MongoVectorStore)
    with pytest.raises(ValueError):
        vector_store("redis://x")


# ----------------- pgvector: text_config (full-text PT) -----------------

class _FakeCursor:
    """Captura os SQLs executados (sem Postgres real)."""

    def __init__(self):
        self.sqls: list[str] = []

    def execute(self, sql, params=None):
        self.sqls.append(sql)

    def fetchall(self):
        return []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeConn:
    def __init__(self, cur):
        self._cur = cur
        self.closed = False

    def cursor(self):
        return self._cur


def test_pgvector_text_config_default_simple():
    from jangada_ai.rag.pgvector import PgVectorStore
    assert PgVectorStore("postgresql://u:p@h/db").text_config == "simple"


def test_pgvector_text_config_invalido_rejeitado():
    from jangada_ai.rag.pgvector import PgVectorStore
    with pytest.raises(ValueError):
        PgVectorStore("postgresql://u:p@h/db", text_config="portuguese'; DROP TABLE x;--")


def test_pgvector_portugues_no_ddl_e_na_busca():
    from jangada_ai.rag.pgvector import PgVectorStore
    store = PgVectorStore("postgresql://u:p@h/db", text_config="portuguese")
    cur = _FakeCursor()
    store._conn = _FakeConn(cur)

    store.setup(3)
    assert any("to_tsvector('portuguese', content)" in s for s in cur.sqls)

    cur.sqls.clear()
    store._text_search("gatos correndo", k=5)
    assert any("plainto_tsquery('portuguese', %s)" in s for s in cur.sqls)


def test_pgvector_text_config_via_factory():
    from jangada_ai.rag.pgvector import PgVectorStore
    store = vector_store("postgresql://u:p@h/db", text_config="portuguese")
    assert isinstance(store, PgVectorStore) and store.text_config == "portuguese"


# ----------------- orquestrador RAG (fakes) -----------------

class _FakeEmbedder:
    """embed determinístico: vetor = contagem de vogais (5 dims)."""
    def embed(self, texts, *, task=None):
        single = isinstance(texts, str)
        seq = [texts] if single else list(texts)
        vets = [[t.lower().count(v) * 1.0 for v in "aeiou"] for t in seq]
        return vets[0] if single else vets


class _FakeChat:
    def __init__(self): self.prompt = None
    def complete(self, prompt, *, system=None):
        self.prompt = prompt
        return Completion(text="resposta com base no contexto", model="fake", provider="fake")


def test_rag_indexa_busca_e_responde():
    chat = _FakeChat()
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), chat=chat, chunk_size=40, overlap=10)
    n = rag.add_texts(
        ["O gato preto dorme no telhado. " * 5, "O cachorro late muito alto. " * 5],
        metadatas=[{"src": "a"}, {"src": "b"}],
    )
    assert n >= 2                                   # gerou chunks

    ans = rag.ask("gato", k=3, mode="hybrid")
    assert ans.text == "resposta com base no contexto"
    assert ans.sources                              # trouxe fontes
    assert "CONTEXTO" in chat.prompt and "gato" in chat.prompt  # injetou contexto + pergunta


def test_tokenize_remove_pontuacao():
    from jangada_ai.rag.store import tokenize
    assert tokenize("Olá, Mundo! (teste-123)") == ["olá", "mundo", "teste", "123"]


def test_text_search_bm25():
    pytest.importorskip("rank_bm25")
    store = InMemoryVectorStore()
    store.add([
        Chunk(content="o gato preto dorme no telhado quente"),
        Chunk(content="cachorro late para o carteiro"),
        Chunk(content="gato gato gato em todo lugar"),   # mais relevante p/ 'gato'
    ])
    res = store.search(query="gato", k=3, mode="text")
    assert "gato gato gato" in res[0].chunk.content   # BM25 prioriza alta freq do termo


def test_alpha_mapeia_para_weights():
    rag0 = RAG(_FakeEmbedder(), InMemoryVectorStore(), chat=_FakeChat(), alpha=0.0)
    rag1 = RAG(_FakeEmbedder(), InMemoryVectorStore(), chat=_FakeChat(), alpha=1.0)
    ragm = RAG(_FakeEmbedder(), InMemoryVectorStore(), chat=_FakeChat(), alpha=0.25)
    assert rag0.weights == (0.0, 1.0)    # só BM25/texto
    assert rag1.weights == (1.0, 0.0)    # só vetorial
    assert ragm.weights == (0.25, 0.75)
    with pytest.raises(ValueError):
        RAG(_FakeEmbedder(), InMemoryVectorStore(), alpha=2.0)


def test_filtro_por_metadata():
    store = InMemoryVectorStore()
    store.add([
        Chunk(content="gato no manual", embedding=[1.0, 0.0], metadata={"src": "manual"}),
        Chunk(content="gato na nota", embedding=[1.0, 0.0], metadata={"src": "nota"}),
    ])
    res = store.search(embedding=[1.0, 0.0], k=5, mode="vector", filter={"src": "manual"})
    assert len(res) == 1 and res[0].chunk.metadata["src"] == "manual"


def test_min_score_descarta_fracos():
    store = InMemoryVectorStore()
    store.add([
        Chunk(content="igual", embedding=[1.0, 0.0, 0.0]),
        Chunk(content="ortogonal", embedding=[0.0, 1.0, 0.0]),
    ])
    res = store.search(embedding=[1.0, 0.0, 0.0], k=5, mode="vector", min_score=0.5)
    assert len(res) == 1 and res[0].chunk.content == "igual"   # o ortogonal (cos 0) cai


def test_max_context_chars_trunca():
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), chat=_FakeChat(), max_context_chars=30)
    from jangada_ai.rag import SearchResult
    results = [SearchResult(Chunk(content="x" * 100), 1.0), SearchResult(Chunk(content="y" * 100), 0.9)]
    ctx = rag._build_context(results)
    assert len(ctx) <= 30          # respeita o orçamento


def test_chunker_customizavel():
    # chunker que não divide (1 chunk por texto)
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), chat=_FakeChat(),
              chunker=lambda t: [t])
    n = rag.add_texts(["texto longo " * 100])
    assert n == 1


def test_pesos_rrf_configuraveis():
    # peso 0 no texto => no híbrido só o ranking vetorial conta
    store = InMemoryVectorStore()
    store.add([
        Chunk(content="só texto cachorro", embedding=[0.0, 0.0, 1.0]),
        Chunk(content="vetorial gato", embedding=[1.0, 0.0, 0.0]),
    ])
    res = store.search(embedding=[1.0, 0.0, 0.0], query="cachorro", k=1,
                       mode="hybrid", weights=(1.0, 0.0))
    assert "vetorial gato" in res[0].chunk.content


def test_k_ajustavel_padrao_e_por_chamada():
    store = InMemoryVectorStore()
    store.add([Chunk(content=f"trecho {i} sobre gato", embedding=[float(i)]) for i in range(10)])
    rag = RAG(_FakeEmbedder(), store, chat=_FakeChat(), k=2)   # padrão = 2

    assert len(rag.search("gato", mode="text")) == 2          # usa o k do RAG
    assert len(rag.search("gato", mode="text", k=5)) == 5     # override por chamada
    assert len(rag.ask("gato", mode="text").sources) == 2     # ask também respeita o padrão
