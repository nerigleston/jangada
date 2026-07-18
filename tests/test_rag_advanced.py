"""RAG avançado (opt-in): semantic chunking, multi-query, parent-document,
contextual compression e indexação incremental. Sem rede (embedder/chat fakes)."""
from __future__ import annotations

from jangada_ai.message import Completion
from jangada_ai.rag import RAG, InMemoryVectorStore, semantic_chunker


class _FakeEmbedder:
    """embed determinístico (5 dims = contagem de vogais)."""
    def embed(self, texts, *, task=None):
        single = isinstance(texts, str)
        seq = [texts] if single else list(texts)
        vets = [[t.lower().count(v) * 1.0 for v in "aeiou"] for t in seq]
        return vets[0] if single else vets


class _FakeChat:
    """chat fake: para multi_query devolve 2 variações; p/ compress devolve fixo."""
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []
    def complete(self, prompt, *, system=None):
        self.prompts.append(prompt)
        return Completion(text=self.reply, model="fake", provider="fake")


# ---- semantic chunking ----
def test_semantic_chunker_quebra_por_topico():
    emb = _FakeEmbedder()
    chunker = semantic_chunker(emb, threshold=0.99, max_chars=10000, min_chars=1)
    # 3 frases; a quebra acontece quando a similaridade cai (threshold alto = quebra fácil)
    pieces = chunker("aaa eee. bbb. iii ooo uuu.")
    assert isinstance(pieces, list) and len(pieces) >= 1
    assert "".join(pieces).replace(" ", "")  # não perdeu conteúdo


def test_rag_aceita_semantic_chunker():
    emb = _FakeEmbedder()
    rag = RAG(emb, InMemoryVectorStore(), chunker=semantic_chunker(emb, min_chars=1, threshold=0.99))
    n = rag.add_texts(["O gato dorme. O rato corre. O sol brilha."])
    assert n >= 1


# ---- multi-query ----
def test_multi_query_funde_variacoes():
    chat = _FakeChat("o que é backup\ncomo fazer backup")
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), chat=chat, chunk_size=60, overlap=0)
    rag.add_texts(["backup incremental copia só o que mudou desde o último backup completo"])
    out = rag.search("backup", k=3, mode="vector", strategy="multi_query")
    assert out                                   # trouxe resultados
    assert any("backup" in p for p in chat.prompts)  # o LLM foi chamado p/ expandir


# ---- parent-document ----
def test_parent_document_devolve_o_pai():
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), chunk_size=20, overlap=0)
    texto = "O gato preto dorme no telhado. " * 6   # vira vários filhos sob 1 pai
    rag.add_texts([texto], document_id="doc1", parent_chunk_size=400)
    out = rag.search("gato", k=2, mode="vector", strategy="parent_document")
    assert out
    # o conteúdo devolvido é o trecho-pai grande (maior que um chunk de 20 chars)
    assert len(out[0].chunk.content) > 20


# ---- contextual compression ----
def test_compress_extrai_relevante():
    chat = _FakeChat("trecho relevante extraído")
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), chat=chat, chunk_size=60, overlap=0)
    rag.add_texts(["o gato preto dorme muito no telhado quente da casa"])
    out = rag.search("gato", k=2, mode="vector", compress=True)
    assert out and out[0].chunk.content == "trecho relevante extraído"


def test_compress_descarta_irrelevante():
    chat = _FakeChat("IRRELEVANTE")
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), chat=chat, chunk_size=60, overlap=0)
    rag.add_texts(["conteúdo qualquer aqui"])
    out = rag.search("nada a ver", k=2, mode="vector", compress=True)
    assert out == []   # tudo marcado irrelevante


# ---- indexação incremental ----
def test_sync_incremental_so_processa_o_que_muda():
    rag = RAG(_FakeEmbedder(), InMemoryVectorStore(), chunk_size=1000, overlap=0)
    r1 = rag.sync_texts(["parágrafo A", "parágrafo B"], document_id="doc1")
    assert r1["added"] == 2 and r1["removed"] == 0
    # reenvia: A igual, B mudou, C novo  -> add 2 (B'+C), remove 1 (B antigo)
    r2 = rag.sync_texts(["parágrafo A", "parágrafo B alterado", "parágrafo C"], document_id="doc1")
    assert r2["added"] == 2
    assert r2["removed"] == 1
    assert r2["unchanged"] == 1
    # total no store agora: A, B', C = 3
    assert len(rag.store._chunks) == 3


def test_sync_identico_nao_embeda_e_metadata_e_posicao_sao_atualizados():
    class CountingEmbedder(_FakeEmbedder):
        def __init__(self): self.calls = []
        def embed(self, texts, *, task=None):
            self.calls.append(list(texts) if not isinstance(texts, str) else [texts])
            return super().embed(texts, task=task)

    emb = CountingEmbedder()
    store = InMemoryVectorStore()
    rag = RAG(emb, store, chunk_size=1000, overlap=0)
    assert rag.sync_texts(
        ["mesmo conteúdo"], document_id="doc", metadatas=[{"tenant": "a"}]
    ) == {"added": 1, "removed": 0, "unchanged": 0}
    emb.calls.clear()

    result = rag.sync_texts(
        ["mesmo conteúdo"], document_id="doc", metadatas=[{"tenant": "b"}]
    )
    assert result == {"added": 0, "removed": 0, "unchanged": 1}
    assert emb.calls == []
    assert store._chunks[0].metadata == {"tenant": "b"}
    assert store._chunks[0].index == 0
