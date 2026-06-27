"""Orquestrador RAG: indexar documentos e responder com contexto recuperado."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .chunk import chunk_text
from .loaders import load_text
from .store import Chunk, Mode, SearchResult, VectorStore

_PROMPT = """Responda à PERGUNTA usando SOMENTE o CONTEXTO abaixo. Se a resposta
não estiver no contexto, diga que não encontrou a informação. Cite os trechos
([1], [2], ...) que usou.

CONTEXTO:
{context}

PERGUNTA: {question}"""


@dataclass
class Answer:
    text: str
    sources: list[SearchResult] = field(default_factory=list)
    completion: Any = None


class RAG:
    """Junta embeddings (jangada `LLM`) + vector store num pipeline de RAG.

        from jangada_ai import LLM
        from jangada_ai.rag import RAG, vector_store

        emb = LLM("openai", "text-embedding-3-small")
        chat = LLM("openai", "gpt-4o-mini")
        rag = RAG(emb, vector_store("postgresql://..."), chat=chat)

        rag.add_document("manual.pdf")
        print(rag.ask("Como faço X?", mode="hybrid").text)
    """

    def __init__(
        self,
        embedder: Any,
        store: VectorStore,
        *,
        chat: Any = None,
        chunk_size: int = 1000,
        overlap: int = 200,
        chunker: Callable[[str], list[str]] | None = None,
        k: int = 5,
        min_score: float | None = None,
        max_context_chars: int | None = None,
        rrf_k: int = 60,
        weights: tuple[float, float] = (1.0, 1.0),
        alpha: float | None = None,
        reranker: Any = None,
        fetch_k: int | None = None,
    ) -> None:
        # alpha (conveniência): 0 = só BM25/texto, 1 = só vetorial. Define os pesos
        # do híbrido como (vetorial, texto) = (alpha, 1-alpha).
        if alpha is not None:
            if not 0.0 <= alpha <= 1.0:
                raise ValueError("alpha deve estar entre 0 e 1")
            weights = (alpha, 1.0 - alpha)
        self.embedder = embedder
        self.store = store
        self.chat = chat or embedder
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunker = chunker  # função(text)->list[str]; padrão: chunk_text(size, overlap)
        self.k = k  # nº padrão de trechos recuperados p/ o contexto (override por chamada)
        self.min_score = min_score          # descarta trechos abaixo desta similaridade
        self.max_context_chars = max_context_chars  # orçamento de contexto
        self.rrf_k = rrf_k                  # constante do RRF (híbrido)
        self.weights = weights              # pesos (vetorial, texto) no híbrido
        self.reranker = reranker            # reordena os candidatos por relevância
        self.fetch_k = fetch_k              # quantos buscar ANTES de reordenar (default: k*4)
        self._ready = False

    def _chunk(self, text: str) -> list[str]:
        if self.chunker is not None:
            return self.chunker(text)
        return chunk_text(text, self.chunk_size, self.overlap)

    def _ensure_setup(self, dim: int) -> None:
        if not self._ready:
            self.store.setup(dim)
            self._ready = True

    # ----- indexação -----
    def add_texts(self, texts: list[str], *, metadatas: list[dict] | None = None,
                  document_id: str | None = None) -> int:
        """Faz chunking + embedding (task='document') + grava. Retorna nº de chunks."""
        metadatas = metadatas or [{} for _ in texts]
        chunks: list[Chunk] = []
        for text, meta in zip(texts, metadatas):
            for i, piece in enumerate(self._chunk(text)):
                chunks.append(Chunk(content=piece, metadata=dict(meta),
                                    document_id=document_id, index=i))
        if not chunks:
            return 0
        vetores = self.embedder.embed([c.content for c in chunks], task="document")
        for c, v in zip(chunks, vetores):
            c.embedding = v
        self._ensure_setup(len(vetores[0]))
        self.store.add(chunks)
        return len(chunks)

    def add_document(self, source: Any, *, name: str | None = None,
                     metadata: dict | None = None, document_id: str | None = None) -> int:
        """Carrega o texto de um arquivo e indexa."""
        texto = load_text(source, name=name)
        return self.add_texts([texto], metadatas=[metadata or {}],
                              document_id=document_id or name)

    # ----- busca -----
    def search(self, query: str, *, k: int | None = None, mode: Mode = "hybrid",
               filter: dict | None = None, min_score: float | None = None,
               rerank: Any = None) -> list[SearchResult]:
        """`k` controla quantos trechos voltam; `filter` escopa por metadata;
        `min_score` descarta os fracos. Padrões vêm do `RAG(...)`.

        Reranking: se houver `reranker` (no `RAG(...)` ou via `rerank=`), busca
        `fetch_k` candidatos e reordena, devolvendo os `k` melhores. `rerank=False`
        desliga; passar um `Reranker` sobrescreve o padrão."""
        k = k or self.k
        reranker = self.reranker if rerank is None else (None if rerank is False else rerank)
        fetch = (self.fetch_k or max(k * 4, 20)) if reranker else k
        emb = self.embedder.embed(query, task="query") if mode in ("vector", "hybrid") else None
        results = self.store.search(
            embedding=emb, query=query, k=fetch, mode=mode, filter=filter,
            min_score=self.min_score if min_score is None else min_score,
            rrf_k=self.rrf_k, weights=self.weights,
        )
        if reranker:
            results = reranker.rerank(query, results, top_n=k)
        return results

    def _build_context(self, results: list[SearchResult]) -> str:
        """Concatena os trechos respeitando o orçamento `max_context_chars`."""
        partes: list[str] = []
        usados = 0
        for i, r in enumerate(results):
            trecho = f"[{i + 1}] {r.chunk.content}"
            if self.max_context_chars is not None and usados + len(trecho) > self.max_context_chars:
                if not partes:  # garante ao menos 1 trecho (truncado)
                    partes.append(trecho[: self.max_context_chars])
                break
            partes.append(trecho)
            usados += len(trecho)
        return "\n\n".join(partes)

    # ----- pergunta com contexto -----
    def ask(self, question: str, *, k: int | None = None, mode: Mode = "hybrid",
            filter: dict | None = None, min_score: float | None = None,
            system: str | None = None, prompt: str | None = None) -> Answer:
        """`k`/`filter`/`min_score` ajustam a recuperação; o contexto respeita
        `max_context_chars`. Padrões vêm do `RAG(...)`."""
        results = self.search(question, k=k or self.k, mode=mode, filter=filter, min_score=min_score)
        context = self._build_context(results)
        template = prompt or _PROMPT
        comp = self.chat.complete(template.format(context=context, question=question), system=system)
        return Answer(text=comp.text, sources=results, completion=comp)
