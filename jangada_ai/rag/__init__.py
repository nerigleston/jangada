"""RAG: chunking, embeddings (via jangada `LLM`), vector store e busca híbrida.

Extra opcional: `pip install "jangada-ai[rag]"` (psycopg para pgvector, pymongo
para MongoDB). O store em memória não precisa de nada.

    from jangada_ai import LLM
    from jangada_ai.rag import RAG, vector_store

    emb = LLM("openai", "text-embedding-3-small")     # OpenAI ou Gemini
    rag = RAG(emb, vector_store("postgresql://..."), chat=LLM("openai", "gpt-4o-mini"))
    rag.add_document("manual.pdf")
    print(rag.ask("Como faço X?").text)
"""
from .chunk import chunk_text
from .rag import RAG, Answer
from .rerank import Reranker
from .semantic import semantic_chunker
from .store import (
    Chunk,
    InMemoryVectorStore,
    SearchResult,
    VectorStore,
    cosine,
    vector_store,
)

__all__ = [
    "RAG",
    "Answer",
    "Reranker",
    "semantic_chunker",
    "chunk_text",
    "vector_store",
    "VectorStore",
    "InMemoryVectorStore",
    "Chunk",
    "SearchResult",
    "cosine",
]
