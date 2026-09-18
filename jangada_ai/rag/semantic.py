"""Semantic chunking: quebra o texto por **similaridade**, não por tamanho fixo.

Frases vizinhas que falam do mesmo assunto ficam juntas; o corte acontece quando
o tópico muda (a similaridade entre frases cai). Chunks mais "inteiros" → melhor
recuperação. É opt-in: passe a função ao `RAG(..., chunker=semantic_chunker(emb))`;
o `chunk_text` de tamanho fixo segue como padrão.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from .chunk import chunk_text
from .store import cosine

_EMBED_BATCH = 128  # frases por chamada de embedding (limite de lote dos providers)

_SENT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def _split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT.split(text) if s and s.strip()]
    return parts


def semantic_chunker(
    embedder: Any,
    *,
    threshold: float = 0.6,
    max_chars: int = 2000,
    min_chars: int = 200,
) -> Callable[[str], list[str]]:
    """Devolve um `chunker(text) -> list[str]` baseado em embeddings.

    - `threshold`: corta quando a similaridade entre frases vizinhas cai abaixo
      disto (e o chunk já tem `min_chars`).
    - `max_chars`: teto rígido por chunk (corta mesmo se o assunto continua).
    - `embedder`: um `LLM` com `embed` (OpenAI/Gemini) — gera 1 vetor por frase.
    """

    def chunker(text: str) -> list[str]:
        sents = []
        for s in _split_sentences(text):
            # frase maior que o teto (texto sem pontuação): quebra por tamanho
            sents.extend(chunk_text(s, size=max_chars, overlap=0) if len(s) > max_chars else [s])
        if len(sents) <= 1:
            return sents
        embs: list = []
        for i in range(0, len(sents), _EMBED_BATCH):
            embs.extend(embedder.embed(sents[i : i + _EMBED_BATCH], task="document"))

        chunks: list[str] = []
        cur = [sents[0]]
        cur_len = len(sents[0])
        for i in range(1, len(sents)):
            sim = cosine(embs[i - 1], embs[i])
            estoura = cur_len + len(sents[i]) + 1 > max_chars
            mudou_topico = sim < threshold and cur_len >= min_chars
            if estoura or mudou_topico:
                chunks.append(" ".join(cur))
                cur = [sents[i]]
                cur_len = len(sents[i])
            else:
                cur.append(sents[i])
                cur_len += len(sents[i]) + 1
        if cur:
            chunks.append(" ".join(cur))
        return chunks

    return chunker
