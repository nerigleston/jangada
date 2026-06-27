"""Estratégias de retriever (opt-in) usadas por `RAG.search(strategy=...)`.

- **multi_query**: o LLM gera variações da pergunta; busca todas e funde por RRF
  (pega sinônimos/ângulos que uma única query perderia).
- **parent_document**: recupera por chunks pequenos (precisos) mas devolve o
  trecho-pai grande (melhor contexto). Indexado com `add_*(parent_chunk_size=...)`.
- **compress** (contextual compression): após buscar, o LLM extrai de cada trecho
  só o que é relevante à pergunta (encolhe o contexto, baixa custo de tokens).
"""
from __future__ import annotations

from typing import Any

from .store import SearchResult

_EXPAND_PROMPT = (
    "Gere {n} reformulações alternativas da pergunta abaixo para busca semântica "
    "(sinônimos e ângulos diferentes). Uma por linha, sem numerar, sem comentários.\n\n"
    "Pergunta: {q}"
)

_COMPRESS_PROMPT = (
    "Extraia do TRECHO apenas as frases relevantes para responder à PERGUNTA. "
    "Responda só com o texto extraído; se nada for relevante, responda 'IRRELEVANTE'.\n\n"
    "PERGUNTA: {q}\n\nTRECHO:\n{c}"
)


def expand_queries(chat: Any, query: str, n: int = 3) -> list[str]:
    """Pede ao LLM `n` reformulações e devolve [original, *variações] (dedup)."""
    try:
        out = chat.complete(_EXPAND_PROMPT.format(n=n, q=query)).text
    except Exception:  # pragma: no cover - se o LLM falhar, cai na query original
        return [query]
    variações = [ln.strip(" -•\t") for ln in out.splitlines() if ln.strip()]
    vistos: list[str] = []
    for q in [query, *variações]:
        if q and q.lower() not in {v.lower() for v in vistos}:
            vistos.append(q)
    return vistos[: n + 1]


def _key(r: SearchResult) -> str:
    return r.chunk.id or r.chunk.hash or r.chunk.content


def rrf_fuse(
    result_lists: list[list[SearchResult]], *, rrf_k: int = 60, top_k: int
) -> list[SearchResult]:
    """Funde várias listas ranqueadas por Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    rep: dict[str, SearchResult] = {}
    for lst in result_lists:
        for rank, r in enumerate(lst):
            k = _key(r)
            scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + rank)
            rep.setdefault(k, r)
    ordenados = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    out: list[SearchResult] = []
    for k, s in ordenados[:top_k]:
        r = rep[k]
        r.score = s
        out.append(r)
    return out


def to_parents(results: list[SearchResult], *, top_k: int) -> list[SearchResult]:
    """Mapeia chunks-filho ao trecho-pai (`metadata["_parent"]`), deduplicando."""
    vistos: set[str] = set()
    out: list[SearchResult] = []
    for r in results:
        parent = r.chunk.metadata.get("_parent")
        pid = r.chunk.metadata.get("_parent_id")
        chave = pid or parent or r.chunk.content
        if chave in vistos:
            continue
        vistos.add(chave)
        if parent:
            r.chunk.content = parent
        out.append(r)
        if len(out) >= top_k:
            break
    return out


def compress_results(chat: Any, query: str, results: list[SearchResult]) -> list[SearchResult]:
    """Para cada trecho, o LLM extrai só o relevante à pergunta. Descarta vazios."""
    out: list[SearchResult] = []
    for r in results:
        try:
            txt = chat.complete(_COMPRESS_PROMPT.format(q=query, c=r.chunk.content)).text.strip()
        except Exception:  # pragma: no cover
            out.append(r)
            continue
        if txt and txt.upper() != "IRRELEVANTE":
            r.chunk.content = txt
            out.append(r)
    return out
