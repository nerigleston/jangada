"""Estratégias de retriever (opt-in) usadas por `RAG.search(strategy=...)`.

- **multi_query**: o LLM gera variações da pergunta; busca todas e funde por RRF
  (pega sinônimos/ângulos que uma única query perderia).
- **parent_document**: recupera por chunks pequenos (precisos) mas devolve o
  trecho-pai grande (melhor contexto). Indexado com `add_*(parent_chunk_size=...)`.
- **compress** (contextual compression): após buscar, o LLM extrai de cada trecho
  só o que é relevante à pergunta (encolhe o contexto, baixa custo de tokens).
"""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from .store import SearchResult, chunk_key

_log = logging.getLogger("jangada_ai.rag")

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


def _expand_prompt(query: str, n: int) -> str:
    return _EXPAND_PROMPT.replace("{n}", str(n)).replace("{q}", query)


def _compress_prompt(query: str, content: str) -> str:
    return _COMPRESS_PROMPT.replace("{q}", query).replace("{c}", content)


def expand_queries(chat: Any, query: str, n: int = 3) -> list[str]:
    """Pede ao LLM `n` reformulações e devolve [original, *variações] (dedup)."""
    try:
        out = chat.complete(_expand_prompt(query, n)).text
    except Exception as e:  # se o LLM falhar, cai na query original — mas AVISA
        _log.warning("multi_query: falha ao expandir a pergunta (%s); usando só a original", e)
        return [query]
    return _dedup_queries(query, out, n)


async def aexpand_queries(chat: Any, query: str, n: int = 3) -> list[str]:
    """Versão async de `expand_queries`."""
    try:
        out = (await chat.acomplete(_expand_prompt(query, n))).text
    except Exception as e:
        _log.warning("multi_query: falha ao expandir a pergunta (%s); usando só a original", e)
        return [query]
    return _dedup_queries(query, out, n)


def _dedup_queries(query: str, out: str, n: int) -> list[str]:
    variações = [ln.strip(" -•\t") for ln in out.splitlines() if ln.strip()]
    vistos: list[str] = []
    for q in [query, *variações]:
        if q and q.lower() not in {v.lower() for v in vistos}:
            vistos.append(q)
    return vistos[: n + 1]


def _key(r: SearchResult) -> Any:
    return chunk_key(r.chunk)


def rrf_fuse(
    result_lists: list[list[SearchResult]], *, rrf_k: int = 60, top_k: int
) -> list[SearchResult]:
    """Funde várias listas ranqueadas por Reciprocal Rank Fusion."""
    scores: dict[Any, float] = {}
    rep: dict[Any, SearchResult] = {}
    for lst in result_lists:
        for rank, r in enumerate(lst):
            k = _key(r)
            scores[k] = scores.get(k, 0.0) + 1.0 / (rrf_k + rank)
            rep.setdefault(k, r)
    ordenados = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    out: list[SearchResult] = []
    for k, s in ordenados[:top_k]:
        out.append(SearchResult(chunk=rep[k].chunk, score=s))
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
        if parent:  # nunca muta o chunk (pode ser o objeto guardado no store)
            r = SearchResult(chunk=replace(r.chunk, content=parent), score=r.score)
        out.append(r)
        if len(out) >= top_k:
            break
    return out


def compress_results(chat: Any, query: str, results: list[SearchResult]) -> list[SearchResult]:
    """Para cada trecho, o LLM extrai só o relevante à pergunta. Descarta vazios."""
    out: list[SearchResult] = []
    for r in results:
        try:
            txt = chat.complete(_compress_prompt(query, r.chunk.content)).text.strip()
        except Exception as e:
            _log.warning("compress: falha ao comprimir trecho (%s); mantendo o original", e)
            out.append(r)
            continue
        _keep_compressed(out, r, txt)
    return out


async def acompress_results(chat: Any, query: str, results: list[SearchResult]) -> list[SearchResult]:
    """Versão async de `compress_results` (trechos comprimidos em paralelo)."""
    import asyncio

    async def um(r: SearchResult) -> str | None:
        try:
            return (await chat.acomplete(_compress_prompt(query, r.chunk.content))).text.strip()
        except Exception as e:
            _log.warning("compress: falha ao comprimir trecho (%s); mantendo o original", e)
            return None

    textos = await asyncio.gather(*(um(r) for r in results))
    out: list[SearchResult] = []
    for r, txt in zip(results, textos):
        if txt is None:
            out.append(r)
        else:
            _keep_compressed(out, r, txt)
    return out


def _keep_compressed(out: list[SearchResult], r: SearchResult, txt: str) -> None:
    if txt and txt.upper().strip(" .'\"") != "IRRELEVANTE":
        out.append(SearchResult(chunk=replace(r.chunk, content=txt), score=r.score))
