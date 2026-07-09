"""Ferramenta pré-pronta: busca na web via Tavily (https://tavily.com).

Sem dependência extra — usa urllib. A chave vem de `TAVILY_API_KEY` (ou passe
explícito via `tavily_tool(api_key=...)`).
"""
from __future__ import annotations

import json
import os
from typing import Any, Literal

from ..tools import Tool, to_tool
from ._http import ToolError, request_json

_ENDPOINT = "https://api.tavily.com/search"


def tavily_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    search_depth: Literal["basic", "advanced", "fast", "ultra-fast"] = "advanced",
    *,
    api_key: str | None = None,
    timeout: float = 15.0,
) -> str:
    """Busca na web em tempo real (Tavily). Use para perguntas que dependem de
    informação atual (notícias, preços, eventos recentes, fatos que mudam).

    query: o que procurar.
    max_results: quantos resultados retornar (1 a 20).
    topic: 'general' (geral), 'news' (notícias) ou 'finance' (mercado/finanças).
    search_depth: 'basic' (equilibrado), 'advanced' (mais completo, ~2x o custo),
        'fast' (menor latência) ou 'ultra-fast' (latência mínima, um resumo por URL).
    """
    key = api_key or os.environ.get("TAVILY_API_KEY")
    if not key:
        raise RuntimeError("Defina TAVILY_API_KEY (ou passe api_key=) para usar a busca Tavily.")

    payload = {
        "query": query,
        "max_results": max(1, min(int(max_results), 20)),
        "topic": topic,
        "search_depth": search_depth,
        "include_answer": True,
    }
    try:
        data: dict[str, Any] = request_json(
            _ENDPOINT,
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"content-type": "application/json", "authorization": f"Bearer {key}"},
            timeout=timeout,
        )
    except ToolError as e:
        return f"Erro na busca Tavily: {e}"
    return _format(data)


def _format(data: dict[str, Any]) -> str:
    """Formata a resposta da Tavily em texto pronto para devolver ao modelo."""
    linhas: list[str] = []
    if data.get("answer"):
        linhas.append(f"Resposta: {data['answer']}\n")
    for i, r in enumerate(data.get("results", []), 1):
        linhas.append(f"[{i}] {r.get('title', '')}\n{r.get('url', '')}\n{r.get('content', '')}")
    return "\n\n".join(linhas) if linhas else "(sem resultados)"


def tavily_tool(api_key: str | None = None, **defaults: Any) -> Tool:
    """Versão `Tool` com a chave/parâmetros já vinculados (útil quando a chave
    não está no ambiente, ou para fixar `max_results`/`topic`)."""
    tool = to_tool(tavily_search)

    def _bound(query: str, **kwargs: Any) -> str:
        return tavily_search(query, api_key=api_key, **{**defaults, **kwargs})

    tool.func = _bound
    return tool
