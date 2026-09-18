"""Ferramentas de busca: Wikipedia (dep-free, sem chave) e Brave (com chave)."""
from __future__ import annotations

import os
import re
import urllib.parse

from ._http import ToolError, request_json


def wikipedia_search(query: str, lang: str = "pt", max_chars: int = 2000) -> str:
    """Busca um resumo na Wikipedia. Use para definições, contexto histórico,
    biografias e fatos enciclopédicos (informação estável).

    query: o termo a buscar.
    lang: idioma da Wikipedia (ex.: "pt", "en").
    max_chars: limite do resumo retornado.
    """
    lang = str(lang or "pt").strip().lower()
    if not re.fullmatch(r"[a-z]{2,3}(-[a-z]{2,4})?", lang):  # vai no HOST: não aceita nada além do código
        return f"Erro ao buscar na Wikipedia: idioma inválido ({lang!r}); use um código como 'pt' ou 'en'."
    params = urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": query, "gsrlimit": 1, "prop": "extracts",
        "exintro": 1, "explaintext": 1, "redirects": 1,
    })
    url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
    try:
        data = request_json(url)
    except ToolError as e:
        return f"Erro ao buscar na Wikipedia: {e}"
    pages = data.get("query", {}).get("pages", {})
    if not pages:
        return "(nada encontrado na Wikipedia)"
    page = next(iter(pages.values()))
    extrato = (page.get("extract") or "").strip()
    return f"{page.get('title', '')}\n{extrato[:max_chars]}" if extrato else "(sem resumo)"


def brave_search(query: str, count: int = 5, *, api_key: str | None = None) -> str:
    """Busca na web (Brave Search). Use para informação atual quando precisar de
    resultados com fonte (links).

    query: o que procurar.
    count: número de resultados (1 a 20).
    """
    key = api_key or os.environ.get("BRAVE_API_KEY")
    if not key:
        raise RuntimeError("Defina BRAVE_API_KEY (ou passe api_key=) para usar o Brave Search.")
    params = urllib.parse.urlencode({"q": query, "count": max(1, min(int(count), 20))})
    url = f"https://api.search.brave.com/res/v1/web/search?{params}"
    try:
        data = request_json(url, headers={"X-Subscription-Token": key, "Accept": "application/json"})
    except ToolError as e:
        return f"Erro na busca Brave: {e}"
    results = data.get("web", {}).get("results", [])
    if not results:
        return "(sem resultados)"
    linhas = [
        f"[{i}] {x.get('title', '')}\n{x.get('url', '')}\n{x.get('description', '')}"
        for i, x in enumerate(results, 1)
    ]
    return "\n\n".join(linhas)
