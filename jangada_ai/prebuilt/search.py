"""Ferramentas de busca: Wikipedia (dep-free, sem chave) e Brave (com chave)."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

_UA = "jangada-ai/prebuilt (+https://pypi.org/project/jangada-ai/)"


def wikipedia_search(query: str, lang: str = "pt", max_chars: int = 2000) -> str:
    """Busca um resumo na Wikipedia. Use para definições, contexto histórico,
    biografias e fatos enciclopédicos (informação estável).

    query: o termo a buscar.
    lang: idioma da Wikipedia (ex.: "pt", "en").
    max_chars: limite do resumo retornado.
    """
    params = urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": query, "gsrlimit": 1, "prop": "extracts",
        "exintro": 1, "explaintext": 1, "redirects": 1,
    })
    url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.load(r)
    except (urllib.error.URLError, TimeoutError) as e:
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
    req = urllib.request.Request(
        url, headers={"X-Subscription-Token": key, "Accept": "application/json", "User-Agent": _UA}
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        data = json.load(r)
    results = data.get("web", {}).get("results", [])
    if not results:
        return "(sem resultados)"
    linhas = [
        f"[{i}] {x.get('title', '')}\n{x.get('url', '')}\n{x.get('description', '')}"
        for i, x in enumerate(results, 1)
    ]
    return "\n\n".join(linhas)
