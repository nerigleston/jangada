"""Ferramentas de web dep-free: ler uma página e requisição HTTP genérica."""
from __future__ import annotations

import re
import urllib.error
import urllib.request
from typing import Any

_UA = "jangada-ai/prebuilt (+https://pypi.org/project/jangada-ai/)"


def _strip_html(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    html = re.sub(r"&nbsp;", " ", html)
    return re.sub(r"\s+", " ", html).strip()


def fetch_url(url: str, max_chars: int = 8000) -> str:
    """Baixa uma página web e devolve o TEXTO legível (sem HTML). Use para ler o
    conteúdo de um link (ex.: um resultado de busca).

    url: o endereço completo (https://...).
    max_chars: limite de caracteres do texto retornado.
    """
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            ctype = r.headers.get_content_type()
            raw = r.read()
    except (urllib.error.URLError, TimeoutError) as e:
        return f"Erro ao acessar {url}: {e}"
    texto = raw.decode("utf-8", errors="replace")
    if "html" in ctype:
        texto = _strip_html(texto)
    return texto[:max_chars]


def http_request(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: str | None = None,
    max_chars: int = 8000,
) -> str:
    """Faz uma requisição HTTP genérica e devolve status + corpo da resposta.
    Use para consultar APIs REST quando não há uma ferramenta dedicada.

    url: o endereço.
    method: GET, POST, PUT, DELETE, ...
    headers: cabeçalhos (objeto chave→valor).
    body: corpo da requisição (string; ex.: JSON).
    """
    data = body.encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method.upper(), headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return f"HTTP {r.status}\n{r.read().decode('utf-8', errors='replace')[:max_chars]}"
    except urllib.error.HTTPError as e:  # resposta de erro ainda tem corpo útil
        corpo = e.read().decode("utf-8", errors="replace")[:max_chars]
        return f"HTTP {e.code}\n{corpo}"
    except (urllib.error.URLError, TimeoutError) as e:
        return f"Erro na requisição: {e}"
