"""Ferramentas de web dep-free: ler uma página e requisição HTTP genérica."""
from __future__ import annotations

import re
import time
import urllib.error

from ._http import _TRANSIENT, ToolError, _open, _retry_after, request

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
    try:
        raw, ctype = request(url)
    except ToolError as e:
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
    *,
    retries: int = 0,
    timeout: float = 15.0,
) -> str:
    """Faz uma requisição HTTP genérica e devolve status + corpo da resposta.
    Use para consultar APIs REST quando não há uma ferramenta dedicada.

    url: o endereço.
    method: GET, POST, PUT, DELETE, ...
    headers: cabeçalhos (objeto chave→valor).
    body: corpo da requisição (string; ex.: JSON).
    """
    # Mantém o comportamento de "escape hatch": devolve status + corpo mesmo em
    # erro (4xx/5xx). Com `retries` > 0, repete os transitórios (429/5xx/timeout)
    # com backoff (respeitando Retry-After) antes de devolver.
    data = body.encode("utf-8") if body is not None else None
    backoff = 0.8
    for attempt in range(retries + 1):
        try:
            with _open(url, headers=headers, data=data, method=method.upper(), timeout=timeout) as r:
                return f"HTTP {r.status}\n{r.read().decode('utf-8', errors='replace')[:max_chars]}"
        except urllib.error.HTTPError as e:  # resposta de erro ainda tem corpo útil
            corpo = e.read().decode("utf-8", errors="replace")[:max_chars]
            if e.code in _TRANSIENT and attempt < retries:
                time.sleep(_retry_after(e) or backoff * (2 ** attempt))
                continue
            return f"HTTP {e.code}\n{corpo}"
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                time.sleep(backoff * (2 ** attempt))
                continue
            return f"Erro na requisição: {getattr(e, 'reason', e)}"
    return "Erro na requisição: falha desconhecida."  # pragma: no cover
