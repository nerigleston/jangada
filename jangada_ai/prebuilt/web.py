"""Ferramentas de web dep-free: ler uma página e requisição HTTP genérica."""
from __future__ import annotations

import html as _html
import http.client
import re
import time
import urllib.error

from ._http import (
    _ALLOW_PRIVATE, _NET_ERRORS, _TRANSIENT, ToolError, _open, _retry_after,
    charset_of, decode, read_limited, request,
)

_UA = "jangada-ai/prebuilt (+https://pypi.org/project/jangada-ai/)"


def _strip_html(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|head)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    html = _html.unescape(html).replace("\xa0", " ")  # &ccedil; &amp; &nbsp; ...
    return re.sub(r"\s+", " ", html).strip()


def fetch_url(url: str, max_chars: int = 8000, *, allow_private: bool | None = None) -> str:
    """Baixa uma página web e devolve o TEXTO legível (sem HTML). Use para ler o
    conteúdo de um link (ex.: um resultado de busca).

    url: o endereço completo (https://...).
    max_chars: limite de caracteres do texto retornado.

    Segurança: só http/https e só hosts públicos (rede interna/loopback/metadata
    de cloud são recusados, inclusive via redirect). `allow_private=True` (ou env
    `JANGADA_HTTP_ALLOW_PRIVATE=1`) libera. O download é limitado a 5 MB.
    """
    try:
        raw, ctype, charset = request(url, allow_private=allow_private, with_charset=True)
    except ToolError as e:
        return f"Erro ao acessar {url}: {e}"
    texto = decode(raw, charset)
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
    allow_private: bool | None = None,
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
    token = _ALLOW_PRIVATE.set(allow_private) if allow_private is not None else None
    try:
        return _http_request(url, method, headers, body, max_chars, retries, timeout)
    finally:
        if token is not None:
            _ALLOW_PRIVATE.reset(token)


def _http_request(url, method, headers, body, max_chars, retries, timeout) -> str:
    data = body.encode("utf-8") if body is not None else None
    backoff = 0.8
    for attempt in range(retries + 1):
        try:
            with _open(url, headers=headers, data=data, method=method.upper(), timeout=timeout) as r:
                corpo = decode(read_limited(r), charset_of(r))
                return f"HTTP {r.status}\n{corpo[:max_chars]}"
        except ToolError as e:  # URL bloqueada (esquema/rede interna)
            return f"Erro na requisição: {e}"
        except urllib.error.HTTPError as e:  # resposta de erro ainda tem corpo útil
            corpo = e.read(1_000_000).decode("utf-8", errors="replace")[:max_chars]
            if e.code in _TRANSIENT and attempt < retries:
                time.sleep(_retry_after(e) or backoff * (2 ** attempt))
                continue
            return f"HTTP {e.code}\n{corpo}"
        except (ValueError, http.client.InvalidURL) as e:
            return f"Erro na requisição: URL inválida ({e})"
        except _NET_ERRORS as e:
            if attempt < retries:
                time.sleep(backoff * (2 ** attempt))
                continue
            return f"Erro na requisição: {getattr(e, 'reason', None) or e}"
    return "Erro na requisição: falha desconhecida."  # pragma: no cover
