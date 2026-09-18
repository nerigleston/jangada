"""HTTP robusto para as ferramentas pré-prontas.

Trata todos os casos de resposta de API externa de forma uniforme: rate limit
(429, respeitando `Retry-After`), auth (401/403), 404, 5xx, timeout/conexão e
corpo não-JSON. Faz retry leve com backoff nos erros transitórios (429/5xx/
timeout) e, ao esgotar, levanta `ToolError` com uma mensagem clara — que as
ferramentas devolvem como texto para o modelo decidir o que fazer.
"""
from __future__ import annotations

import contextvars
import http.client
import ipaddress
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_UA = "jangada-ai/prebuilt (+https://pypi.org/project/jangada-ai/)"
_TRANSIENT = {429, 500, 502, 503, 504}


class ToolError(RuntimeError):
    """Falha de runtime numa ferramenta (rede/API). Mensagem pronta p/ o modelo."""


def _retry_after(exc: urllib.error.HTTPError) -> float | None:
    val = exc.headers.get("Retry-After") if getattr(exc, "headers", None) else None
    if not val:
        return None
    try:
        return min(float(val), 30.0)  # segundos (ignora formato data)
    except ValueError:
        return None


def _message(status: int, body: str) -> str:
    trecho = f" — {body[:200]}" if body.strip() else ""
    if status == 429:
        return f"Limite de requisições atingido (429). Tente de novo em alguns segundos{trecho}."
    if status in (401, 403):
        return f"Autenticação falhou ({status}): chave inválida ou sem permissão{trecho}."
    if status == 404:
        return f"Recurso não encontrado (404){trecho}."
    if 500 <= status < 600:
        return f"Erro no servidor da API ({status}){trecho}."
    return f"Erro HTTP {status}{trecho}."


# --- proteção contra SSRF ---------------------------------------------------
# As ferramentas recebem URL escolhida pelo MODELO (que pode estar sob prompt
# injection de uma página lida). Por padrão só `http`/`https` e só hosts
# públicos: loopback, rede privada, link-local (169.254.169.254 = metadata de
# cloud), reservado e multicast são recusados — inclusive em cada redirect.
# Opt-in: `allow_private=True` na chamada ou env `JANGADA_HTTP_ALLOW_PRIVATE=1`.
# (Limite conhecido: não fixa o IP resolvido, então não cobre DNS rebinding.)
MAX_BYTES = 5 * 1024 * 1024  # teto de leitura do corpo (5 MB)
MAX_REDIRECTS = 5
_ALLOW_PRIVATE: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "jangada_http_allow_private", default=None
)
# erros de rede/URL que viram mensagem amigável (nunca escapam crus pro loop de tools)
_NET_ERRORS = (
    urllib.error.URLError, TimeoutError, ConnectionError,
    http.client.HTTPException, ValueError, OSError,
)


def _private_allowed() -> bool:
    ctx = _ALLOW_PRIVATE.get()
    if ctx is not None:
        return ctx
    return os.environ.get("JANGADA_HTTP_ALLOW_PRIVATE", "").strip().lower() in ("1", "true", "yes")


def _ip_bloqueado(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip.split("%", 1)[0])
    except ValueError:
        return False
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    return (
        addr.is_private or addr.is_loopback or addr.is_link_local
        or addr.is_reserved or addr.is_multicast or addr.is_unspecified
    )


def validate_url(url: str, *, allow_private: bool | None = None) -> None:
    """Levanta `ToolError` se a URL não for http(s) ou apontar para rede interna."""
    try:
        parts = urllib.parse.urlsplit(str(url).strip())
        host = parts.hostname
    except ValueError as e:
        raise ToolError(f"URL inválida: {e}.") from e
    if parts.scheme.lower() not in ("http", "https"):
        raise ToolError(
            f"URL não permitida: só http/https (recebi '{parts.scheme or 'sem esquema'}')."
        )
    if not host:
        raise ToolError("URL inválida: sem host.")
    if allow_private if allow_private is not None else _private_allowed():
        return
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError, OSError):
        return  # não resolve: a própria requisição falha com erro de rede
    for info in infos:
        if _ip_bloqueado(str(info[4][0])):
            raise ToolError(
                f"URL não permitida: '{host}' aponta para rede interna/reservada "
                "(use allow_private=True ou JANGADA_HTTP_ALLOW_PRIVATE=1 para liberar)."
            )


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        validate_url(newurl)  # cada salto é revalidado (redirect p/ 127.0.0.1, file://...)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, *, headers: dict | None, data: bytes | None, method: str, timeout: float):
    validate_url(url)
    req = urllib.request.Request(
        url, data=data, method=method, headers={"User-Agent": _UA, **(headers or {})}
    )
    return urllib.request.build_opener(_SafeRedirect).open(req, timeout=timeout)


def read_limited(resp: Any, max_bytes: int | None = None) -> bytes:
    """Lê no máximo `max_bytes` (default `MAX_BYTES`) — nunca o corpo inteiro às cegas."""
    limite = MAX_BYTES if max_bytes is None else max_bytes
    try:
        return resp.read(limite)
    except http.client.IncompleteRead as e:
        return e.partial


def charset_of(resp: Any, default: str = "utf-8") -> str:
    try:
        cs = resp.headers.get_content_charset()
    except Exception:
        cs = None
    return cs or default


def decode(body: bytes, charset: str | None) -> str:
    try:
        return body.decode(charset or "utf-8", errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def request(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    method: str = "GET",
    timeout: float = 15.0,
    retries: int = 2,
    allow_private: bool | None = None,
    max_bytes: int | None = None,
    with_charset: bool = False,
) -> tuple:
    """Faz a requisição com retry nos transitórios. Devolve (corpo, content_type)
    — ou (corpo, content_type, charset) com `with_charset=True`.
    Levanta `ToolError` com mensagem clara ao esgotar as tentativas."""
    token = _ALLOW_PRIVATE.set(allow_private) if allow_private is not None else None
    try:
        return _request(url, headers=headers, data=data, method=method, timeout=timeout,
                        retries=retries, max_bytes=max_bytes, with_charset=with_charset)
    finally:
        if token is not None:
            _ALLOW_PRIVATE.reset(token)


def _request(url, *, headers, data, method, timeout, retries, max_bytes, with_charset) -> tuple:
    backoff = 0.8
    for attempt in range(retries + 1):
        try:
            with _open(url, headers=headers, data=data, method=method, timeout=timeout) as r:
                body, ctype = read_limited(r, max_bytes), r.headers.get_content_type()
                return (body, ctype, charset_of(r)) if with_charset else (body, ctype)
        except ToolError:
            raise
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read(65536).decode("utf-8", errors="replace")
            except Exception:
                pass
            if e.code in _TRANSIENT and attempt < retries:
                time.sleep(_retry_after(e) or backoff * (2 ** attempt))
                continue
            raise ToolError(_message(e.code, body)) from e
        except (ValueError, http.client.InvalidURL) as e:  # URL malformada: não adianta repetir
            raise ToolError(f"URL inválida: {e}.") from e
        except _NET_ERRORS as e:
            if attempt < retries:
                time.sleep(backoff * (2 ** attempt))
                continue
            motivo = getattr(e, "reason", None) or e
            raise ToolError(f"Falha de rede/timeout ao acessar a API: {motivo}.") from e
    raise ToolError("Falha desconhecida na requisição.")  # pragma: no cover


def request_json(url: str, **kw: Any) -> Any:
    """Como `request`, mas parseia JSON (levanta `ToolError` se o corpo não for JSON)."""
    body = request(url, **kw)[0]
    try:
        return json.loads(body)
    except (json.JSONDecodeError, ValueError) as e:
        raise ToolError("A API retornou uma resposta inválida (não-JSON).") from e
