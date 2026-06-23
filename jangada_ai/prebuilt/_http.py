"""HTTP robusto para as ferramentas pré-prontas.

Trata todos os casos de resposta de API externa de forma uniforme: rate limit
(429, respeitando `Retry-After`), auth (401/403), 404, 5xx, timeout/conexão e
corpo não-JSON. Faz retry leve com backoff nos erros transitórios (429/5xx/
timeout) e, ao esgotar, levanta `ToolError` com uma mensagem clara — que as
ferramentas devolvem como texto para o modelo decidir o que fazer.
"""
from __future__ import annotations

import json
import time
import urllib.error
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


def _open(url: str, *, headers: dict | None, data: bytes | None, method: str, timeout: float):
    req = urllib.request.Request(
        url, data=data, method=method, headers={"User-Agent": _UA, **(headers or {})}
    )
    return urllib.request.urlopen(req, timeout=timeout)


def request(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    method: str = "GET",
    timeout: float = 15.0,
    retries: int = 2,
) -> tuple[bytes, str]:
    """Faz a requisição com retry nos transitórios. Devolve (corpo, content_type).
    Levanta `ToolError` com mensagem clara ao esgotar as tentativas."""
    backoff = 0.8
    for attempt in range(retries + 1):
        try:
            with _open(url, headers=headers, data=data, method=method, timeout=timeout) as r:
                return r.read(), r.headers.get_content_type()
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if e.code in _TRANSIENT and attempt < retries:
                time.sleep(_retry_after(e) or backoff * (2 ** attempt))
                continue
            raise ToolError(_message(e.code, body)) from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < retries:
                time.sleep(backoff * (2 ** attempt))
                continue
            motivo = getattr(e, "reason", e)
            raise ToolError(f"Falha de rede/timeout ao acessar a API: {motivo}.") from e
    raise ToolError("Falha desconhecida na requisição.")  # pragma: no cover


def request_json(url: str, **kw: Any) -> Any:
    """Como `request`, mas parseia JSON (levanta `ToolError` se o corpo não for JSON)."""
    body, _ = request(url, **kw)
    try:
        return json.loads(body)
    except (json.JSONDecodeError, ValueError) as e:
        raise ToolError("A API retornou uma resposta inválida (não-JSON).") from e
