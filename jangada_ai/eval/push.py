"""Push de experiments para o backend (opcional, best-effort).

Usa a MESMA config da observabilidade automática:
  JANGADA_OBSERVABILITY_API_KEY  (alias ..._TOKEN)  — chave do projeto
  JANGADA_OBSERVABILITY_ENDPOINT (default api.jangada.dev.br)

`evaluate(..., push=True)` chama `try_push`, que nunca levanta: devolve
`(enviado, erro)` para o resultado registrar se foi.
"""
from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from typing import Any


def _config() -> tuple[str, str]:
    key = os.getenv("JANGADA_OBSERVABILITY_API_KEY") or os.getenv(
        "JANGADA_OBSERVABILITY_TOKEN"
    )
    if not key:
        raise RuntimeError(
            "push=True requer JANGADA_OBSERVABILITY_API_KEY (chave do projeto) no ambiente"
        )
    endpoint = os.getenv(
        "JANGADA_OBSERVABILITY_ENDPOINT", "https://api.jangada.dev.br"
    ).rstrip("/")
    return key, endpoint


def _plain(value: Any) -> Any:
    """Converte recursivamente para tipos JSON puros. NaN/±inf viram `None`
    (JSON não tem NaN); datetime/bytes/objetos viram `str`."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if hasattr(value, "model_dump"):
        return _plain(value.model_dump(mode="json"))
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _json_safe(value: Any) -> Any:
    """Torna a saída serializável: `Completion` → {text, parsed}; resto → JSON puro."""
    if value is None:
        return None
    parsed = getattr(value, "parsed", None)
    text = getattr(value, "text", None)
    if parsed is not None or text is not None:  # Completion-like
        out: dict[str, Any] = {}
        if text is not None:
            out["text"] = text
        if parsed is not None:
            out["parsed"] = _plain(parsed)
        return out
    return _plain(value)


def build_experiment_payload(
    result: Any, *, dataset_name: str | None = None, target: dict | None = None
) -> dict[str, Any]:
    runs = []
    for r in result.runs:
        run: dict[str, Any] = {
            "inputs": _json_safe(r.get("inputs")),
            "output": _json_safe(r.get("output")),
            "reference": _json_safe(r.get("reference")),
            "scores": [
                {"evaluatorKey": k, "score": _plain(v)}
                for k, v in r.get("scores", {}).items()
                if _plain(v) is not None
            ],
        }
        # campos opcionais: só envia quando houver valor (o backend não aceita null)
        for key in ("traceId", "costUsd", "latencyMs", "error"):
            if _plain(r.get(key)) is not None:
                run[key] = _plain(r[key])
        runs.append(run)
    payload: dict[str, Any] = {
        "name": result.name or "experiment",
        "aggregate": _plain(result.aggregate),
        "runs": runs,
    }
    if dataset_name:
        payload["datasetName"] = dataset_name
    if target:
        payload["target"] = _plain(target)
    return payload


def push_experiment(
    result: Any,
    *,
    dataset_name: str | None = None,
    target: dict | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """POST /v1/experiments. Levanta em falha (use `try_push` para best-effort)."""
    key, endpoint = _config()
    payload = build_experiment_payload(result, dataset_name=dataset_name, target=target)
    data = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint}/v1/experiments",
        data=data,
        headers={"content-type": "application/json", "x-api-key": key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8") or "{}"
    return json.loads(body)


def try_push(
    result: Any, *, dataset_name: str | None = None, target: dict | None = None
) -> tuple[bool, str | None]:
    """Push best-effort: devolve (enviado, erro). Nunca levanta."""
    try:
        push_experiment(result, dataset_name=dataset_name, target=target)
        return True, None
    except urllib.error.HTTPError as e:  # 4xx/5xx do backend
        return False, f"HTTP {e.code}"
    except Exception as e:  # rede, config ausente, etc.
        return False, str(e)
