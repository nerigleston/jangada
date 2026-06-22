"""Detecção de .env: carrega chaves do arquivo .env para o ambiente.

Precedência ao resolver a api_key: argumento explícito no LLM > variável de
ambiente já existente > valor do arquivo .env. O carregamento é não-destrutivo
(não sobrescreve variáveis já definidas) e roda uma vez na importação.
Desative com a variável de ambiente JANGADA_NO_DOTENV=1.
"""
from __future__ import annotations

import os
import pathlib

_loaded = False


def _find(path: str | pathlib.Path | None) -> pathlib.Path | None:
    if path is not None:
        p = pathlib.Path(path)
        return p if p.exists() else None
    cwd = pathlib.Path.cwd()
    for directory in [cwd, *cwd.parents]:
        candidate = directory / ".env"
        if candidate.exists():
            return candidate
    return None


def load_env(path: str | pathlib.Path | None = None, *, override: bool = False) -> bool:
    """Carrega um .env. Usa python-dotenv se instalado; senão, parser embutido."""
    target = _find(path)
    if target is None:
        return False

    try:  # prefere python-dotenv quando disponível
        from dotenv import load_dotenv as _ld

        return bool(_ld(dotenv_path=str(target), override=override))
    except ImportError:
        pass

    for raw in target.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if override or key not in os.environ:
            os.environ[key] = value
    return True


def _auto_load() -> None:
    global _loaded
    if _loaded or os.environ.get("JANGADA_NO_DOTENV"):
        return
    _loaded = True
    try:
        load_env()
    except Exception:  # pragma: no cover - nunca quebrar a importação por causa do .env
        pass
