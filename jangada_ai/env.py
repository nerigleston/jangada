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
    # Sobe a partir do cwd, mas PARA na raiz do projeto (.git/pyproject.toml) ou no
    # HOME — nunca carrega um .env de fora do projeto (ex.: o ~/.env de outro app,
    # ou algo acima do HOME), que injetaria chaves alheias no os.environ.
    cwd = pathlib.Path.cwd()
    try:
        home = pathlib.Path.home().resolve()
    except Exception:  # pragma: no cover - HOME indefinido
        home = None
    for directory in [cwd, *cwd.parents]:
        candidate = directory / ".env"
        if candidate.is_file():
            return candidate
        if (directory / ".git").exists() or (directory / "pyproject.toml").exists():
            return None
        if home is not None and directory.resolve() == home:
            return None
    return None


def _parse_line(raw: str) -> tuple[str, str] | None:
    """Uma linha de .env -> (chave, valor). Trata `export `, aspas casadas e
    comentário inline fora de aspas (` # ...`)."""
    line = raw.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export ") or line.startswith("export\t"):
        line = line[7:].lstrip()
    if "=" not in line:
        return None
    key, _, value = line.partition("=")
    key = key.strip()
    if not key:
        return None
    value = value.strip()
    if value[:1] in ('"', "'"):
        quote = value[0]
        end = value.find(quote, 1)
        if end != -1:  # aspas casadas: o que vem depois (comentário) é descartado
            inner = value[1:end]
            if quote == '"':
                inner = inner.replace("\\n", "\n")
            return key, inner
        return key, value  # aspa sem par: mantém literal
    for i, ch in enumerate(value):  # comentário inline só depois de espaço
        if ch == "#" and i > 0 and value[i - 1] in " \t":
            value = value[:i].rstrip()
            break
    return key, value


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

    for raw in target.read_text(encoding="utf-8-sig").splitlines():  # -sig: tira o BOM
        parsed = _parse_line(raw)
        if parsed is None:
            continue
        key, value = parsed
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
