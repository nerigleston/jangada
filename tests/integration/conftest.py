"""Carrega `tests/integration/.env` (se existir) antes dos testes de integração.

Assim basta `cp .env.example .env`, preencher as chaves e rodar — sem exportar
nada na CLI. Não sobrescreve variáveis já presentes no ambiente (o que você passa
na linha de comando vence). Parser simples (não exige python-dotenv).
"""
from __future__ import annotations

import os
from pathlib import Path

_ENV_FILE = Path(__file__).parent / ".env"


def _load_env() -> None:
    if not _ENV_FILE.exists():
        return
    for linha in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        chave, _, valor = linha.partition("=")
        chave, valor = chave.strip(), valor.strip().strip('"').strip("'")
        if chave and valor and chave not in os.environ:  # ambiente da CLI tem prioridade
            os.environ[chave] = valor


_load_env()
