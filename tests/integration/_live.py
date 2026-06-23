"""Helpers dos testes de integração (APIs reais).

Cada helper PULA o teste (skip) quando falta a chave de ambiente ou o SDK do
provider — então `pytest -m integration` roda só o que você tem credencial.
Os nomes de modelo têm default mas podem ser sobrescritos por env
(ex.: `OPENAI_MODEL`, `GEMINI_EMBED_MODEL`).
"""

from __future__ import annotations

import importlib
import os

import pytest

PROVIDERS = ["openai", "groq", "gemini", "anthropic"]

_ENV = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",  # GOOGLE_API_KEY também serve
    "anthropic": "ANTHROPIC_API_KEY",
}
_SDK = {
    "openai": "openai",
    "groq": "groq",
    "gemini": "google.genai",
    "anthropic": "anthropic",
}

_CHAT_MODEL = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-haiku-4-5-20251001",
}
_EMBED_MODEL = {
    "openai": "text-embedding-3-small",
    "gemini": "gemini-embedding-001",   # text-embedding-004 não existe na API Gemini
}
_STT_MODEL = {
    "openai": "gpt-4o-transcribe",
    "groq": "whisper-large-v3-turbo",
    "gemini": "gemini-2.5-flash",
}


def _has_key(provider: str) -> bool:
    if os.environ.get(_ENV[provider]):
        return True
    return provider == "gemini" and bool(os.environ.get("GOOGLE_API_KEY"))


def _guard(provider: str) -> None:
    if not _has_key(provider):
        pytest.skip(f"defina {_ENV[provider]} para testar {provider}")
    try:
        importlib.import_module(_SDK[provider])
    except ImportError:
        pytest.skip(f"SDK do {provider} ausente: pip install 'jangada-ai[{provider}]'")


def live_llm(provider: str):
    """LLM real do provider (pula se faltar chave/SDK). Modelo via env `<PROV>_MODEL`."""
    _guard(provider)
    from jangada_ai import LLM

    model = os.environ.get(f"{provider.upper()}_MODEL", _CHAT_MODEL[provider])
    return LLM(provider, model)


def live_stt(provider: str):
    """LLM real para transcrição. Modelo via env `<PROV>_STT_MODEL`.
    NÃO mexe no env global (evita vazar modelo para outros testes)."""
    if provider not in _STT_MODEL:
        pytest.skip(f"{provider} não faz transcrição")
    _guard(provider)
    from jangada_ai import LLM

    model = os.environ.get(f"{provider.upper()}_STT_MODEL", _STT_MODEL[provider])
    return LLM(provider, model)


def live_embedder(provider: str):
    """LLM real para embeddings (só openai/gemini). Modelo via env `<PROV>_EMBED_MODEL`."""
    if provider not in _EMBED_MODEL:
        pytest.skip(f"{provider} não faz embeddings")
    _guard(provider)
    from jangada_ai import LLM

    model = os.environ.get(f"{provider.upper()}_EMBED_MODEL", _EMBED_MODEL[provider])
    return LLM(provider, model)
