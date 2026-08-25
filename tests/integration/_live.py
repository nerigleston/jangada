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

PROVIDERS = ["openai", "groq", "gemini", "anthropic", "mistral"]

_ENV = {
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",  # GOOGLE_API_KEY também serve
    "anthropic": "ANTHROPIC_API_KEY",
    "mistral": "MISTRAL_API_KEY",
}
_SDK = {
    "openai": "openai",
    "groq": "groq",
    "gemini": "google.genai",
    "anthropic": "anthropic",
    "mistral": "mistralai",
}

_CHAT_MODEL = {
    "openai": "gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "gemini": "gemini-2.5-flash",
    "anthropic": "claude-haiku-4-5-20251001",
    "mistral": "mistral-small-latest",
}
_EMBED_MODEL = {
    "openai": "text-embedding-3-small",
    "gemini": "gemini-embedding-001",   # text-embedding-004 não existe na API Gemini
    "mistral": "mistral-embed",
}
_STT_MODEL = {
    "openai": "gpt-4o-transcribe",
    "groq": "whisper-large-v3-turbo",
    "gemini": "gemini-2.5-flash",
    "mistral": "voxtral-mini-latest",
}
# OCR / Document AI: só Mistral hoje.
_OCR_MODEL = {
    "mistral": "mistral-ocr-latest",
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


# --- providers novos (config distinta: deployment/model id/projeto) ---
# Guardados por env próprias; cada um pula se faltar credencial/SDK/config.
NEW_PROVIDERS = ["azure", "bedrock", "vertex", "deepseek"]


def live_new_llm(provider: str):
    """LLM real dos providers novos (azure/bedrock/vertex/deepseek). Pula (skip)
    quando falta SDK ou a config mínima de cada um — nunca falha por credencial
    ausente.

    - azure: `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_ENDPOINT`; model = `AZURE_MODEL`
      (nome do deployment).
    - bedrock: credenciais AWS na cadeia padrão do boto3 + `BEDROCK_MODEL`
      (id do modelo/inference profile).
    - vertex: ADC + `GOOGLE_CLOUD_PROJECT`; model = `VERTEX_MODEL`.
    - deepseek: `DEEPSEEK_API_KEY`; model = `DEEPSEEK_MODEL` (default
      `deepseek-v4-flash`).
    """
    import importlib

    from jangada_ai import LLM

    if provider == "azure":
        if not (os.environ.get("AZURE_OPENAI_API_KEY") and os.environ.get("AZURE_OPENAI_ENDPOINT")):
            pytest.skip("defina AZURE_OPENAI_API_KEY e AZURE_OPENAI_ENDPOINT")
        try:
            importlib.import_module("openai")
        except ImportError:
            pytest.skip("SDK ausente: pip install 'jangada-ai[openai]'")
        model = os.environ.get("AZURE_MODEL")
        if not model:
            pytest.skip("defina AZURE_MODEL (nome do deployment)")
        return LLM("azure", model)

    if provider == "bedrock":
        model = os.environ.get("BEDROCK_MODEL")
        if not model:
            pytest.skip("defina BEDROCK_MODEL (id do modelo Bedrock)")
        try:
            importlib.import_module("boto3")
        except ImportError:
            pytest.skip("SDK ausente: pip install 'jangada-ai[bedrock]'")
        if not (os.environ.get("AWS_ACCESS_KEY_ID") or os.environ.get("AWS_PROFILE")):
            pytest.skip("configure credenciais AWS (AWS_ACCESS_KEY_ID ou AWS_PROFILE)")
        return LLM("bedrock", model)

    if provider == "vertex":
        if not os.environ.get("GOOGLE_CLOUD_PROJECT"):
            pytest.skip("defina GOOGLE_CLOUD_PROJECT (e autentique via ADC)")
        try:
            importlib.import_module("google.genai")
        except ImportError:
            pytest.skip("SDK ausente: pip install 'jangada-ai[gemini]'")
        model = os.environ.get("VERTEX_MODEL", "gemini-2.5-flash")
        return LLM("vertex", model)

    if provider == "deepseek":
        if not os.environ.get("DEEPSEEK_API_KEY"):
            pytest.skip("defina DEEPSEEK_API_KEY")
        try:
            importlib.import_module("openai")
        except ImportError:
            pytest.skip("SDK ausente: pip install 'jangada-ai[openai]'")
        model = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4-flash")
        return LLM("deepseek", model)

    pytest.skip(f"provider novo desconhecido: {provider}")


def live_embedder(provider: str):
    """LLM real para embeddings (só openai/gemini/mistral). Modelo via env `<PROV>_EMBED_MODEL`."""
    if provider not in _EMBED_MODEL:
        pytest.skip(f"{provider} não faz embeddings")
    _guard(provider)
    from jangada_ai import LLM

    model = os.environ.get(f"{provider.upper()}_EMBED_MODEL", _EMBED_MODEL[provider])
    return LLM(provider, model)


def live_ocr(provider: str):
    """LLM real para OCR / Document AI (só mistral). Modelo via env `<PROV>_OCR_MODEL`."""
    if provider not in _OCR_MODEL:
        pytest.skip(f"{provider} não faz OCR")
    _guard(provider)
    from jangada_ai import LLM

    model = os.environ.get(f"{provider.upper()}_OCR_MODEL", _OCR_MODEL[provider])
    return LLM(provider, model)
