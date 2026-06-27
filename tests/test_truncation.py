"""Truncamento por max_tokens: finish_reason normalizado + TruncatedError no parse."""
from __future__ import annotations

import types

import pytest
from pydantic import BaseModel

from jangada_ai.errors import TruncatedError
from jangada_ai.message import Completion, Message
from jangada_ai.providers.base import Provider


class _Schema(BaseModel):
    a: int


# ----------------- helper _check_truncation -----------------

def test_check_truncation_levanta_em_length():
    comp = Completion(text="{", model="m", provider="openai",
                      usage={"output_tokens": 1024}, finish_reason="length")
    with pytest.raises(TruncatedError, match="truncada"):
        Provider._check_truncation(comp, "openai")


def test_check_truncation_passa_quando_stop():
    comp = Completion(text="{}", model="m", provider="openai", finish_reason="stop")
    Provider._check_truncation(comp, "openai")  # não levanta


# ----------------- normalização de finish_reason por adapter -----------------

def test_openai_completion_normaliza_length():
    from jangada_ai.providers.openai_compat import OpenAIProvider
    msg = types.SimpleNamespace(content="oi", tool_calls=None)
    choice = types.SimpleNamespace(message=msg, finish_reason="length")
    resp = types.SimpleNamespace(choices=[choice], usage=None)
    comp = OpenAIProvider(model="gpt-4o", api_key="x")._completion(resp)
    assert comp.finish_reason == "length"


def test_anthropic_completion_normaliza_max_tokens():
    from jangada_ai.providers.anthropic import AnthropicProvider
    resp = types.SimpleNamespace(content=[], usage=None, stop_reason="max_tokens")
    comp = AnthropicProvider(model="claude-sonnet-4-6", api_key="x")._completion(resp)
    assert comp.finish_reason == "length"


def test_gemini_completion_normaliza_max_tokens():
    from jangada_ai.providers.gemini import GeminiProvider
    cand = types.SimpleNamespace(finish_reason=types.SimpleNamespace(name="MAX_TOKENS"))
    resp = types.SimpleNamespace(candidates=[cand], usage_metadata=None,
                                 function_calls=None, text="{")
    comp = GeminiProvider(model="gemini-2.5-flash", api_key="x")._completion(resp)
    assert comp.finish_reason == "length"


# ----------------- e2e: parse trunca -> TruncatedError (antes do Pydantic) -----------------

def test_groq_parse_truncado_levanta_truncated_nao_validation():
    from jangada_ai.providers.openai_compat import GroqProvider
    prov = GroqProvider(model="llama-3.3-70b-versatile", api_key="x")
    msg = types.SimpleNamespace(content='{"a": 1', tool_calls=None)  # JSON cortado
    choice = types.SimpleNamespace(message=msg, finish_reason="length")
    usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=1024)
    resp = types.SimpleNamespace(choices=[choice], usage=usage)
    prov._client = types.SimpleNamespace(
        chat=types.SimpleNamespace(
            completions=types.SimpleNamespace(create=lambda **k: resp)))
    with pytest.raises(TruncatedError):
        prov.parse([Message("user", "x")], _Schema)
