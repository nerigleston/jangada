"""Smoke de integração dos providers novos (Azure OpenAI, AWS Bedrock, Vertex AI).

Chat curto + structured + async por provider. Cada caso PULA (skip) sem a
credencial/config — seguro de rodar com só o que você tem. Usado pelo workflow
agendado `smoke-providers.yml`.
"""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from ._live import NEW_PROVIDERS, live_new_llm

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("provider", NEW_PROVIDERS)
def test_complete(provider):
    llm = live_new_llm(provider)
    comp = llm.complete("Responda apenas com a palavra: pong")
    assert "pong" in comp.text.lower()
    assert comp.usage


@pytest.mark.parametrize("provider", NEW_PROVIDERS)
def test_parse_structured(provider):
    class Pessoa(BaseModel):
        nome: str
        idade: int

    llm = live_new_llm(provider)
    p = llm.parse("Extraia os dados: João tem 30 anos.", Pessoa).parsed
    assert "joão" in p.nome.lower() or "joao" in p.nome.lower()
    assert p.idade == 30


@pytest.mark.parametrize("provider", NEW_PROVIDERS)
async def test_acomplete(provider):
    llm = live_new_llm(provider)
    comp = await llm.acomplete("Responda apenas: ok")
    assert comp.text.strip()
