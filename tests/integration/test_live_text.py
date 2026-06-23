"""Texto real: complete, parse (structured), stream e async — nos 4 providers."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from ._live import PROVIDERS, live_llm

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("provider", PROVIDERS)
def test_complete(provider):
    llm = live_llm(provider)
    comp = llm.complete("Responda apenas com a palavra: pong")
    assert "pong" in comp.text.lower()
    assert comp.usage  # tokens vieram normalizados


@pytest.mark.parametrize("provider", PROVIDERS)
def test_parse_structured(provider):
    class Pessoa(BaseModel):
        nome: str
        idade: int

    # parse() funciona em qualquer modelo: Groq cai p/ JSON Object mode quando o
    # modelo não tem json_schema (ex.: llama-3.3-70b).
    llm = live_llm(provider)
    p = llm.parse("Extraia os dados: João tem 30 anos.", Pessoa).parsed
    assert p.nome.lower().startswith("joão") or "joao" in p.nome.lower()
    assert p.idade == 30


@pytest.mark.parametrize("provider", PROVIDERS)
def test_stream(provider):
    llm = live_llm(provider)
    texto = "".join(llm.stream("Conte de 1 a 5, separado por vírgula."))
    assert texto.strip()


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_acomplete(provider):
    llm = live_llm(provider)
    comp = await llm.acomplete("Responda apenas: ok")
    assert comp.text.strip()


@pytest.mark.parametrize("provider", PROVIDERS)
def test_template_e_custo(provider):
    llm = live_llm(provider)
    comp = llm.complete("Diga olá em {{idioma}} (uma palavra).", idioma="francês")
    assert comp.text.strip()
    # custo é estimado a partir do usage; pode ser None se o modelo não tiver preço
    assert comp.cost is None or comp.cost >= 0
