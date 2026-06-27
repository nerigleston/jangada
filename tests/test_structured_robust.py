"""Structured output robusto: coerção de `.parsed` (None->valida do texto) e
failover quando o JSON não casa com o schema (OutputValidationError)."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from jangada_ai import LLM
from jangada_ai.errors import DEFAULT_FAILOVER, TRANSIENT, OutputValidationError
from jangada_ai.message import Completion
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register


class Pessoa(BaseModel):
    nome: str
    idade: int


def _make(nome: str, *, parsed=None, text="", raise_val=False):
    class P(Provider):
        def _build_client(self):
            return None

        def _build_async_client(self):
            return None

        def complete(self, messages, **o):
            return Completion(text="ok", model=self.model, provider=self.name)

        async def acomplete(self, messages, **o):
            return self.complete(messages)

        def parse(self, messages, schema, **o):
            if raise_val:
                schema.model_validate({})  # levanta ValidationError (faltam campos)
            return Completion(text=text, model=self.model, provider=self.name, parsed=parsed)

        async def aparse(self, messages, schema, **o):
            return self.parse(messages, schema)

        def stream(self, messages, **o):
            yield "ok"

        async def astream(self, messages, **o):
            yield "ok"

    P.name = nome
    register(nome, lambda: P)
    return P


def test_classificacao_failover_nao_transient():
    # OutputValidationError: tenta o próximo modelo, mas NÃO repete o mesmo.
    assert OutputValidationError in DEFAULT_FAILOVER
    assert OutputValidationError not in TRANSIENT


def test_coercao_parsed_none_valida_do_texto():
    _make("p_coerce", parsed=None, text='{"nome": "Ana", "idade": 30}')
    comp = LLM("p_coerce", "m").parse("x", Pessoa)
    assert isinstance(comp.parsed, Pessoa) and comp.parsed.nome == "Ana"


def test_json_invalido_dispara_fallback():
    _make("p_bad", parsed=None, text='{"nome": "x"}')      # falta idade -> inválido
    _make("p_good", parsed=Pessoa(nome="Bia", idade=4), text="")
    llm = LLM("p_bad", "m").with_fallback(LLM("p_good", "m"))
    comp = llm.parse("x", Pessoa)
    assert comp.parsed.nome == "Bia"                        # caiu para o modelo bom


def test_json_invalido_sem_fallback_levanta_outputvalidation():
    _make("p_only_bad", parsed=None, text='{"nome": "x"}')
    with pytest.raises(OutputValidationError):
        LLM("p_only_bad", "m").parse("x", Pessoa)


def test_adapter_que_levanta_validationerror_tambem_faz_fallback():
    _make("p_raise", raise_val=True)
    _make("p_good2", parsed=Pessoa(nome="Léo", idade=7))
    llm = LLM("p_raise", "m").with_fallback(LLM("p_good2", "m"))
    assert llm.parse("x", Pessoa).parsed.nome == "Léo"


async def test_async_coercao_e_fallback():
    _make("p_bad_a", parsed=None, text="{}")
    _make("p_good_a", parsed=Pessoa(nome="Ana", idade=1))
    llm = LLM("p_bad_a", "m").with_fallback(LLM("p_good_a", "m"))
    comp = await llm.aparse("x", Pessoa)
    assert comp.parsed.nome == "Ana"
