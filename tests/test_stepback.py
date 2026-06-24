"""Testes do step-back prompting (jangada/stepback.py)."""
from __future__ import annotations

import asyncio

from jangada_ai import LLM, astep_back, step_back
from jangada_ai.message import Completion
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register
from jangada_ai.stepback import _build_prompt, _extract, _StepBack


# ----------------- montagem do prompt -----------------

def test_prompt_padrao_interpola_a_query():
    out = _build_prompt("Como troco a senha?", prompt=None, instructions=None)
    assert "Como troco a senha?" in out
    assert "step-back" in out.lower()


def test_instructions_acrescenta_ao_prompt_padrao():
    out = _build_prompt("X", prompt=None, instructions="Responda em inglês.")
    assert "X" in out
    assert "Responda em inglês." in out


def test_prompt_sobrescreve_mas_instructions_soma():
    out = _build_prompt("X", prompt="Pergunta base.", instructions="Extra.")
    assert out.startswith("Pergunta base.")
    assert "Extra." in out
    assert "step-back" not in out.lower()  # prompt padrão foi substituído


# ----------------- extração tolerante -----------------

def test_extract_usa_structured_output():
    comp = Completion(text="{}", model="m", provider="p",
                      parsed=_StepBack(pergunta="Pergunta ampla"))
    assert _extract(comp, "original") == "Pergunta ampla"


def test_extract_cai_no_texto_cru_sem_parsed():
    comp = Completion(text="  texto cru  ", model="m", provider="p", parsed=None)
    assert _extract(comp, "original") == "texto cru"


def test_extract_cai_na_query_quando_tudo_vazio():
    comp = Completion(text="", model="m", provider="p", parsed=None)
    assert _extract(comp, "minha query") == "minha query"


# ----------------- integração com LLM (provider fake) -----------------

class _StepBackProvider(Provider):
    name = "fakestepback"

    def _build_client(self): return None
    def _build_async_client(self): return None

    def parse(self, messages, schema, **o):
        parsed = schema.model_validate({"pergunta": "Quais princípios gerais regem X?"})
        return Completion(text="{}", model=self.model, provider=self.name, parsed=parsed)

    def complete(self, *a, **k): ...
    async def acomplete(self, *a, **k): ...
    async def aparse(self, messages, schema, **o): return self.parse(messages, schema, **o)
    def stream(self, *a, **k): yield ""
    async def astream(self, *a, **k): yield ""


def test_step_back_end_to_end():
    register("fakestepback", lambda: _StepBackProvider)
    llm = LLM("fakestepback", "m")
    ampla = step_back(llm, "Como mudar de provider sem reescrever o código?")
    assert ampla == "Quais princípios gerais regem X?"


def test_astep_back_end_to_end():
    register("fakestepback", lambda: _StepBackProvider)
    llm = LLM("fakestepback", "m")
    ampla = asyncio.run(astep_back(llm, "Como mudar de provider?"))
    assert ampla == "Quais princípios gerais regem X?"
