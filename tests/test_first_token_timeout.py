"""Prazo para o 1º pedaço do stream (LLM(first_token_timeout=))."""
from __future__ import annotations

import asyncio
import time

import pytest

from jangada_ai import LLM, CircuitBreaker
from jangada_ai.errors import APITimeoutError
from jangada_ai.message import Completion, StreamEvent
from jangada_ai.providers.registry import register

from .conftest import FakeProvider

LENTO = 0.5  # o provider "travado" demora isto até o 1º pedaço
PRAZO = 0.05


def _registra(nome: str, demora: float, chamadas: list):
    class P(FakeProvider):
        name = nome

        def stream(self, messages, **o):
            chamadas.append(self.model)
            time.sleep(demora)
            yield f"a:{self.model}"
            yield "b"

        async def astream(self, messages, **o):
            chamadas.append(self.model)
            await asyncio.sleep(demora)
            yield f"a:{self.model}"
            yield "b"

        def stream_events(self, messages, **o):
            chamadas.append(self.model)
            time.sleep(demora)
            yield StreamEvent("text", text=f"a:{self.model}")
            yield StreamEvent("done", completion=Completion(text=f"a:{self.model}", model=self.model, provider=nome))

        async def astream_events(self, messages, **o):
            chamadas.append(self.model)
            await asyncio.sleep(demora)
            yield StreamEvent("text", text=f"a:{self.model}")
            yield StreamEvent("done", completion=Completion(text=f"a:{self.model}", model=self.model, provider=nome))

    register(nome, lambda: P)


@pytest.fixture
def chamadas():
    lista: list = []
    _registra("ftt_lento", LENTO, lista)
    _registra("ftt_rapido", 0, lista)
    return lista


async def _coleta(agen):
    return [x async for x in agen]


def test_sem_prazo_espera_o_provider(chamadas):
    llm = LLM("ftt_lento", "m1", max_retries=0)
    assert llm.first_token_timeout is None
    assert "".join(llm.stream("oi")) == "a:m1b"


def test_valida_prazo():
    with pytest.raises(ValueError):
        LLM("fake", "m", first_token_timeout=0)
    with pytest.raises(ValueError):
        LLM("fake", "m", first_token_timeout=-1)


def test_estouro_vira_api_timeout_sync_e_async(chamadas):
    llm = LLM("ftt_lento", "m1", max_retries=0, first_token_timeout=PRAZO)
    t0 = time.perf_counter()
    with pytest.raises(APITimeoutError, match="first_token_timeout"):
        list(llm.stream("oi"))
    assert time.perf_counter() - t0 < LENTO
    with pytest.raises(APITimeoutError) as info:
        asyncio.run(_coleta(llm.astream("oi")))
    assert info.value.provider == "ftt_lento"


def test_estouro_faz_fallback_sync_e_async(chamadas):
    llm = LLM("ftt_lento", "m1", max_retries=0, first_token_timeout=PRAZO,
              fallbacks=[LLM("ftt_rapido", "m2", max_retries=0)])
    assert "".join(llm.stream("oi")) == "a:m2b"
    assert asyncio.run(_coleta(llm.astream("oi"))) == ["a:m2", "b"]
    assert chamadas == ["m1", "m2", "m1", "m2"]


def test_estouro_repete_antes_do_fallback(chamadas):
    llm = LLM("ftt_lento", "m1", max_retries=1, backoff_base=0, first_token_timeout=PRAZO,
              fallbacks=[LLM("ftt_rapido", "m2", max_retries=0)])
    assert "".join(llm.stream("oi")) == "a:m2b"
    assert chamadas == ["m1", "m1", "m2"]


def test_prazo_do_candidato_vence(chamadas):
    # o fallback lento tem prazo próprio maior que a demora: espera por ele
    llm = LLM("ftt_rapido", "m1", max_retries=0, first_token_timeout=PRAZO)
    llm.provider.stream = lambda messages, **o: (_ for _ in ()).throw(APITimeoutError("x"))
    lento = LLM("ftt_lento", "m2", max_retries=0, first_token_timeout=5)
    llm.fallbacks = [lento]
    assert "".join(llm.stream("oi")) == "a:m2b"


def test_fallback_sem_prazo_herda_o_do_llm(chamadas):
    llm = LLM("ftt_rapido", "m0", max_retries=0, first_token_timeout=PRAZO,
              fallbacks=[LLM("ftt_lento", "m1", max_retries=0)])
    llm.provider.stream = lambda messages, **o: (_ for _ in ()).throw(APITimeoutError("x"))
    with pytest.raises(APITimeoutError, match="first_token_timeout"):
        list(llm.stream("oi"))


def test_stream_complete_sync_e_async(chamadas):
    llm = LLM("ftt_lento", "m1", max_retries=0, first_token_timeout=PRAZO,
              fallbacks=[LLM("ftt_rapido", "m2", max_retries=0)])
    evs = list(llm.stream_complete("oi"))
    assert evs[0].text == "a:m2" and evs[-1].completion.text == "a:m2"
    evs = asyncio.run(_coleta(llm.astream_complete("oi")))
    assert evs[-1].type == "done" and evs[-1].completion.model == "m2"


def test_stream_complete_sem_fallback_levanta(chamadas):
    llm = LLM("ftt_lento", "m1", max_retries=0, first_token_timeout=PRAZO)
    with pytest.raises(APITimeoutError):
        list(llm.stream_complete("oi"))
    with pytest.raises(APITimeoutError):
        asyncio.run(_coleta(llm.astream_complete("oi")))


def test_prazo_vale_so_para_o_primeiro_pedaco(chamadas):
    class Devagar(FakeProvider):
        name = "ftt_meio"

        def stream(self, messages, **o):
            yield "a"
            time.sleep(0.15)
            yield "b"

        async def astream(self, messages, **o):
            yield "a"
            await asyncio.sleep(0.15)
            yield "b"

    register("ftt_meio", lambda: Devagar)
    llm = LLM("ftt_meio", "m", max_retries=0, first_token_timeout=PRAZO)
    assert "".join(llm.stream("oi")) == "ab"
    assert asyncio.run(_coleta(llm.astream("oi"))) == ["a", "b"]


def test_erro_do_provider_antes_do_prazo_sobe_normal(chamadas):
    from jangada_ai.errors import AuthError

    class Ruim(FakeProvider):
        name = "ftt_ruim"

        def stream(self, messages, **o):
            raise AuthError("chave", provider="ftt_ruim")
            yield  # pragma: no cover

    register("ftt_ruim", lambda: Ruim)
    llm = LLM("ftt_ruim", "m", max_retries=0, first_token_timeout=1)
    with pytest.raises(AuthError):
        list(llm.stream("oi"))


def test_estouro_conta_no_circuit_breaker(chamadas):
    cb = CircuitBreaker(failures=1, cooldown=60)
    llm = LLM("ftt_lento", "m1", max_retries=0, first_token_timeout=PRAZO, circuit_breaker=cb,
              fallbacks=[LLM("ftt_rapido", "m2", max_retries=0)])
    assert "".join(llm.stream("oi")) == "a:m2b"
    assert "".join(llm.stream("oi")) == "a:m2b"
    assert chamadas.count("m1") == 1  # circuito aberto: o lento foi pulado
