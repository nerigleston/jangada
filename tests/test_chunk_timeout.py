"""Prazo entre pedaços do stream (LLM(chunk_timeout=))."""
from __future__ import annotations

import asyncio
import time

import pytest

from jangada_ai import LLM, CircuitBreaker
from jangada_ai.errors import APITimeoutError
from jangada_ai.message import Completion, StreamEvent
from jangada_ai.providers.registry import register

from .conftest import FakeProvider

TRAVA = 0.5  # o provider "travado" fica isto sem mandar o 2º pedaço
PRAZO = 0.05


def _registra(nome: str, pausa: float, chamadas: list):
    class P(FakeProvider):
        name = nome

        def stream(self, messages, **o):
            chamadas.append(self.model)
            yield "a"
            time.sleep(pausa)
            yield "b"

        async def astream(self, messages, **o):
            chamadas.append(self.model)
            yield "a"
            await asyncio.sleep(pausa)
            yield "b"

        def stream_events(self, messages, **o):
            chamadas.append(self.model)
            yield StreamEvent("text", text="a")
            time.sleep(pausa)
            yield StreamEvent("done", completion=Completion(text="a", model=self.model, provider=nome))

        async def astream_events(self, messages, **o):
            chamadas.append(self.model)
            yield StreamEvent("text", text="a")
            await asyncio.sleep(pausa)
            yield StreamEvent("done", completion=Completion(text="a", model=self.model, provider=nome))

    register(nome, lambda: P)


@pytest.fixture
def chamadas():
    lista: list = []
    _registra("ct_trava", TRAVA, lista)
    _registra("ct_ok", 0.01, lista)
    return lista


async def _coleta(agen, saida: list):
    async for x in agen:
        saida.append(x)


def test_sem_prazo_espera_o_provider(chamadas):
    llm = LLM("ct_trava", "m1", max_retries=0)
    assert llm.chunk_timeout is None
    assert "".join(llm.stream("oi")) == "ab"


def test_valida_prazo():
    with pytest.raises(ValueError):
        LLM("fake", "m", chunk_timeout=0)
    with pytest.raises(ValueError):
        LLM("fake", "m", chunk_timeout=-2)


def test_estouro_no_meio_sync(chamadas):
    llm = LLM("ct_trava", "m1", max_retries=0, chunk_timeout=PRAZO)
    recebidos: list = []
    t0 = time.perf_counter()
    with pytest.raises(APITimeoutError, match="chunk_timeout") as info:
        for tok in llm.stream("oi"):
            recebidos.append(tok)
    assert time.perf_counter() - t0 < TRAVA
    assert recebidos == ["a"]  # o 1º pedaço saiu; o erro vem depois dele
    assert info.value.provider == "ct_trava"


def test_estouro_no_meio_async(chamadas):
    llm = LLM("ct_trava", "m1", max_retries=0, chunk_timeout=PRAZO)
    recebidos: list = []
    with pytest.raises(APITimeoutError, match="chunk_timeout"):
        asyncio.run(_coleta(llm.astream("oi"), recebidos))
    assert recebidos == ["a"]


def test_sem_fallback_depois_do_primeiro_pedaco(chamadas):
    llm = LLM("ct_trava", "m1", max_retries=0, chunk_timeout=PRAZO,
              fallbacks=[LLM("ct_ok", "m2", max_retries=0)])
    with pytest.raises(APITimeoutError):
        list(llm.stream("oi"))
    assert chamadas == ["m1"]  # o texto já tinha saído: não repete nem cai para o fallback


def test_pedacos_dentro_do_prazo_passam(chamadas):
    llm = LLM("ct_ok", "m2", max_retries=0, chunk_timeout=0.5)
    assert "".join(llm.stream("oi")) == "ab"
    saida: list = []
    asyncio.run(_coleta(llm.astream("oi"), saida))
    assert saida == ["a", "b"]


def test_stream_complete_sync_e_async(chamadas):
    llm = LLM("ct_trava", "m1", max_retries=0, chunk_timeout=PRAZO)
    evs: list = []
    with pytest.raises(APITimeoutError, match="chunk_timeout"):
        for ev in llm.stream_complete("oi"):
            evs.append(ev)
    assert [e.type for e in evs] == ["text"]
    evs = []
    with pytest.raises(APITimeoutError, match="chunk_timeout"):
        asyncio.run(_coleta(llm.astream_complete("oi"), evs))
    assert [e.type for e in evs] == ["text"]


def test_stream_complete_dentro_do_prazo(chamadas):
    llm = LLM("ct_ok", "m2", max_retries=0, chunk_timeout=0.5)
    evs = list(llm.stream_complete("oi"))
    assert evs[-1].type == "done" and evs[-1].completion.text == "a"
    saida: list = []
    asyncio.run(_coleta(llm.astream_complete("oi"), saida))
    assert saida[-1].type == "done"


def test_prazo_do_candidato_vence(chamadas):
    # o fallback tem prazo próprio maior que a pausa: espera por ele
    llm = LLM("ct_ok", "m0", max_retries=0, chunk_timeout=PRAZO)
    llm.provider.stream = lambda messages, **o: (_ for _ in ()).throw(APITimeoutError("x"))
    llm.fallbacks = [LLM("ct_trava", "m1", max_retries=0, chunk_timeout=5)]
    assert "".join(llm.stream("oi")) == "ab"


def test_fallback_sem_prazo_herda_o_do_llm(chamadas):
    llm = LLM("ct_ok", "m0", max_retries=0, chunk_timeout=PRAZO,
              fallbacks=[LLM("ct_trava", "m1", max_retries=0)])
    llm.provider.stream = lambda messages, **o: (_ for _ in ()).throw(APITimeoutError("x"))
    with pytest.raises(APITimeoutError, match="chunk_timeout"):
        list(llm.stream("oi"))


def test_erro_do_provider_no_meio_sobe_normal(chamadas):
    from jangada_ai.errors import ServerError

    class Quebra(FakeProvider):
        name = "ct_quebra"

        def stream(self, messages, **o):
            yield "a"
            raise ServerError("caiu", provider="ct_quebra")

    register("ct_quebra", lambda: Quebra)
    llm = LLM("ct_quebra", "m", max_retries=0, chunk_timeout=1)
    with pytest.raises(ServerError):
        list(llm.stream("oi"))


def test_parar_de_consumir_nao_trava(chamadas):
    llm = LLM("ct_ok", "m2", max_retries=0, chunk_timeout=1)
    gen = llm.stream("oi")
    assert next(gen) == "a"
    gen.close()  # a thread que puxa os pedaços é avisada e fecha o gerador do provider


def test_estouro_conta_no_circuit_breaker(chamadas):
    cb = CircuitBreaker(failures=1, cooldown=60)
    llm = LLM("ct_trava", "m1", max_retries=0, chunk_timeout=PRAZO, circuit_breaker=cb,
              fallbacks=[LLM("ct_ok", "m2", max_retries=0)])
    with pytest.raises(APITimeoutError):
        list(llm.stream("oi"))
    assert "".join(llm.stream("oi")) == "ab"  # circuito aberto: vai direto ao fallback
    assert chamadas == ["m1", "m2"]


def test_chunk_e_first_token_juntos(chamadas):
    llm = LLM("ct_ok", "m2", max_retries=0, first_token_timeout=1, chunk_timeout=1)
    assert "".join(llm.stream("oi")) == "ab"
    saida: list = []
    asyncio.run(_coleta(llm.astream("oi"), saida))
    assert saida == ["a", "b"]
