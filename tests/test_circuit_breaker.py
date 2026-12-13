"""Circuit breaker por candidato do fallback (CircuitBreaker / LLM(circuit_breaker=))."""
from __future__ import annotations

import pytest

from jangada_ai import LLM, CircuitBreaker
from jangada_ai.errors import AuthError, CircuitOpenError, RateLimitError, ServerError
from jangada_ai.message import Completion
from jangada_ai.providers.registry import register

from .conftest import FakeProvider


class Relogio:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _provider(nome: str, chamadas: list, falha: dict):
    """Provider fake que falha com `falha['erro']` enquanto ele não for None."""

    class P(FakeProvider):
        name = nome

        def _go(self):
            chamadas.append(self.model)
            if falha.get("erro") is not None:
                raise falha["erro"]("fora do ar", provider=nome)
            return Completion(text=f"ok:{self.model}", model=self.model, provider=nome)

        def complete(self, messages, **o):
            return self._go()

        async def acomplete(self, messages, **o):
            return self._go()

        def stream(self, messages, **o):
            self._go()
            yield "tok"

        async def astream(self, messages, **o):
            self._go()
            yield "tok"

    register(nome, lambda: P)


@pytest.fixture
def cenario():
    chamadas: list = []
    falha = {"erro": ServerError}
    _provider("cb_ruim", chamadas, falha)
    _provider("cb_bom", [], {})
    relogio = Relogio()
    cb = CircuitBreaker(failures=2, cooldown=10, clock=relogio)
    llm = LLM("cb_ruim", "m1", max_retries=0, circuit_breaker=cb,
              fallbacks=[LLM("cb_bom", "m2", max_retries=0)])
    return llm, cb, relogio, chamadas, falha


def test_abre_depois_de_n_falhas_e_pula_o_candidato(cenario):
    llm, cb, _, chamadas, _ = cenario
    assert llm.complete("oi").text == "ok:m2"
    assert cb.state("cb_ruim:m1") == "closed"
    assert llm.complete("oi").text == "ok:m2"
    assert cb.state("cb_ruim:m1") == "open"
    assert len(chamadas) == 2
    # aberto: vai direto ao fallback, sem chamar o principal
    assert llm.complete("oi").text == "ok:m2"
    assert len(chamadas) == 2


def test_meio_aberto_sucesso_fecha_e_falha_reabre(cenario):
    llm, cb, relogio, chamadas, falha = cenario
    llm.complete("a"), llm.complete("b")
    relogio.t = 10
    assert cb.state("cb_ruim:m1") == "half_open"
    llm.complete("c")  # testa e falha de novo -> reabre na hora
    assert len(chamadas) == 3
    assert cb.state("cb_ruim:m1") == "open"
    relogio.t = 20
    falha["erro"] = None
    assert llm.complete("d").text == "ok:m1"
    assert cb.state("cb_ruim:m1") == "closed"


async def test_async_mesmo_comportamento(cenario):
    llm, cb, _, chamadas, _ = cenario
    await llm.acomplete("a")
    await llm.acomplete("b")
    assert (await llm.acomplete("c")).text == "ok:m2"
    assert len(chamadas) == 2
    assert cb.state("cb_ruim:m1") == "open"


def test_stream_e_astream_respeitam_o_circuito(cenario):
    llm, cb, _, chamadas, _ = cenario
    assert list(llm.stream("a")) == ["tok"]
    assert list(llm.stream("b")) == ["tok"]
    assert cb.state("cb_ruim:m1") == "open"
    assert list(llm.stream("c")) == ["tok"]
    assert len(chamadas) == 2


async def test_astream_pula_candidato_aberto(cenario):
    llm, cb, _, chamadas, _ = cenario
    for _ in range(3):
        assert [t async for t in llm.astream("x")] == ["tok"]
    assert len(chamadas) == 2


def test_todos_abertos_levanta_circuit_open_sem_chamar(cenario):
    _, _, relogio, chamadas, _ = cenario
    cb = CircuitBreaker(failures=1, cooldown=5, clock=relogio)
    llm = LLM("cb_ruim", "m1", max_retries=0, circuit_breaker=cb)
    with pytest.raises(ServerError):
        llm.complete("a")
    with pytest.raises(CircuitOpenError) as ei:
        llm.complete("b")
    assert "cb_ruim:m1" in str(ei.value)
    assert len(chamadas) == 1


async def test_todos_abertos_async(cenario):
    _, _, relogio, chamadas, _ = cenario
    llm = LLM("cb_ruim", "m1", max_retries=0, circuit_breaker=CircuitBreaker(1, 5, clock=relogio))
    with pytest.raises(ServerError):
        await llm.acomplete("a")
    with pytest.raises(CircuitOpenError):
        await llm.acomplete("b")


def test_erro_fora_de_count_on_nao_conta():
    chamadas: list = []
    _provider("cb_auth", chamadas, {"erro": AuthError})
    cb = CircuitBreaker(failures=1)
    llm = LLM("cb_auth", "m", max_retries=0, circuit_breaker=cb)
    for _ in range(3):
        with pytest.raises(AuthError):
            llm.complete("x")
    assert cb.state("cb_auth:m") == "closed"
    assert len(chamadas) == 3


def test_retries_contam_como_uma_falha(monkeypatch):
    import jangada_ai.client as client_mod
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: None)
    chamadas: list = []
    _provider("cb_rl", chamadas, {"erro": RateLimitError})
    cb = CircuitBreaker(failures=2)
    llm = LLM("cb_rl", "m", max_retries=2, circuit_breaker=cb)
    with pytest.raises(RateLimitError):
        llm.complete("x")
    assert len(chamadas) == 3
    assert cb.state("cb_rl:m") == "closed"


def test_true_cria_breaker_padrao_e_name_separa_chaves():
    llm = LLM("fake", "m", circuit_breaker=True)
    assert isinstance(llm.circuit_breaker, CircuitBreaker)
    assert llm.circuit_breaker.failures == 3
    a, b = LLM("fake", "m", name="chave-a"), LLM("fake", "m", name="chave-b")
    assert CircuitBreaker.key_for(a) != CircuitBreaker.key_for(b)


def test_breaker_do_candidato_vence_o_do_principal(cenario):
    _, _, relogio, _, _ = cenario
    _provider("cb_ruim2", [], {"erro": ServerError})
    proprio = CircuitBreaker(failures=1, cooldown=10, clock=relogio)
    geral = CircuitBreaker(failures=5, cooldown=10, clock=relogio)
    ruim = LLM("cb_ruim", "m1", max_retries=0, circuit_breaker=proprio)
    llm = LLM("cb_ruim2", "p", max_retries=0, circuit_breaker=geral, fallbacks=[ruim])
    with pytest.raises(ServerError):
        llm.complete("x")
    assert proprio.state("cb_ruim:m1") == "open"
    assert geral.state("cb_ruim:m1") == "closed"
    assert geral.state("cb_ruim2:p") == "closed"


def test_validacao_e_reset():
    with pytest.raises(ValueError):
        CircuitBreaker(failures=0)
    with pytest.raises(ValueError):
        CircuitBreaker(cooldown=-1)
    cb = CircuitBreaker(failures=1)
    cb.record_failure("p:m", ServerError("x"))
    assert cb.state("p:m") == "open" and cb.retry_in("p:m") > 0
    cb.reset("p:m")
    assert cb.state("p:m") == "closed" and cb.retry_in("p:m") == 0
    cb.record_failure("p:m")
    cb.reset()
    assert cb.allow("p:m")
