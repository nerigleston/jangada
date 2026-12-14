"""Teto de gasto por janela (Budget / LLM(budget=))."""
from __future__ import annotations

import contextvars
from datetime import datetime, timezone

import pytest

from jangada_ai import LLM, Budget
from jangada_ai import client as client_mod
from jangada_ai.errors import BudgetExceededError, DEFAULT_FAILOVER, TRANSIENT
from jangada_ai.message import Completion, StreamEvent
from jangada_ai.providers.registry import register

from .conftest import FakeProvider


class Relogio:
    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


chamadas: list[str] = []


class Pago(FakeProvider):
    name = "bud_fake"

    def _go(self, messages):
        chamadas.append(self.model)
        return Completion(text="ok", model=self.model, provider="bud_fake",
                          usage={"input_tokens": 10, "output_tokens": 5})

    def complete(self, messages, **o):
        return self._go(messages)

    async def acomplete(self, messages, **o):
        return self._go(messages)

    def parse(self, messages, schema, **o):
        c = self._go(messages)
        c.parsed = schema(x=1)
        return c

    async def aparse(self, messages, schema, **o):
        return self.parse(messages, schema)

    def stream(self, messages, **o):
        chamadas.append(self.model)
        yield "tok"

    async def astream(self, messages, **o):
        chamadas.append(self.model)
        yield "tok"

    def stream_events(self, messages, **o):
        yield StreamEvent("text", text="ok")
        yield StreamEvent("done", completion=self._go(messages))

    async def astream_events(self, messages, **o):
        yield StreamEvent("text", text="ok")
        yield StreamEvent("done", completion=self._go(messages))


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    chamadas.clear()
    register("bud_fake", lambda: Pago)
    # cada chamada custa US$ 0,01 (o modelo fake não tem preço na tabela)
    monkeypatch.setattr(client_mod, "compute_cost", lambda *a, **k: 0.01)


def _llm(budget, **kw):
    return LLM("bud_fake", "m1", max_retries=0, budget=budget, **kw)


# ----------------------------- Budget puro -----------------------------

def test_validacao():
    with pytest.raises(ValueError):
        Budget(0)
    with pytest.raises(ValueError):
        Budget(-1)
    with pytest.raises(ValueError):
        Budget(True)
    with pytest.raises(ValueError):
        Budget(1, per="ano")


def test_soma_e_restante():
    b = Budget(0.05)
    b.add(0.02)
    b.add(None)  # sem preço não conta
    b.add(0.01)
    assert b.spent() == pytest.approx(0.03)
    assert b.remaining() == pytest.approx(0.02)
    assert not b.exceeded()
    b.add(0.02)
    assert b.exceeded()
    with pytest.raises(BudgetExceededError, match="Teto de gasto atingido"):
        b.check()
    assert b.resets_in() is None


def test_janela_diaria_zera():
    r = Relogio(datetime(2026, 12, 14, 23, 0, tzinfo=timezone.utc).timestamp())
    b = Budget(0.01, per="day", clock=r)
    b.add(0.01)
    assert b.exceeded()
    assert b.resets_in() == pytest.approx(3600)
    with pytest.raises(BudgetExceededError, match="zera em 3600s"):
        b.check()
    r.t += 3600  # meia-noite UTC
    assert b.spent() == 0
    b.check()


def test_janela_semana_e_mes():
    seg = datetime(2026, 12, 14, tzinfo=timezone.utc).timestamp()  # segunda-feira
    r = Relogio(seg + 86400 * 6 + 3599)  # domingo 00:59:59
    b = Budget(1, per="week", clock=r)
    b.add(1)
    assert b.exceeded()
    assert b.resets_in() == pytest.approx(86400 - 3599)
    r.t = seg + 86400 * 7  # segunda seguinte
    assert not b.exceeded()

    r2 = Relogio(datetime(2026, 12, 31, 12, tzinfo=timezone.utc).timestamp())
    m = Budget(1, per="month", clock=r2)
    m.add(1)
    assert m.resets_in() == pytest.approx(12 * 3600)
    r2.t = datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp()
    assert m.spent() == 0


def test_por_chave_e_reset():
    atual = contextvars.ContextVar("user", default=None)
    b = Budget(0.02, key=atual.get)
    tok = atual.set("ana")
    b.add(0.02)
    assert b.exceeded()
    atual.reset(tok)
    assert not b.exceeded()  # global separado
    assert b.spent("ana") == pytest.approx(0.02)
    with pytest.raises(BudgetExceededError, match="'ana'"):
        b.check("ana")
    b.reset("ana")
    assert b.spent("ana") == 0
    b.add(0.01, "bia")
    b.reset()
    assert b.spent("bia") == 0


def test_fora_do_failover():
    assert not issubclass(BudgetExceededError, TRANSIENT)
    assert not issubclass(BudgetExceededError, DEFAULT_FAILOVER)


# ----------------------------- no LLM -----------------------------

def test_llm_barra_depois_do_teto():
    llm = _llm(Budget(0.02))
    llm.complete("a")
    llm.complete("b")
    assert llm.budget.spent() == pytest.approx(0.02)
    with pytest.raises(BudgetExceededError):
        llm.complete("c")
    assert chamadas == ["m1", "m1"]  # a 3ª não foi ao provider


async def test_llm_async_barra_depois_do_teto():
    llm = _llm(Budget(0.02))
    await llm.acomplete("a")
    await llm.acomplete("b")
    with pytest.raises(BudgetExceededError):
        await llm.acomplete("c")
    assert len(chamadas) == 2


def test_numero_vira_budget_sem_janela():
    llm = _llm(0.01)
    assert isinstance(llm.budget, Budget) and llm.budget.per is None
    llm.complete("a")
    with pytest.raises(BudgetExceededError):
        llm.complete("b")


def test_parse_conta():
    from pydantic import BaseModel

    class M(BaseModel):
        x: int

    llm = _llm(Budget(0.01))
    assert llm.parse("a", M).parsed.x == 1
    with pytest.raises(BudgetExceededError):
        llm.parse("b", M)


async def test_aparse_conta():
    from pydantic import BaseModel

    class M(BaseModel):
        x: int

    llm = _llm(Budget(0.01))
    await llm.aparse("a", M)
    with pytest.raises(BudgetExceededError):
        await llm.aparse("b", M)


def test_sem_preco_nao_conta(monkeypatch):
    monkeypatch.setattr(client_mod, "compute_cost", lambda *a, **k: None)
    llm = _llm(Budget(0.01))
    for _ in range(3):
        llm.complete("a")
    assert llm.budget.spent() == 0


def test_stream_texto_barra_mas_nao_soma():
    b = Budget(0.01)
    llm = _llm(b)
    assert "".join(llm.stream("a")) == "tok"
    assert b.spent() == 0
    b.add(0.01)
    with pytest.raises(BudgetExceededError):
        llm.stream("b")


async def test_astream_texto_barra():
    b = Budget(0.01)
    b.add(0.01)
    llm = _llm(b)
    with pytest.raises(BudgetExceededError):
        async for _ in llm.astream("a"):
            pass
    assert chamadas == []


def test_stream_complete_soma_no_done():
    llm = _llm(Budget(0.01))
    evs = list(llm.stream_complete("a"))
    assert evs[-1].type == "done"
    assert llm.budget.spent() == pytest.approx(0.01)
    with pytest.raises(BudgetExceededError):
        list(llm.stream_complete("b"))


async def test_astream_complete_soma_no_done():
    llm = _llm(Budget(0.01))
    async for _ in llm.astream_complete("a"):
        pass
    assert llm.budget.spent() == pytest.approx(0.01)
    with pytest.raises(BudgetExceededError):
        async for _ in llm.astream_complete("b"):
            pass


def test_budget_compartilhado_entre_llms_e_clones():
    b = Budget(0.02)
    a = _llm(b)
    c = LLM("bud_fake", "m2", max_retries=0, budget=b)
    a.complete("x")
    a.with_params(temperature=0.1).complete("y")  # clone compartilha o budget
    with pytest.raises(BudgetExceededError):
        c.complete("z")


def test_cache_hit_nao_e_barrado():
    from jangada_ai import ExactCache

    llm = _llm(Budget(0.01), cache=ExactCache())
    llm.complete("a")
    assert llm.complete("a").text == "ok"  # veio do cache, sem custo
    with pytest.raises(BudgetExceededError):
        llm.complete("b")
