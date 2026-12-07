"""Teto de custo (`max_cost`) no Agent e no Squad."""
from __future__ import annotations

import pytest

from jangada_ai import Agent, Squad
from jangada_ai.message import Completion, ToolCall


class ToolCostLLM:
    """Pede a tool `f` nas `n_tools` primeiras chamadas e depois responde.
    Cada chamada custa `cost` (`None` = modelo sem preço)."""

    def __init__(self, *, n_tools=99, cost=0.01, answer="fim", tool="f", args=None):
        self.n_tools, self._cost, self.answer = n_tools, cost, answer
        self.tool, self.args = tool, args or {}
        self.calls = 0

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.calls += 1
        if self.calls <= self.n_tools:
            c = Completion(text="parcial", model="m", provider="fake",
                           tool_calls=[ToolCall(id=f"c{self.calls}", name=self.tool,
                                                args=self.args)])
        else:
            c = Completion(text=self.answer, model="m", provider="fake")
        c.cost = self._cost
        return c

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)


executadas: list[str] = []


def f() -> str:
    "Tool de teste."
    executadas.append("f")
    return "ok"


@pytest.fixture(autouse=True)
def _limpa():
    executadas.clear()


# ----------------------------- Agent -----------------------------

def test_agent_para_ao_bater_no_teto_sem_executar_tools():
    llm = ToolCostLLM(cost=0.01)
    with pytest.warns(UserWarning, match="max_cost=0.025"):
        res = Agent(llm, tools=[f], max_cost=0.025).run("tarefa")
    assert res.stopped_by_budget is True
    assert res.stopped_by_limit is False
    assert llm.calls == 3                  # 0.01, 0.02, 0.03 >= 0.025
    assert len(executadas) == 2            # as tools da 3ª chamada não rodaram
    assert res.cost == pytest.approx(0.03)
    assert res.iterations == 3


async def test_agent_arun_para_ao_bater_no_teto():
    llm = ToolCostLLM(cost=0.01)
    with pytest.warns(UserWarning, match="max_cost"):
        res = await Agent(llm, tools=[f], max_cost=0.015).arun("tarefa")
    assert res.stopped_by_budget is True
    assert llm.calls == 2
    assert len(executadas) == 1


async def test_agent_astream_para_ao_bater_no_teto():
    llm = ToolCostLLM(cost=0.01)
    agente = Agent(llm, tools=[f], max_cost=0.01)
    with pytest.warns(UserWarning, match="max_cost"):
        texto = "".join([t async for t in agente.astream("tarefa")])
    assert texto == "parcial"
    assert agente.last_stream_result.stopped_by_budget is True
    assert executadas == []


def test_agent_resposta_final_nao_conta_como_parada():
    # a resposta final passa do teto, mas não há tool pendente: não é parada
    llm = ToolCostLLM(n_tools=1, cost=0.01)
    res = Agent(llm, tools=[f], max_cost=0.015).run("tarefa")
    assert res.stopped_by_budget is False
    assert res.text == "fim"


def test_agent_sem_preco_nao_conta_no_teto():
    llm = ToolCostLLM(n_tools=3, cost=None)
    res = Agent(llm, tools=[f], max_cost=0.0001).run("tarefa")
    assert res.stopped_by_budget is False
    assert res.cost_complete is False
    assert len(executadas) == 3


def test_agent_sem_max_cost_mantem_comportamento():
    llm = ToolCostLLM(n_tools=2, cost=10.0)
    res = Agent(llm, tools=[f]).run("tarefa")
    assert res.stopped_by_budget is False
    assert res.text == "fim"


def test_max_cost_negativo_levanta():
    with pytest.raises(ValueError, match="max_cost"):
        Agent(ToolCostLLM(), max_cost=-1)
    with pytest.raises(ValueError, match="max_cost"):
        Squad([Agent(ToolCostLLM())], max_cost=-0.5)


# ----------------------------- Squad sequencial -----------------------------

def test_squad_sequencial_pula_agentes_depois_do_teto():
    a1, a2 = ToolCostLLM(n_tools=0, cost=0.05), ToolCostLLM(n_tools=0, cost=0.05)
    res = Squad([Agent(a1, role="A"), Agent(a2, role="B")], max_cost=0.04).run("t")
    assert res.stopped_by_budget is True
    assert a2.calls == 0
    assert list(res.outputs) == ["A"]


async def test_squad_sequencial_async_repassa_o_restante():
    a1 = ToolCostLLM(n_tools=0, cost=0.25)
    a2 = ToolCostLLM(cost=0.125)                # pede tool para sempre
    b = Agent(a2, role="B", tools=[f])
    with pytest.warns(UserWarning, match="max_cost"):
        res = await Squad([Agent(a1, role="A"), b], max_cost=0.5).arun("t")
    assert res.stopped_by_budget is True
    assert a2.calls == 2                        # 0.25 + 0.125 + 0.125 = 0.5
    assert res.cost == pytest.approx(0.5)
    assert b.max_cost is None                   # o agente original não muda


def test_squad_sem_teto_roda_todos():
    a1, a2 = ToolCostLLM(n_tools=0, cost=1.0), ToolCostLLM(n_tools=0, cost=1.0)
    res = Squad([Agent(a1, role="A"), Agent(a2, role="B")]).run("t")
    assert res.stopped_by_budget is False
    assert list(res.outputs) == ["A", "B"]


# ----------------------------- Squad hierárquico -----------------------------

def test_squad_hierarquico_recusa_delegacao_com_teto_esgotado():
    membro_llm = ToolCostLLM(n_tools=0, cost=0.05)
    gerente_llm = ToolCostLLM(n_tools=2, cost=0.001, tool="delegar_para_especialista",
                              args={"tarefa": "x"})
    squad = Squad([Agent(membro_llm, role="Especialista")],
                  manager=Agent(gerente_llm, role="Gerente"), max_cost=0.03)
    with pytest.warns(UserWarning, match="max_cost"):
        res = squad.run("objetivo")
    # 1ª delegação roda (0.05); o gerente para no passo seguinte, que já passou do teto
    assert membro_llm.calls == 1
    assert res.stopped_by_budget is True


async def test_squad_hierarquico_async_recusa_delegacao():
    membro_llm = ToolCostLLM(n_tools=0, cost=0.05)

    class GerenteLLM(ToolCostLLM):
        def complete(self, prompt, *, history=None, **kw):
            self.calls += 1
            if self.calls == 1:
                # duas delegações no mesmo passo: a 2ª encontra o teto esgotado
                c = Completion(text="", model="m", provider="fake", tool_calls=[
                    ToolCall(id="a", name="delegar_para_especialista", args={"tarefa": "1"}),
                    ToolCall(id="b", name="delegar_para_especialista", args={"tarefa": "2"}),
                ])
            else:
                c = Completion(text="consolidado", model="m", provider="fake")
            c.cost = 0.0
            return c

    gerente_llm = GerenteLLM()
    squad = Squad([Agent(membro_llm, role="Especialista")],
                  manager=Agent(gerente_llm, role="Gerente"), max_cost=0.03)
    res = await squad.arun("objetivo")
    assert membro_llm.calls == 1
    assert res.stopped_by_budget is True
    assert res.text == "consolidado"
