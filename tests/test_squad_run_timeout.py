"""Prazo do time inteiro (`run_timeout`) no Squad."""
from __future__ import annotations

import asyncio
import time

import pytest

from jangada_ai import Agent, Squad
from jangada_ai.message import Completion, ToolCall


class LentoLLM:
    """LLM falso que demora `atraso` (s) e responde `texto` (sem tools)."""

    def __init__(self, texto: str, atraso: float = 0.0):
        self.texto = texto
        self.atraso = atraso
        self.calls = 0

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.calls += 1
        if self.atraso:
            time.sleep(self.atraso)
        return Completion(text=self.texto, model="m", provider="fake", cost=0.001)

    async def acomplete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.calls += 1
        if self.atraso:
            await asyncio.sleep(self.atraso)
        return Completion(text=self.texto, model="m", provider="fake", cost=0.001)


class GerenteLLM:
    """Gerente falso: 1º passo pede `n` delegações; depois responde."""

    def __init__(self, n: int = 1, atraso_final: float = 0.0):
        self.n = n
        self.atraso_final = atraso_final
        self.calls = 0
        self.historicos: list[list] = []

    def _resp(self, history):
        self.calls += 1
        self.historicos.append(list(history or []))
        if self.calls == 1:
            return Completion(text="", model="m", provider="fake", tool_calls=[
                ToolCall(id=f"d{i}", name="delegar_para_especialista", args={"tarefa": str(i)})
                for i in range(self.n)])
        return Completion(text="consolidado", model="m", provider="fake")

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        c = self._resp(history)
        if self.calls > 1 and self.atraso_final:
            time.sleep(self.atraso_final)
        return c

    async def acomplete(self, prompt, *, system=None, history=None, tools=None, **kw):
        c = self._resp(history)
        if self.calls > 1 and self.atraso_final:
            await asyncio.sleep(self.atraso_final)
        return c


# ---------------- validação ----------------

@pytest.mark.parametrize("valor", [0, -1])
def test_run_timeout_invalido(valor):
    with pytest.raises(ValueError, match="run_timeout precisa ser maior que zero"):
        Squad([Agent(LentoLLM("a"))], run_timeout=valor)


def test_sem_prazo_nao_muda_nada():
    res = Squad([Agent(LentoLLM("a"), role="A"), Agent(LentoLLM("b"), role="B")]).run("t")
    assert res.text == "b"
    assert res.stopped_by_timeout is False


# ---------------- sequencial ----------------

def test_sequencial_para_e_pula_os_seguintes():
    a, b, c = LentoLLM("a"), LentoLLM("b", atraso=0.5), LentoLLM("c")
    squad = Squad([Agent(a, role="A"), Agent(b, role="B"), Agent(c, role="C")],
                  run_timeout=0.15)
    t0 = time.perf_counter()
    with pytest.warns(UserWarning, match="run_timeout"):
        res = squad.run("t")
    assert time.perf_counter() - t0 < 0.45
    assert res.stopped_by_timeout is True
    assert res.outputs["A"] == "a"
    assert c.calls == 0                      # C não rodou
    assert [s.role for s in res.steps] == ["A", "B"]


async def test_sequencial_async_cancela_e_pula():
    a, b, c = LentoLLM("a"), LentoLLM("b", atraso=5), LentoLLM("c")
    squad = Squad([Agent(a, role="A"), Agent(b, role="B"), Agent(c, role="C")],
                  run_timeout=0.1)
    t0 = time.perf_counter()
    with pytest.warns(UserWarning, match="run_timeout"):
        res = await squad.arun("t")
    assert time.perf_counter() - t0 < 1
    assert res.stopped_by_timeout is True
    assert c.calls == 0


def test_sequencial_prazo_do_agente_menor_vence_e_nao_muda_o_original():
    b = Agent(LentoLLM("b"), role="B", run_timeout=1)
    squad = Squad([Agent(LentoLLM("a"), role="A"), b], run_timeout=30)
    res = squad.run("t")
    assert res.stopped_by_timeout is False
    assert b.run_timeout == 1


def test_sequencial_agente_recebe_o_prazo_restante_sem_alterar_o_original():
    vistos: list[float | None] = []

    class Espiao(Agent):
        def run(self, *a, **kw):
            vistos.append(self.run_timeout)
            return super().run(*a, **kw)

    ag = Espiao(LentoLLM("a"), role="A")
    Squad([ag], run_timeout=10).run("t")
    assert ag.run_timeout is None
    assert vistos and 0 < vistos[0] <= 10


# ---------------- hierárquico ----------------

def test_hierarquico_gerente_para_no_prazo_do_time():
    membro = LentoLLM("parcial")
    gerente = GerenteLLM(atraso_final=0.5)
    squad = Squad([Agent(membro, role="Especialista")],
                  manager=Agent(gerente, role="Gerente"), run_timeout=0.15)
    with pytest.warns(UserWarning, match="run_timeout"):
        res = squad.run("objetivo")
    assert res.stopped_by_timeout is True
    assert membro.calls == 1
    assert res.cost == pytest.approx(0.001)   # a delegação que terminou entra na conta


async def test_hierarquico_async_delegacao_lenta_para_no_prazo():
    membro = LentoLLM("nunca", atraso=5)
    squad = Squad([Agent(membro, role="Especialista")],
                  manager=Agent(GerenteLLM(), role="Gerente"), run_timeout=0.1)
    t0 = time.perf_counter()
    with pytest.warns(UserWarning, match="run_timeout"):
        res = await squad.arun("objetivo")
    assert time.perf_counter() - t0 < 1
    assert res.stopped_by_timeout is True


@pytest.mark.parametrize("is_async", [False, True])
async def test_hierarquico_recusa_delegacao_com_prazo_esgotado(is_async):
    # a recusa acontece quando a delegação chega depois do fim do prazo do time
    membro = LentoLLM("ok")
    squad = Squad([Agent(membro, role="Especialista")],
                  manager=Agent(GerenteLLM(), role="Gerente"), run_timeout=0.1)
    sem_prazo: list[str] = []
    (delegar,) = squad._delegation_tools(is_async=is_async, sink=[],
                                         fim=time.monotonic() - 1, sem_prazo=sem_prazo)
    msg = await delegar("x") if is_async else delegar("x")
    assert "prazo do time (run_timeout=0.1s) acabou" in msg
    assert membro.calls == 0
    assert sem_prazo == ["Especialista"]


def test_hierarquico_sem_prazo_esgotado_nao_marca():
    squad = Squad([Agent(LentoLLM("x"), role="Especialista")],
                  manager=Agent(GerenteLLM(), role="Gerente"), run_timeout=30)
    res = squad.run("objetivo")
    assert res.text == "consolidado"
    assert res.stopped_by_timeout is False
