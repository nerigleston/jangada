"""Prazo da execução inteira (`run_timeout`) no Agent."""
from __future__ import annotations

import asyncio
import time

import pytest

from jangada_ai import Agent
from jangada_ai.message import Completion, ToolCall


class ScriptLLM:
    """LLM falso: cada chamada devolve o próximo item do roteiro. Um item pode
    ter `atraso` (s) antes de responder, para simular modelo lento."""

    def __init__(self, roteiro: list[tuple[Completion, float]]):
        self.roteiro = roteiro
        self.calls = 0
        self.historicos: list[list] = []

    def _proximo(self, history):
        self.historicos.append(list(history or []))
        comp, atraso = self.roteiro[min(self.calls, len(self.roteiro) - 1)]
        self.calls += 1
        return comp, atraso

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        comp, atraso = self._proximo(history)
        if atraso:
            time.sleep(atraso)
        return comp

    async def acomplete(self, prompt, *, system=None, history=None, tools=None, **kw):
        comp, atraso = self._proximo(history)
        if atraso:
            await asyncio.sleep(atraso)
        return comp


def pede(*nomes: str) -> Completion:
    return Completion(text="", model="m", provider="fake",
                      tool_calls=[ToolCall(id=f"c{i}", name=n, args={})
                                  for i, n in enumerate(nomes, 1)])


def fim(texto: str = "fim") -> Completion:
    return Completion(text=texto, model="m", provider="fake", cost=0.001)


def rapida() -> str:
    "Tool sync rápida."
    return "ok"


def lenta() -> str:
    "Tool sync lenta."
    time.sleep(0.5)
    return "tarde demais"


async def alenta() -> str:
    "Tool async lenta."
    await asyncio.sleep(5)
    return "tarde demais"


async def arapida() -> str:
    "Tool async rápida."
    return "ok"


# ---------------- validação ----------------

@pytest.mark.parametrize("valor", [0, -1])
def test_run_timeout_invalido(valor):
    with pytest.raises(ValueError, match="run_timeout precisa ser maior que zero"):
        Agent(ScriptLLM([(fim(), 0)]), run_timeout=valor)


def test_sem_prazo_nada_muda():
    res = Agent(ScriptLLM([(pede("rapida"), 0), (fim(), 0)]), tools=[rapida]).run("vai")
    assert res.text == "fim"
    assert res.stopped_by_timeout is False


def test_dentro_do_prazo_segue_normal():
    res = Agent(ScriptLLM([(pede("rapida"), 0), (fim(), 0)]), tools=[rapida],
                run_timeout=5).run("vai")
    assert res.text == "fim"
    assert res.stopped_by_timeout is False
    assert res.stopped_by_limit is False


# ---------------- sync ----------------

def test_sync_modelo_lento_para_a_execucao():
    llm = ScriptLLM([(pede("rapida"), 0), (fim(), 0.5)])
    agent = Agent(llm, tools=[rapida], run_timeout=0.1)
    inicio = time.monotonic()
    with pytest.warns(UserWarning, match="run_timeout=0.1s"):
        res = agent.run("vai")
    assert time.monotonic() - inicio < 0.4
    assert res.stopped_by_timeout is True
    assert res.stopped_by_limit is False
    # o 1º passo (tool executada) ficou no histórico; dá para retomar
    assert res.messages[-1].role == "tool"
    assert res.tool_trace[0]["result"] == "ok"


def test_sync_tool_lenta_e_as_seguintes_viram_erro():
    llm = ScriptLLM([(pede("lenta", "rapida"), 0), (fim(), 0)])
    agent = Agent(llm, tools=[lenta, rapida], run_timeout=0.1)
    with pytest.warns(UserWarning):
        res = agent.run("vai")
    assert res.stopped_by_timeout is True
    assert llm.calls == 1  # não voltou ao modelo
    a, b = res.tool_trace
    assert a["is_error"] and "lenta foi interrompida" in a["result"]
    assert b["is_error"] and "rapida não foi executada" in b["result"]
    # cada tool call tem resultado: o histórico termina num ponto válido
    assert res.messages[-1].role == "tool"
    assert len(res.messages[-1].content) == 2


def test_sync_prazo_da_tool_menor_vence_e_loop_segue():
    llm = ScriptLLM([(pede("lenta"), 0), (fim(), 0)])
    res = Agent(llm, tools=[lenta], tool_timeout=0.05, run_timeout=5).run("vai")
    assert res.text == "fim"
    assert res.stopped_by_timeout is False
    assert "excedeu o prazo de 0.05s (tool_timeout)" in res.tool_trace[0]["result"]


def test_sync_resposta_parcial_nao_vai_para_memoria():
    gravados = []

    class Mem:
        def recall(self, q):
            return ""

        def remember(self, t):
            gravados.append(t)

    llm = ScriptLLM([(pede("rapida"), 0), (fim(), 0.5)])
    with pytest.warns(UserWarning):
        Agent(llm, tools=[rapida], run_timeout=0.1, memory=Mem()).run("vai")
    assert gravados == []


# ---------------- async ----------------

async def test_async_modelo_lento_e_cancelado():
    llm = ScriptLLM([(pede("arapida"), 0), (fim(), 5)])
    agent = Agent(llm, tools=[arapida], run_timeout=0.1)
    inicio = time.monotonic()
    with pytest.warns(UserWarning, match="run_timeout"):
        res = await agent.arun("vai")
    assert time.monotonic() - inicio < 1
    assert res.stopped_by_timeout is True
    assert res.messages[-1].role == "tool"


async def test_async_tool_lenta_e_cancelada():
    cancelada = asyncio.Event()

    async def presa() -> str:
        "Tool async que registra o cancelamento."
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelada.set()
            raise
        return "tarde"

    llm = ScriptLLM([(pede("presa", "arapida"), 0), (fim(), 0)])
    agent = Agent(llm, tools=[presa, arapida], run_timeout=0.1)
    with pytest.warns(UserWarning):
        res = await agent.arun("vai")
    assert res.stopped_by_timeout is True
    await asyncio.sleep(0.01)  # o cancelamento chega na próxima volta do loop
    assert cancelada.is_set()
    assert "presa foi interrompida" in res.tool_trace[0]["result"]
    assert "arapida não foi executada" in res.tool_trace[1]["result"]


async def test_async_retomar_com_history():
    llm = ScriptLLM([(pede("arapida"), 0), (fim(), 5)])
    agent = Agent(llm, tools=[arapida], run_timeout=0.1)
    with pytest.warns(UserWarning):
        res = await agent.arun("vai")
    agent.run_timeout = None
    llm.roteiro = [(fim("retomado"), 0)]
    llm.calls = 0
    res2 = await agent.arun("continue", history=res.messages)
    assert res2.text == "retomado"
    assert res2.stopped_by_timeout is False


async def test_astream_com_tools():
    llm = ScriptLLM([(pede("alenta"), 0), (fim(), 0)])
    agent = Agent(llm, tools=[alenta], run_timeout=0.1)
    with pytest.warns(UserWarning):
        pedacos = [p async for p in agent.astream("vai")]
    assert pedacos == []
    assert agent.last_stream_result.stopped_by_timeout is True
    assert "alenta foi interrompida" in agent.last_stream_result.tool_trace[0]["result"]


async def test_astream_sem_tools_para_no_meio():
    class StreamLLM:
        async def astream(self, prompt, *, history=None, system=None, **kw):
            yield "olá "
            yield "mundo "
            await asyncio.sleep(5)
            yield "nunca"

    agent = Agent(StreamLLM(), run_timeout=0.1)
    with pytest.warns(UserWarning):
        pedacos = [p async for p in agent.astream("vai")]
    assert "".join(pedacos) == "olá mundo "
    assert agent.last_stream_result.stopped_by_timeout is True
    assert agent.last_stream_result.text == "olá mundo "


async def test_astream_sem_tools_dentro_do_prazo():
    class StreamLLM:
        async def astream(self, prompt, *, history=None, system=None, **kw):
            yield "a"
            yield "b"

    agent = Agent(StreamLLM(), run_timeout=5)
    pedacos = [p async for p in agent.astream("vai")]
    assert pedacos == ["a", "b"]
    assert agent.last_stream_result.stopped_by_timeout is False
