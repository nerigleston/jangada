"""Prazo por tool (`to_tool(fn, timeout=...)`) e `Tool` pronto executado pelo Agent."""
from __future__ import annotations

import asyncio
import time

import pytest

from jangada_ai import Agent
from jangada_ai.message import Completion, ToolCall
from jangada_ai.native_tools import web_search
from jangada_ai.tools import Tool, to_tool


class UmaToolLLM:
    """Pede a tool `tool` na 1ª chamada e responde na 2ª."""

    def __init__(self, tool: str, args: dict | None = None):
        self.tool = tool
        self.args = args or {}
        self.calls = 0
        self.tools_vistas: list = []

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.calls += 1
        self.tools_vistas = tools or []
        if self.calls == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="c1", name=self.tool, args=self.args)])
        return Completion(text="fim", model="m", provider="fake")

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)


def lenta() -> str:
    "Tool sync lenta."
    time.sleep(0.5)
    return "tarde demais"


def soma(a: int, b: int) -> int:
    "Soma dois inteiros."
    return a + b


async def alenta() -> str:
    "Tool async lenta."
    await asyncio.sleep(5)
    return "tarde demais"


# ----------------------------- to_tool -----------------------------

def test_to_tool_timeout_guarda_no_tool():
    t = to_tool(soma, timeout=2)
    assert t.timeout == 2
    assert t.func is soma
    assert to_tool(soma).timeout is None


def test_to_tool_timeout_preserva_strict_e_func():
    t = to_tool(to_tool(soma, strict=True), timeout=1.5)
    assert (t.strict, t.timeout, t.func) == (True, 1.5, soma)


def test_to_tool_timeout_no_dict():
    t = to_tool({"name": "x", "parameters": {"type": "object", "properties": {}},
                 "timeout": 3})
    assert t.timeout == 3


@pytest.mark.parametrize("ruim", [0, -1, "2", True])
def test_to_tool_timeout_invalido(ruim):
    with pytest.raises(ValueError, match="timeout da tool 'soma'"):
        to_tool(soma, timeout=ruim)


def test_to_tool_timeout_em_tool_nativa():
    with pytest.raises(TypeError, match="timeout="):
        to_tool(web_search(), timeout=1)


# ----------------------------- Tool pronto no Agent -----------------------------

def test_agent_executa_tool_pronto_pela_func():
    llm = UmaToolLLM("soma", {"a": 2, "b": 3})
    res = Agent(llm, tools=[to_tool(soma, strict=True)]).run("vai")
    assert res.tool_trace[0]["result"] == "5"
    assert res.tool_trace[0]["is_error"] is False
    assert llm.tools_vistas[0].strict is True


async def test_agent_executa_tool_pronto_pela_func_async():
    res = await Agent(UmaToolLLM("soma", {"a": 2, "b": 3}),
                      tools=[to_tool(soma, strict=True)]).arun("vai")
    assert res.tool_trace[0]["result"] == "5"


def test_agent_tool_sem_func_vira_erro_claro():
    t = Tool(name="sem", description="", parameters={"type": "object", "properties": {}})
    res = Agent(UmaToolLLM("sem"), tools=[t]).run("vai")
    assert res.tool_trace[0]["is_error"] is True
    assert "não tem função" in res.tool_trace[0]["result"]


async def test_agent_tool_sem_func_vira_erro_claro_async():
    t = Tool(name="sem", description="", parameters={"type": "object", "properties": {}})
    res = await Agent(UmaToolLLM("sem"), tools=[t]).arun("vai")
    assert "não tem função" in res.tool_trace[0]["result"]


# ----------------------------- prazo por tool -----------------------------

def test_prazo_da_tool_sem_tool_timeout_no_agent():
    inicio = time.monotonic()
    res = Agent(UmaToolLLM("lenta"), tools=[to_tool(lenta, timeout=0.05)]).run("vai")
    assert time.monotonic() - inicio < 0.4
    r = res.tool_trace[0]
    assert r["is_error"] is True
    assert "excedeu o prazo de 0.05s (timeout da tool)" in r["result"]
    assert res.text == "fim"


def test_prazo_da_tool_vence_o_do_agent_para_mais():
    # Agent com prazo curto, mas a tool tem prazo próprio maior: não estoura
    res = Agent(UmaToolLLM("soma", {"a": 1, "b": 1}),
                tools=[to_tool(soma, timeout=5)], tool_timeout=0.0001).run("vai")
    assert res.tool_trace[0]["result"] == "2"


def test_prazo_da_tool_vence_o_do_agent_para_menos():
    res = Agent(UmaToolLLM("lenta"), tools=[to_tool(lenta, timeout=0.05)],
                tool_timeout=10).run("vai")
    assert "(timeout da tool)" in res.tool_trace[0]["result"]


def test_tool_sem_prazo_proprio_usa_o_do_agent():
    res = Agent(UmaToolLLM("lenta"), tools=[lenta, to_tool(soma, timeout=5)],
                tool_timeout=0.05).run("vai")
    assert "(tool_timeout)" in res.tool_trace[0]["result"]


async def test_prazo_da_tool_async_cancela():
    inicio = time.monotonic()
    res = await Agent(UmaToolLLM("alenta"),
                      tools=[to_tool(alenta, timeout=0.05)]).arun("vai")
    assert time.monotonic() - inicio < 1
    assert "excedeu o prazo de 0.05s (timeout da tool)" in res.tool_trace[0]["result"]


async def test_prazo_da_tool_sync_no_arun():
    inicio = time.monotonic()
    res = await Agent(UmaToolLLM("lenta"), tools=[to_tool(lenta, timeout=0.05)]).arun("vai")
    assert time.monotonic() - inicio < 0.4
    assert "(timeout da tool)" in res.tool_trace[0]["result"]


async def test_prazo_da_tool_no_astream():
    agent = Agent(UmaToolLLM("alenta"), tools=[to_tool(alenta, timeout=0.05)])
    pedacos = [p async for p in agent.astream("vai")]
    assert "".join(pedacos)
    assert "(timeout da tool)" in agent.last_stream_result.tool_trace[0]["result"]
