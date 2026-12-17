"""Prazo por tool call (`tool_timeout`) no Agent."""
from __future__ import annotations

import asyncio
import time

import pytest

from jangada_ai import Agent
from jangada_ai.message import Completion, ToolCall


class UmaToolLLM:
    """Pede a tool `tool` na 1ª chamada e responde na 2ª."""

    def __init__(self, tool: str):
        self.tool = tool
        self.calls = 0

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.calls += 1
        if self.calls == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="c1", name=self.tool, args={})])
        return Completion(text="fim", model="m", provider="fake")

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)


def lenta() -> str:
    "Tool sync lenta."
    time.sleep(0.5)
    return "tarde demais"


def rapida() -> str:
    "Tool sync rápida."
    return "ok"


async def alenta() -> str:
    "Tool async lenta."
    await asyncio.sleep(5)
    return "tarde demais"


async def arapida() -> str:
    "Tool async rápida."
    return "ok"


def propria_timeout() -> str:
    "Tool que levanta TimeoutError por conta própria."
    raise TimeoutError("o serviço X não respondeu")


def test_sync_estouro_vira_tool_result_de_erro():
    agent = Agent(UmaToolLLM("lenta"), tools=[lenta], tool_timeout=0.05)
    inicio = time.monotonic()
    res = agent.run("vai")
    assert time.monotonic() - inicio < 0.4
    assert res.text == "fim"
    entrada = res.tool_trace[0]
    assert entrada["is_error"] is True
    assert "excedeu o prazo de 0.05s" in entrada["result"]


def test_sync_dentro_do_prazo_segue_normal():
    res = Agent(UmaToolLLM("rapida"), tools=[rapida], tool_timeout=1).run("vai")
    assert res.tool_trace[0] == {"call": res.tool_trace[0]["call"], "result": "ok",
                                 "is_error": False}


def test_timeout_da_propria_tool_nao_vira_estouro_de_prazo():
    res = Agent(UmaToolLLM("propria_timeout"), tools=[propria_timeout],
                tool_timeout=5).run("vai")
    r = res.tool_trace[0]["result"]
    assert r.startswith("erro ao executar propria_timeout")
    assert "o serviço X não respondeu" in r
    assert "excedeu o prazo" not in r


def test_on_tool_result_recebe_o_erro_de_prazo():
    vistos = []
    agent = Agent(UmaToolLLM("lenta"), tools=[lenta], tool_timeout=0.05,
                  on_tool_result=lambda c, r: vistos.append(r.is_error))
    agent.run("vai")
    assert vistos == [True]


@pytest.mark.parametrize("valor", [0, -1])
def test_tool_timeout_invalido_levanta(valor):
    with pytest.raises(ValueError, match="tool_timeout"):
        Agent(UmaToolLLM("f"), tool_timeout=valor)


def test_sem_tool_timeout_mantem_comportamento():
    assert Agent(UmaToolLLM("rapida"), tools=[rapida]).tool_timeout is None


async def test_async_estouro_cancela_a_corrotina():
    agent = Agent(UmaToolLLM("alenta"), tools=[alenta], tool_timeout=0.05)
    inicio = time.monotonic()
    res = await agent.arun("vai")
    assert time.monotonic() - inicio < 1
    assert res.tool_trace[0]["is_error"] is True
    assert "excedeu o prazo" in res.tool_trace[0]["result"]


async def test_async_tool_sync_lenta_nao_trava_o_loop():
    agent = Agent(UmaToolLLM("lenta"), tools=[lenta], tool_timeout=0.05)
    inicio = time.monotonic()
    res = await agent.arun("vai")
    assert time.monotonic() - inicio < 0.4
    assert "excedeu o prazo" in res.tool_trace[0]["result"]


async def test_async_dentro_do_prazo_segue_normal():
    res = await Agent(UmaToolLLM("arapida"), tools=[arapida], tool_timeout=1).arun("vai")
    assert res.tool_trace[0]["result"] == "ok"
    assert res.tool_trace[0]["is_error"] is False


async def test_async_timeout_da_propria_tool_nao_vira_estouro():
    res = await Agent(UmaToolLLM("propria_timeout"), tools=[propria_timeout],
                      tool_timeout=5).arun("vai")
    assert "excedeu o prazo" not in res.tool_trace[0]["result"]
    assert "o serviço X não respondeu" in res.tool_trace[0]["result"]


class MCPLento:
    async def list_tools(self):
        from types import SimpleNamespace
        return [SimpleNamespace(name="remota", description="lenta",
                                inputSchema={"type": "object", "properties": {}})]

    async def call_tool(self, name, args):
        await asyncio.sleep(5)


async def test_async_mcp_lento_estoura_o_prazo():
    agent = Agent(UmaToolLLM("remota"), mcp_client=MCPLento(), tool_timeout=0.05)
    res = await agent.arun("vai")
    assert res.tool_trace[0]["is_error"] is True
    assert "tool remota excedeu o prazo" in res.tool_trace[0]["result"]
