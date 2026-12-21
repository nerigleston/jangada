"""Aprovação com resposta no `on_tool_call`: `ToolApproved(override_args=)` e
`ToolDenied(message)` no Agent (run/arun) e no `run_agent` do MCP."""
from __future__ import annotations

import pytest

from jangada_ai import Agent, ToolApproved, ToolDenied
from jangada_ai.message import Completion, ToolCall
from jangada_ai.tools import VETO_PADRAO, apply_approval


class PedeTransferencia:
    """Pede `transferir(valor=500)` na 1ª chamada e responde na 2ª, guardando o
    histórico que recebeu (para ver o tool_result que voltou ao modelo)."""

    def __init__(self):
        self.calls = 0
        self.history = None

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.calls += 1
        self.history = history
        if self.calls == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="c1", name="transferir", args={"valor": 500})])
        return Completion(text="feito", model="m", provider="fake")

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)


executadas: list[int] = []


def transferir(valor: int) -> str:
    "Transfere um valor."
    executadas.append(valor)
    return f"transferido {valor}"


@pytest.fixture(autouse=True)
def _limpa():
    executadas.clear()


def _ultimo_result(llm):
    return llm.history[-1].content[0]


# --- apply_approval ---

def test_apply_approval_casos():
    call = ToolCall(id="c1", name="t", args={"a": 1})
    for d in (None, True, ToolApproved()):
        c, negada = apply_approval(call, d)
        assert c is call and negada is None
    c, negada = apply_approval(call, False)
    assert negada.is_error and negada.content == VETO_PADRAO
    c, negada = apply_approval(call, ToolDenied("acima do limite"))
    assert negada.is_error and negada.content == "acima do limite"
    assert negada.tool_call_id == "c1"
    c, negada = apply_approval(call, ToolApproved(override_args={"a": 2}))
    assert negada is None and c.args == {"a": 2} and c.id == "c1"
    assert call.args == {"a": 1}  # não muta o pedido original


def test_apply_approval_override_invalido():
    with pytest.raises(TypeError, match="override_args"):
        apply_approval(ToolCall(id="c1", name="t", args={}), ToolApproved(override_args=[1]))


def test_tool_denied_mensagem_padrao():
    assert ToolDenied().message == VETO_PADRAO


# --- Agent.run ---

def test_run_denied_manda_motivo_ao_modelo():
    llm = PedeTransferencia()
    vistos = []
    res = Agent(llm, tools=[transferir],
                on_tool_call=lambda c: ToolDenied("acima do limite de R$ 100"),
                on_tool_result=lambda c, r: vistos.append(r.content)).run("pague")
    assert executadas == []
    assert res.tool_trace[0]["is_error"] is True
    assert res.tool_trace[0]["result"] == "acima do limite de R$ 100"
    assert _ultimo_result(llm).content == "acima do limite de R$ 100"
    assert vistos == ["acima do limite de R$ 100"]
    assert res.text == "feito"


def test_run_approved_com_outros_args():
    llm = PedeTransferencia()
    recebidas = []
    res = Agent(llm, tools=[transferir],
                on_tool_call=lambda c: ToolApproved(override_args={"valor": 100}),
                on_tool_result=lambda c, r: recebidas.append(c.args)).run("pague")
    assert executadas == [100]
    assert _ultimo_result(llm).content == "transferido 100"
    assert res.tool_trace[0]["call"].args == {"valor": 500}  # pedido original
    assert recebidas == [{"valor": 100}]                      # chamada executada


def test_run_approved_sem_args_roda_original():
    Agent(PedeTransferencia(), tools=[transferir], on_tool_call=lambda c: ToolApproved()).run("x")
    assert executadas == [500]


def test_run_false_continua_vetando():
    res = Agent(PedeTransferencia(), tools=[transferir], on_tool_call=lambda c: False).run("x")
    assert executadas == []
    assert res.tool_trace[0]["result"] == VETO_PADRAO


def test_run_override_invalido_levanta():
    # erro de programação no callback: não deixa a tool rodar com args errados
    with pytest.raises(TypeError):
        Agent(PedeTransferencia(), tools=[transferir],
              on_tool_call=lambda c: ToolApproved(override_args="x")).run("x")
    assert executadas == []


# --- Agent.arun ---

async def test_arun_denied_callback_async():
    llm = PedeTransferencia()

    async def decide(call):
        return ToolDenied(f"{call.name} precisa de aprovação do gerente")

    res = await Agent(llm, tools=[transferir], on_tool_call=decide).arun("pague")
    assert executadas == []
    assert _ultimo_result(llm).content == "transferir precisa de aprovação do gerente"
    assert res.tool_trace[0]["is_error"] is True


async def test_arun_approved_com_outros_args():
    llm = PedeTransferencia()
    res = await Agent(llm, tools=[transferir],
                      on_tool_call=lambda c: ToolApproved(override_args={"valor": 50})).arun("x")
    assert executadas == [50]
    assert res.tool_trace[0]["result"] == "transferido 50"


async def test_arun_mcp_approved_e_denied():
    class MCP:
        def __init__(self):
            self.args = []

        async def list_tools(self):
            class T:
                name = "transferir"
                description = "transfere"
                inputSchema = {"type": "object", "properties": {"valor": {"type": "integer"}}}
            return [T()]

        async def call_tool(self, name, args):
            self.args.append(args)

            class R:
                content = []
                isError = False
            return R()

    mcp = MCP()
    await Agent(PedeTransferencia(), mcp_client=mcp,
                on_tool_call=lambda c: ToolApproved(override_args={"valor": 7})).arun("x")
    assert mcp.args == [{"valor": 7}]
    mcp2 = MCP()
    res = await Agent(PedeTransferencia(), mcp_client=mcp2,
                      on_tool_call=lambda c: ToolDenied("não")).arun("x")
    assert mcp2.args == []
    assert res.tool_trace[0]["result"] == "não"


# --- run_agent (MCP) ---

class _MCP:
    def __init__(self):
        self.args = []

    async def list_tools(self):
        class T:
            name = "roll_dice"
            description = "rola dados"
            inputSchema = {"type": "object", "properties": {"n": {"type": "integer"}}}
        return [T()]

    async def call_tool(self, name, args):
        self.args.append(args)

        class P:
            text = f"{name}({args}) = 4"

        class R:
            content = [P()]
            isError = False
        return R()


class _LLM:
    def __init__(self):
        self.calls = 0
        self.history = None

    async def acomplete(self, prompt, *, history=None, system=None, tools=None, **kw):
        self.calls += 1
        self.history = history
        if self.calls == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="c1", name="roll_dice", args={"n": 3})])
        return Completion(text="ok", model="m", provider="fake")


async def test_run_agent_approved_com_outros_args():
    from jangada_ai.mcp import run_agent

    mcp, vistos = _MCP(), []
    comp = await run_agent(_LLM(), "role", client=mcp,
                           on_tool_call=lambda c: ToolApproved(override_args={"n": 1}),
                           on_tool_result=lambda c, r: vistos.append(c.args))
    assert mcp.args == [{"n": 1}]
    assert vistos == [{"n": 1}]
    assert comp.tool_trace[0]["call"].args == {"n": 3}


async def test_run_agent_denied_manda_motivo():
    from jangada_ai.mcp import run_agent

    mcp, llm = _MCP(), _LLM()
    comp = await run_agent(llm, "role", client=mcp, on_tool_call=lambda c: ToolDenied("sem dados hoje"))
    assert mcp.args == []
    assert comp.tool_trace[0] == {"call": comp.tool_trace[0]["call"], "result": "sem dados hoje",
                                  "is_error": True}
    assert llm.history[-1].content[0].content == "sem dados hoje"
