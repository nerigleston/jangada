"""Eval de trajetória: `Evaluator.trajectory` sobre `tool_trace`/`tool_calls`."""
from __future__ import annotations

import pytest

from jangada_ai import Agent
from jangada_ai.eval import Dataset, Evaluator, aevaluate, evaluate
from jangada_ai.message import Completion, ServerToolCall, ToolCall


def _trace(*calls):
    """`tool_trace` no formato do Agent: nomes ou (nome, args)."""
    out = []
    for i, c in enumerate(calls):
        nome, args = (c, {}) if isinstance(c, str) else c
        out.append({"call": ToolCall(id=f"c{i}", name=nome, args=args),
                    "result": "ok", "is_error": False})
    return {"tool_trace": out}


# ----------------------------- modos -----------------------------

@pytest.mark.parametrize("mode,chamado,ok", [
    ("strict", ["a", "b"], True),
    ("strict", ["b", "a"], False),
    ("strict", ["a", "b", "c"], False),
    ("unordered", ["b", "a"], True),
    ("unordered", ["a", "b", "b"], False),
    ("in_order", ["a", "x", "b"], True),
    ("in_order", ["b", "a"], False),
    ("superset", ["c", "b", "a"], True),
    ("superset", ["a"], False),
    ("subset", ["a"], True),
    ("subset", [], True),
    ("subset", ["a", "c"], False),
])
def test_modos(mode, chamado, ok):
    ev = Evaluator.trajectory("t", ["a", "b"], mode=mode)
    r = ev.run(_trace(*chamado))
    assert r.score == (1.0 if ok else 0.0)
    assert r.metadata["called"] == chamado
    if not ok:
        assert "esperado [a, b]" in r.comment


def test_args_casam_parcialmente():
    ev = Evaluator.trajectory("t", [{"name": "buscar", "args": {"q": "frete"}}])
    assert ev.run(_trace(("buscar", {"q": "frete", "limite": 5}))).score == 1.0
    assert ev.run(_trace(("buscar", {"q": "prazo"}))).score == 0.0
    assert ev.run(_trace(("buscar", {}))).score == 0.0


def test_unordered_com_args_usa_backtracking():
    # o esperado genérico ("a") não pode "roubar" a chamada que o específico precisa
    ev = Evaluator.trajectory("t", ["a", {"name": "a", "args": {"x": 1}}], mode="unordered")
    assert ev.run(_trace(("a", {"x": 1}), ("a", {"x": 2}))).score == 1.0


def test_expected_vem_do_reference():
    ev = Evaluator.trajectory(mode="in_order")
    assert ev.key == "trajetoria"
    assert ev.run(_trace("a", "b"), ["a", "b"]).score == 1.0
    with pytest.raises(ValueError, match="trajetória esperada ausente"):
        ev.run(_trace("a"), None)


def test_aceita_completion_lista_e_server_tool():
    ev = Evaluator.trajectory("t", ["web_search", "f"])
    comp = Completion(text="", model="m", provider="fake",
                      tool_calls=[ToolCall(id="1", name="web_search", args={}),
                                  ToolCall(id="2", name="f", args={})])
    assert ev.run(comp).score == 1.0
    assert ev.run(["web_search", "f"]).score == 1.0
    srv = [{"call": ServerToolCall(type="web_search", input={"q": "x"}), "result": None,
            "is_error": False, "server": True},
           {"call": ToolCall(id="2", name="f", args={}), "result": "ok", "is_error": False}]
    assert ev.run(srv).score == 1.0


def test_saida_sem_trace_e_mode_invalido():
    with pytest.raises(ValueError, match="mode inválido"):
        Evaluator.trajectory("t", ["a"], mode="exato")
    with pytest.raises(ValueError, match="tool_trace"):
        Evaluator.trajectory("t", ["a"]).run("texto")
    with pytest.raises(TypeError, match="passo esperado"):
        Evaluator.trajectory("t", [1]).run(_trace("a"))


# ----------------------------- com Agent + evaluate -----------------------------

class _RoteiroLLM:
    """Pede as tools do roteiro, uma por chamada, e depois responde."""

    def __init__(self, roteiro):
        self.roteiro, self.i = list(roteiro), 0

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        if self.i < len(self.roteiro):
            nome, args = self.roteiro[self.i]
            self.i += 1
            c = Completion(text="", model="m", provider="fake",
                           tool_calls=[ToolCall(id=f"c{self.i}", name=nome, args=args)])
        else:
            c = Completion(text="pronto", model="m", provider="fake")
        c.cost = 0.0
        return c

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)


def buscar_pedido(numero: str) -> str:
    "Busca um pedido."
    return f"pedido {numero}: enviado"


def calcular_frete(cep: str) -> str:
    "Calcula o frete."
    return "R$ 20"


_ROTEIRO = [("buscar_pedido", {"numero": "42"}), ("calcular_frete", {"cep": "01000-000"})]
_DS = Dataset.from_records([
    {"inputs": {"q": "cadê o pedido 42?"},
     "reference": [{"name": "buscar_pedido", "args": {"numero": "42"}}]},
])


def test_evaluate_com_agent_sync():
    def target(ex):
        return Agent(_RoteiroLLM(_ROTEIRO), tools=[buscar_pedido, calcular_frete]).run(ex.inputs["q"])

    res = evaluate(_DS, target, [
        Evaluator.trajectory("caminho", mode="superset"),
        Evaluator.trajectory("exato", mode="strict"),
    ])
    assert res.aggregate["caminho"] == 1.0
    assert res.aggregate["exato"] == 0.0     # chamou calcular_frete a mais
    assert res.aggregate["evalErrors"] == 0


async def test_aevaluate_com_agent_async():
    async def target(ex):
        return await Agent(_RoteiroLLM(_ROTEIRO), tools=[buscar_pedido, calcular_frete]).arun(
            ex.inputs["q"])

    ev = Evaluator.trajectory("ordem", ["buscar_pedido", "calcular_frete"])
    assert (await ev.arun(_trace("buscar_pedido", "calcular_frete"))).score == 1.0
    res = await aevaluate(_DS, target, [ev, Evaluator.trajectory("sub", mode="subset")])
    assert res.aggregate["ordem"] == 1.0
    assert res.aggregate["sub"] == 0.0
