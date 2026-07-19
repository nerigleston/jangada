"""Graph: custo parcial, robustez do parallel (on_error/max_concurrency),
observabilidade (durations) e summarize."""
from __future__ import annotations

import asyncio

import pytest

from jangada_ai.graph import Graph, GraphResult
from jangada_ai.message import Completion


def _comp(cost):
    c = Completion(text="x", model="m", provider="p", raw=None,
                   usage={"input_tokens": 10, "output_tokens": 20})
    c.cost = cost
    return c


class FakeLLM:
    """LLM duck-typed p/ o Graph: responde `text`, ou falha, com `delay` opcional."""

    def __init__(self, text="ok", *, cost=0.001, fail=False, delay=0.0):
        self.text, self.cost, self.fail, self.delay = text, cost, fail, delay

    async def acomplete(self, prompt, *, system=None, **vars):
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("boom")
        marca = "resumo" if "---" in prompt else "gen"      # distingue a 2ª chamada
        c = Completion(text=f"{self.text}:{marca}", model="m", provider="fake",
                       usage={"input_tokens": 1, "output_tokens": 1})
        c.cost = self.cost
        return c


def test_graphresult_cost_complete_quando_todos_precificados():
    r = GraphResult(outputs={}, completions={"a": _comp(0.1), "b": _comp(0.2)},
                    context={}, path=[])
    assert r.cost == pytest.approx(0.3)
    assert r.cost_complete is True


def test_graphresult_cost_parcial_quando_algum_no_sem_preco():
    # nó 'b' sem preço (cost=None) -> total é PARCIAL, sinalizado por cost_complete=False
    r = GraphResult(outputs={}, completions={"a": _comp(0.1), "b": _comp(None)},
                    context={}, path=[])
    assert r.cost == pytest.approx(0.1)     # soma só o que tinha preço
    assert r.cost_complete is False          # ...e avisa que é parcial


# --------------------- #4 on_error: skip vs raise ---------------------

def test_parallel_on_error_skip_entrega_parcial():
    g = Graph()
    g.parallel("p", {
        "bom": (FakeLLM("A"), "{{tema}}"),
        "ruim": (FakeLLM(fail=True), "{{tema}}"),
    }, join="j", on_error="skip")
    g.node("j", FakeLLM("J"), "junta")
    res = g.run("p", tema="x")
    assert "ruim" in res.failures and "RuntimeError" in res.failures["ruim"]
    assert "bom" in res.completions and "ruim" not in res.completions
    assert res.context["ruim"] == ""       # placeholder p/ o join renderizar
    assert res["j"] == "J:gen"             # join rodou apesar da falha


def test_parallel_on_error_raise_derruba_o_run():
    g = Graph()
    g.parallel("p", {
        "bom": (FakeLLM("A"), "{{tema}}"),
        "ruim": (FakeLLM(fail=True), "{{tema}}"),
    }, join="j")                            # on_error="raise" (default)
    g.node("j", FakeLLM("J"), "junta")
    with pytest.raises(RuntimeError):
        g.run("p", tema="x")


def test_parallel_on_error_invalido():
    with pytest.raises(ValueError):
        Graph().parallel("p", {"a": (FakeLLM(), "x")}, on_error="ignore")


# --------------------- #5 max_concurrency ---------------------

def test_parallel_max_concurrency_limita_simultaneos():
    ativos = {"cur": 0, "max": 0}

    class Tracing(FakeLLM):
        async def acomplete(self, prompt, *, system=None, **vars):
            ativos["cur"] += 1
            ativos["max"] = max(ativos["max"], ativos["cur"])
            await asyncio.sleep(0.02)
            ativos["cur"] -= 1
            return await super().acomplete(prompt, system=system, **vars)

    g = Graph()
    g.parallel("p", {f"b{i}": (Tracing("x"), "{{t}}") for i in range(6)},
               join=None, max_concurrency=2)
    res = g.run("p", t="x")
    assert len(res.completions) == 6
    assert ativos["max"] <= 2               # nunca mais de 2 simultâneos


# --------------------- #6 durations ---------------------

def test_parallel_durations_por_ramo_e_join():
    g = Graph()
    g.parallel("p", {"a": (FakeLLM("A"), "{{t}}"), "b": (FakeLLM("B"), "{{t}}")},
               join="j")
    g.node("j", FakeLLM("J"), "junta")
    res = g.run("p", t="x")
    assert {"a", "b", "j"} <= set(res.durations)
    assert all(v >= 0 for v in res.durations.values())


# --------------------- #7 summarize ---------------------

def test_parallel_summarize_compacta_antes_do_join():
    g = Graph()
    g.parallel("p", {"a": (FakeLLM("A"), "{{t}}")}, join="j", summarize=True)
    g.node("j", FakeLLM("J"), "junta")
    res = g.run("p", t="x")
    # o join lê o RESUMO, não a geração; e a 2ª chamada entra no custo/tempo
    assert res.context["a"] == "A:resumo"
    assert "a:resumo" in res.completions and "a:resumo" in res.durations
    assert res.completions["a"].text == "A:gen"
