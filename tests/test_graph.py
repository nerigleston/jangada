"""Graph: agregação de custo com sinal de completude (custo parcial vs total)."""
from __future__ import annotations

import pytest

from jangada_ai.graph import GraphResult
from jangada_ai.message import Completion


def _comp(cost):
    c = Completion(text="x", model="m", provider="p", raw=None,
                   usage={"input_tokens": 10, "output_tokens": 20})
    c.cost = cost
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
