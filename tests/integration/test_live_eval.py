"""Evals reais: push de um experiment para o backend (api.jangada.dev.br).

Valida a Fase 0+3 ponta a ponta: `evaluate(..., push=True)` → `POST /v1/experiments`
aceito pelo backend implantado (schema + migration aplicados).

Requer `JANGADA_OBSERVABILITY_API_KEY` (chave do projeto). Sem ela: skip.
Não precisa de provider — o target devolve um Completion local.
"""
from __future__ import annotations

import os

import pytest

from jangada_ai.eval import Dataset, Evaluator, evaluate
from jangada_ai.eval.push import push_experiment
from jangada_ai.message import Completion

pytestmark = pytest.mark.integration


def _need_key():
    if not (
        os.environ.get("JANGADA_OBSERVABILITY_API_KEY")
        or os.environ.get("JANGADA_OBSERVABILITY_TOKEN")
    ):
        pytest.skip("defina JANGADA_OBSERVABILITY_API_KEY para testar o push de evals")


def _comp(text, cost=0.001):
    return Completion(text=text, model="m", provider="fake", cost=cost)


def test_push_experiment_aceito_pelo_backend():
    _need_key()
    ds = Dataset.from_records(
        [
            {"inputs": {"x": "a"}, "reference": "a"},
            {"inputs": {"x": "b"}, "reference": "b"},
        ],
        name="it-eval-ds",
    )
    exato = Evaluator.fn("exato", lambda out, ref: out.text == ref)
    res = evaluate(
        ds,
        target=lambda ex: _comp(ex.inputs["x"]),
        evaluators=[exato],
        name="it-eval-exp",
    )
    assert res.aggregate["exato"] == 1.0

    body = push_experiment(res, dataset_name="it-eval-ds", target={"model": "fake"})
    assert body.get("experimentId")
    assert body.get("runs") == 2


def test_push_via_evaluate_flag(monkeypatch):
    _need_key()
    res = evaluate(
        Dataset.from_records([{"inputs": {"x": "a"}, "reference": "a"}], name="it-eval-ds"),
        target=lambda ex: _comp("a"),
        evaluators=[Evaluator.fn("exato", lambda o, r: o.text == r)],
        name="it-eval-flag",
        push=True,
    )
    assert res.pushed is True, res.push_error
