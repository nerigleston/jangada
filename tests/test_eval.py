"""Fase 1 das evals: Evaluator (fn + judge), Dataset e evaluate/aevaluate.

Sem rede: o judge é um stub duck-typed (expõe `parse`/`aparse`) e os targets
devolvem `Completion` direto.
"""
from __future__ import annotations

import pytest

from jangada_ai.eval import Dataset, EvalResult, Evaluator, aevaluate, evaluate
from jangada_ai.eval.evaluator import _Verdict
from jangada_ai.message import Completion


def _comp(text="ok", cost=0.001, parsed=None):
    return Completion(text=text, model="m", provider="fake", cost=cost, parsed=parsed)


class _StubJudge:
    """LLM juiz falso: `parse`/`aparse` devolvem um veredito fixo."""

    def __init__(self, score=0.8, reason="parece bom", cost=0.0002):
        self._v = _Verdict(score=score, reason=reason)
        self._cost = cost

    def parse(self, prompt, schema, **o):
        return _comp(text="", cost=self._cost, parsed=self._v)

    async def aparse(self, prompt, schema, **o):
        return _comp(text="", cost=self._cost, parsed=self._v)


# ---- Evaluator.fn ----

def test_fn_aceita_float_bool_e_evalresult():
    ev_num = Evaluator.fn("num", lambda out, ref: 0.5)
    assert ev_num.run(_comp(), None).score == 0.5

    ev_bool = Evaluator.fn("bool", lambda out, ref: out.text == ref)
    assert ev_bool.run(_comp("hi"), "hi").score == 1.0
    assert ev_bool.run(_comp("hi"), "bye").score == 0.0

    ev_res = Evaluator.fn("res", lambda out, ref: EvalResult(0.3, comment="x"))
    r = ev_res.run(_comp(), None)
    assert r.score == 0.3 and r.comment == "x"


def test_fn_tipo_invalido_levanta():
    ev = Evaluator.fn("bad", lambda out, ref: "nota")
    with pytest.raises(TypeError):
        ev.run(_comp(), None)


# ---- Evaluator.judge ----

def test_judge_usa_parse_e_extrai_score_reason_cost():
    ev = Evaluator.judge("util", "É útil? score 0..1", judge=_StubJudge(score=0.8, reason="ok"))
    r = ev.run(_comp("resposta"), reference="esperado")
    assert r.score == 0.8
    assert r.comment == "ok"
    assert r.metadata["cost"] == 0.0002


# ---- Dataset ----

def test_dataset_from_records_e_iteracao():
    ds = Dataset.from_records([
        {"inputs": {"q": "1+1"}, "reference": "2"},
        {"inputs": {"q": "2+2"}, "reference": "4"},
    ])
    assert len(ds) == 2
    assert [e.reference for e in ds] == ["2", "4"]


# ---- evaluate (sync) ----

def test_evaluate_agrega_score_custo_p50_e_erros():
    ds = Dataset.from_records([
        {"inputs": {"x": "a"}, "reference": "a"},
        {"inputs": {"x": "b"}, "reference": "b"},
    ])
    exato = Evaluator.fn("exato", lambda out, ref: out.text == ref)

    def target(ex):
        return _comp(text=ex.inputs["x"], cost=0.01)

    res = evaluate(ds, target=target, evaluators=[exato], name="t")
    assert res.name == "t"
    agg = res.summary()
    assert agg["exato"] == 1.0          # ambos batem
    assert agg["costUsd"] == 0.02       # soma dos custos
    assert agg["count"] == 2
    assert agg["errors"] == 0
    assert agg["p50_ms"] is not None


def test_evaluate_target_que_falha_vira_erro_registrado():
    ds = Dataset.from_records([{"inputs": {}, "reference": None}])

    def target(ex):
        raise RuntimeError("boom")

    res = evaluate(ds, target=target, evaluators=[Evaluator.fn("x", lambda o, r: 1.0)])
    assert res.aggregate["errors"] == 1
    assert res.runs[0]["error"].startswith("RuntimeError")
    assert res.runs[0]["scores"] == {}   # não avalia output inexistente


def test_evaluate_soma_custo_do_judge():
    ds = Dataset.from_records([{"inputs": {"x": "a"}, "reference": "a"}])
    judge = Evaluator.judge("j", "ok?", judge=_StubJudge(cost=0.0002))
    res = evaluate(ds, target=lambda ex: _comp(cost=0.01), evaluators=[judge])
    assert res.aggregate["evalCostUsd"] == 0.0002


# ---- aevaluate (async) ----

async def test_aevaluate_com_target_async_e_concorrencia():
    ds = Dataset.from_records([{"inputs": {"i": i}, "reference": i} for i in range(5)])
    ev = Evaluator.fn("eq", lambda out, ref: out.parsed == ref)

    async def target(ex):
        return _comp(parsed=ex.inputs["i"])

    res = await aevaluate(ds, target=target, evaluators=[ev], max_concurrency=2)
    assert res.aggregate["eq"] == 1.0
    assert res.aggregate["count"] == 5


# ---- push (Fase 3) ----

def test_build_experiment_payload_serializa_output_e_scores():
    from jangada_ai.eval.push import build_experiment_payload

    res = evaluate(
        Dataset.from_records([{"inputs": {"x": "a"}, "reference": "a"}], name="meu-ds"),
        target=lambda ex: _comp(text="a", cost=0.01),
        evaluators=[Evaluator.fn("exato", lambda o, r: o.text == r)],
        name="exp1",
    )
    payload = build_experiment_payload(res, dataset_name="meu-ds", target={"model": "m"})
    assert payload["name"] == "exp1"
    assert payload["datasetName"] == "meu-ds"
    assert payload["target"] == {"model": "m"}
    run = payload["runs"][0]
    assert run["output"] == {"text": "a"}          # Completion serializado
    assert run["costUsd"] == 0.01
    assert run["scores"] == [{"evaluatorKey": "exato", "score": 1.0}]


def test_evaluate_push_true_chama_try_push_com_dataset_name(monkeypatch):
    chamadas = {}

    def fake_push(result, *, dataset_name=None, target=None):
        chamadas["dataset_name"] = dataset_name
        chamadas["n_runs"] = len(result.runs)
        return True, None

    monkeypatch.setattr("jangada_ai.eval.push.try_push", fake_push)

    ds = Dataset.from_records([{"inputs": {"x": "a"}, "reference": "a"}], name="ds-x")
    res = evaluate(
        ds, target=lambda ex: _comp(text="a"),
        evaluators=[Evaluator.fn("e", lambda o, r: 1.0)],
        name="exp", push=True,
    )
    assert res.pushed is True and res.push_error is None
    assert chamadas == {"dataset_name": "ds-x", "n_runs": 1}


def test_push_sem_chave_nao_levanta_e_registra_erro(monkeypatch):
    # garante ambiente sem credencial → try_push devolve (False, msg), não explode
    monkeypatch.delenv("JANGADA_OBSERVABILITY_API_KEY", raising=False)
    monkeypatch.delenv("JANGADA_OBSERVABILITY_TOKEN", raising=False)
    res = evaluate(
        Dataset.from_records([{"inputs": {}, "reference": None}]),
        target=lambda ex: _comp(),
        evaluators=[Evaluator.fn("e", lambda o, r: 1.0)],
        push=True,
    )
    assert res.pushed is False
    assert res.push_error  # mensagem explicando a falta de chave
