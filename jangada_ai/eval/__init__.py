"""Camada de avaliação (evals) do jangada — a régua de *qualidade* sobre a
observabilidade.

Núcleo (Fase 1): rode um `target` sobre um `Dataset` e dê notas com `Evaluator`s
(heurística e/ou LLM juiz), agregando score/custo/latência. Funciona offline.

    from jangada_ai import LLM
    from jangada_ai.eval import Evaluator, Dataset, evaluate

    ds = Dataset.from_jsonl("casos.jsonl")
    exato = Evaluator.fn("exato", lambda out, ref: out.text.strip() == ref)
    juiz = Evaluator.judge("util", "A resposta é útil? score 0..1.", judge=LLM("openai", "gpt-4o-mini"))
    res = evaluate(ds, target=lambda ex: LLM("openai", "gpt-4o-mini").complete(ex.inputs["q"]),
                   evaluators=[exato, juiz], name="baseline")
    print(res.summary())
"""
from .dataset import Dataset, Example
from .evaluator import EvalResult, Evaluator
from .runner import ExperimentResult, aevaluate, evaluate

__all__ = [
    "Dataset",
    "Example",
    "Evaluator",
    "EvalResult",
    "ExperimentResult",
    "evaluate",
    "aevaluate",
]
