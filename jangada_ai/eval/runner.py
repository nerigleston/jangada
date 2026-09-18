"""Runner: roda um `target` sobre os exemplos e aplica os evaluators.

`evaluate(data, target, evaluators)` é o coração: para cada exemplo chama
`target(example)`, mede latência/custo, roda cada `Evaluator` e agrega
(média por evaluator, custo total, p50). Devolve um `ExperimentResult`.

100% offline — só usa rede se o `target`/judge usar (são LLMs seus). `aevaluate`
é a versão async, com `max_concurrency` opcional.
"""
from __future__ import annotations

import asyncio
import inspect
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Callable, Iterable

from .dataset import Example, _to_example
from .evaluator import Evaluator


@dataclass
class ExperimentResult:
    """Resultado de um `evaluate`: as rodadas por exemplo + os agregados.

    `pushed`/`push_error` indicam se o envio ao backend (quando `push=True`)
    deu certo (push é best-effort — nunca derruba o experimento).
    """

    name: str | None
    runs: list[dict[str, Any]] = field(default_factory=list)
    aggregate: dict[str, Any] = field(default_factory=dict)
    pushed: bool = False
    push_error: str | None = None

    def summary(self) -> dict[str, Any]:
        """Atalho para os agregados (média por evaluator, custo, p50, erros)."""
        return self.aggregate


def _as_examples(data: Any) -> list[Example]:
    return [_to_example(e) for e in data]


def _run_evaluators_sync(
    output: Any, reference: Any, evaluators: list[Evaluator], rec: dict[str, Any]
) -> None:
    eval_cost = 0.0
    for ev in evaluators:
        try:
            r = ev.run(output, reference)
            rec["scores"][ev.key] = r.score
            c = r.metadata.get("cost")
            if c:
                eval_cost += c
        except Exception as e:  # um evaluator que falha não derruba o experimento…
            _eval_error(rec, ev, e)  # …mas fica REGISTRADO (chave errada no judge etc.)
    rec["evalCostUsd"] = eval_cost


def _eval_error(rec: dict[str, Any], ev: Evaluator, e: Exception) -> None:
    rec["scores"][ev.key] = None
    rec.setdefault("evalErrors", {})[ev.key] = f"{type(e).__name__}: {e}"


def _aggregate(runs: list[dict[str, Any]], evaluators: list[Evaluator]) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for ev in evaluators:
        vals = [r["scores"].get(ev.key) for r in runs if r["scores"].get(ev.key) is not None]
        agg[ev.key] = round(sum(vals) / len(vals), 4) if vals else None

    costs = [r["costUsd"] for r in runs if r.get("costUsd") is not None]
    if costs:
        agg["costUsd"] = round(sum(costs), 6)
    eval_costs = [r["evalCostUsd"] for r in runs if r.get("evalCostUsd")]
    if eval_costs:
        agg["evalCostUsd"] = round(sum(eval_costs), 6)

    lats = sorted(r["latencyMs"] for r in runs if r.get("latencyMs") is not None)
    agg["p50_ms"] = lats[len(lats) // 2] if lats else None
    agg["count"] = len(runs)
    agg["errors"] = sum(1 for r in runs if r.get("error"))
    agg["evalErrors"] = sum(len(r.get("evalErrors") or {}) for r in runs)
    return agg


def _run_record(ex: Example, output: Any, error: str | None, latency_ms: int) -> dict[str, Any]:
    return {
        "inputs": ex.inputs,
        "reference": ex.reference,
        "output": output,
        "scores": {},
        "costUsd": getattr(output, "cost", None) if output is not None else None,
        "evalCostUsd": 0.0,
        "latencyMs": latency_ms,
        "error": error,
    }


def _maybe_push(
    result: ExperimentResult, data: Any, push: bool, target_info: dict | None
) -> None:
    if not push:
        return
    from .push import try_push  # import tardio (urllib só quando for usar)

    result.pushed, result.push_error = try_push(
        result, dataset_name=getattr(data, "name", None), target=target_info
    )


def evaluate(
    data: Iterable[Any],
    target: Callable[[Example], Any],
    evaluators: list[Evaluator],
    *,
    name: str | None = None,
    push: bool = False,
    target_info: dict | None = None,
) -> ExperimentResult:
    """Roda `target` sobre `data` (Dataset/lista de Example/dicts) e avalia.

    `target(example) -> output` (tipicamente um `Completion`). Cada evaluator é
    aplicado ao par `(output, example.reference)`. Devolve `ExperimentResult`.

    `push=True` envia o resultado ao backend (best-effort; usa a config da
    observabilidade). `target_info` é um dict descritivo (ex.: `{"provider": ...,
    "model": ...}`) gravado no experiment.
    """
    examples = _as_examples(data)
    runs: list[dict[str, Any]] = []
    for ex in examples:
        t0 = perf_counter()
        output: Any = None
        error: str | None = None
        try:
            output = target(ex)
        except Exception as e:  # falha do target vira erro registrado, não exceção
            error = f"{type(e).__name__}: {e}"
        latency_ms = int((perf_counter() - t0) * 1000)

        rec = _run_record(ex, output, error, latency_ms)
        if error is None:  # `None` é saída legítima de um target — também é avaliada
            _run_evaluators_sync(output, ex.reference, evaluators, rec)
        runs.append(rec)

    result = ExperimentResult(name, runs, _aggregate(runs, evaluators))
    _maybe_push(result, data, push, target_info)
    return result


async def _arun_one(
    ex: Example, target: Callable[[Example], Any], evaluators: list[Evaluator]
) -> dict[str, Any]:
    t0 = perf_counter()
    output: Any = None
    error: str | None = None
    try:
        res = target(ex)
        output = await res if inspect.isawaitable(res) else res
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    latency_ms = int((perf_counter() - t0) * 1000)

    rec = _run_record(ex, output, error, latency_ms)
    if error is None:
        eval_cost = 0.0
        for ev in evaluators:
            try:
                r = await ev.arun(output, ex.reference)
                rec["scores"][ev.key] = r.score
                c = r.metadata.get("cost")
                if c:
                    eval_cost += c
            except Exception as e:
                _eval_error(rec, ev, e)
        rec["evalCostUsd"] = eval_cost
    return rec


async def aevaluate(
    data: Iterable[Any],
    target: Callable[[Example], Any],
    evaluators: list[Evaluator],
    *,
    name: str | None = None,
    max_concurrency: int | None = None,
    push: bool = False,
    target_info: dict | None = None,
) -> ExperimentResult:
    """Versão async de `evaluate`. `target` pode ser sync ou async (coroutine).

    `max_concurrency` limita exemplos rodando em paralelo (None = todos de uma vez).
    `push`/`target_info`: igual ao `evaluate`.
    """
    examples = _as_examples(data)
    sem = asyncio.Semaphore(max_concurrency) if max_concurrency else None

    async def _guarded(ex: Example) -> dict[str, Any]:
        if sem is None:
            return await _arun_one(ex, target, evaluators)
        async with sem:
            return await _arun_one(ex, target, evaluators)

    runs = list(await asyncio.gather(*[_guarded(ex) for ex in examples]))
    result = ExperimentResult(name, runs, _aggregate(runs, evaluators))
    if push:  # urllib é bloqueante: não trava o event loop durante o envio
        await asyncio.to_thread(_maybe_push, result, data, push, target_info)
    return result
