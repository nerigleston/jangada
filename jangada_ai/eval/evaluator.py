"""Evaluators: a unidade que dá uma nota a uma saída.

Dois construtores, ambos devolvem um `Evaluator` com `key` (nome do score):

- `Evaluator.fn(key, func)` — heurística pura: `func(output, reference)` devolve
  um número (0..1, ou qualquer escala sua) **ou** um `EvalResult`.
- `Evaluator.judge(key, instrucao, judge=LLM(...))` — um LLM juiz: faz um `parse`
  com schema fixo `{score, reason}` (mesma mecânica do `ScopeGuard`).

`evaluate()` (em `runner.py`) chama `evaluator.run(output, reference)` por exemplo.
Funciona 100% offline (a heurística não usa rede; o judge usa o LLM que você passar).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel


@dataclass
class EvalResult:
    """Resultado de um evaluator sobre uma saída.

    `score` é a nota (convencionalmente 0..1, mas a escala é sua); `comment` é a
    justificativa (preenchida pelo judge); `metadata` carrega extras (ex.: o custo
    do judge em `cost`).
    """

    score: float
    comment: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class _Verdict(BaseModel):
    """Schema fixo do judge: nota + justificativa."""

    score: float
    reason: str


def _coerce(result: Any) -> EvalResult:
    """Normaliza o retorno de uma heurística para `EvalResult`."""
    if isinstance(result, EvalResult):
        return result
    if isinstance(result, bool):  # bool é subclasse de int — trate antes
        return EvalResult(score=1.0 if result else 0.0)
    if isinstance(result, (int, float)):
        return EvalResult(score=float(result))
    raise TypeError(
        "evaluator deve devolver float, bool ou EvalResult; "
        f"veio {type(result).__name__}"
    )


def _stringify(value: Any) -> str:
    """Texto legível de uma saída/referência para o prompt do judge.

    `Completion` (duck-typed): usa `parsed` (se houver) senão `text`. Demais tipos:
    JSON quando serializável, senão `str()`.
    """
    parsed = getattr(value, "parsed", None)
    if parsed is not None:
        if hasattr(parsed, "model_dump_json"):
            return parsed.model_dump_json()
        value = parsed
    else:
        text = getattr(value, "text", None)
        if text is not None:
            return text
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _judge_prompt(instrucao: str, output: Any, reference: Any) -> str:
    partes = [instrucao.strip(), "", "[SAÍDA AVALIADA]", _stringify(output)]
    if reference is not None:
        partes += ["", "[REFERÊNCIA ESPERADA]", _stringify(reference)]
    partes += [
        "",
        "Dê uma nota `score` (0.0 a 1.0) e uma justificativa curta `reason`.",
    ]
    return "\n".join(partes)


class Evaluator:
    """Avaliador nomeado. Use os construtores `fn`/`judge` — não instancie direto."""

    def __init__(
        self,
        key: str,
        runner: Callable[[Any, Any], EvalResult],
        arunner: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        self.key = key
        self._runner = runner
        self._arunner = arunner

    # -- construtores --

    @classmethod
    def fn(cls, key: str, func: Callable[[Any, Any], Any]) -> "Evaluator":
        """Heurística pura `func(output, reference) -> float|bool|EvalResult`."""

        def run(output: Any, reference: Any) -> EvalResult:
            return _coerce(func(output, reference))

        return cls(key, run)

    @classmethod
    def judge(
        cls,
        key: str,
        instrucao: str,
        judge: Any,
        *,
        schema: type[BaseModel] = _Verdict,
    ) -> "Evaluator":
        """LLM juiz: `judge.parse(prompt, schema)` → nota a partir de `score`/`reason`.

        `judge` é um `LLM` (qualquer provider). `schema` pode ser trocado, desde que
        exponha um campo `score`.
        """

        def _to_result(comp: Any) -> EvalResult:
            v = comp.parsed
            if v is None:  # recusa/guardrail/resposta vazia: sem veredito
                raise ValueError("o judge não devolveu um veredito estruturado")
            score = float(v.score)
            if score != score:  # NaN
                raise ValueError("o judge devolveu score NaN")
            return EvalResult(
                score=min(1.0, max(0.0, score)),  # o prompt pede 0..1; clamp defensivo
                comment=getattr(v, "reason", None),
                metadata={"cost": getattr(comp, "cost", None)},
            )

        def run(output: Any, reference: Any) -> EvalResult:
            comp = judge.parse(_judge_prompt(instrucao, output, reference), schema)
            return _to_result(comp)

        async def arun(output: Any, reference: Any) -> EvalResult:
            comp = await judge.aparse(_judge_prompt(instrucao, output, reference), schema)
            return _to_result(comp)

        return cls(key, run, arun)

    # -- execução --

    def run(self, output: Any, reference: Any = None) -> EvalResult:
        return self._runner(output, reference)

    async def arun(self, output: Any, reference: Any = None) -> EvalResult:
        if self._arunner is not None:
            return await self._arunner(output, reference)
        # heurística é síncrona — roda direto (sem rede)
        return self._runner(output, reference)
