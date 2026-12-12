"""Evaluators: a unidade que dá uma nota a uma saída.

Dois construtores, ambos devolvem um `Evaluator` com `key` (nome do score):

- `Evaluator.fn(key, func)` — heurística pura: `func(output, reference)` devolve
  um número (0..1, ou qualquer escala sua) **ou** um `EvalResult`.
- `Evaluator.judge(key, instrucao, judge=LLM(...))` — um LLM juiz: faz um `parse`
  com schema fixo `{score, reason}` (mesma mecânica do `ScopeGuard`).
- `Evaluator.trajectory(key, expected, mode=...)` — compara as tools que o agente
  chamou (`AgentResult.tool_trace`, `run_agent(...).tool_trace` ou
  `Completion.tool_calls`) com a trajetória esperada. Sem rede.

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


# ----------------------------- trajetória -----------------------------

TRAJECTORY_MODES = ("strict", "unordered", "in_order", "superset", "subset")


def _call_name_args(call: Any) -> tuple[str, Any]:
    """Nome e argumentos de uma chamada (ToolCall, ServerToolCall ou dict)."""
    if isinstance(call, dict):
        name = call.get("name") or call.get("type")
        args = call.get("args", call.get("input"))
    else:
        name = getattr(call, "name", None) or getattr(call, "type", None)
        args = getattr(call, "args", None)
        if args is None:
            args = getattr(call, "input", None)
    if not name:
        raise ValueError(f"chamada de tool sem nome no trace: {call!r}")
    return str(name), args


def _actual_calls(output: Any) -> list[tuple[str, Any]]:
    """Extrai a sequência de tool calls de uma saída.

    Aceita objeto com `tool_trace` (`AgentResult`, Completion do `run_agent`),
    dict com `"tool_trace"`, lista de entradas do trace/`ToolCall`/nomes, ou
    `Completion` comum (usa `tool_calls`).
    """
    trace = None
    if isinstance(output, dict):
        trace = output.get("tool_trace")
    elif isinstance(output, (list, tuple)):
        trace = output
    else:
        trace = getattr(output, "tool_trace", None)
        if trace is None:
            trace = getattr(output, "tool_calls", None)
    if trace is None:
        raise ValueError(
            "a saída não tem tool_trace nem tool_calls; devolva o AgentResult (ou o "
            "Completion do run_agent) no target para avaliar a trajetória"
        )
    calls: list[tuple[str, Any]] = []
    for item in trace:
        if isinstance(item, str):
            calls.append((item, None))
        elif isinstance(item, dict) and "call" in item:
            calls.append(_call_name_args(item["call"]))
        else:
            calls.append(_call_name_args(item))
    return calls


def _expected_calls(expected: Any) -> list[tuple[str, dict | None]]:
    """Normaliza a trajetória esperada: nomes ou `{"name", "args"}`."""
    if expected is None:
        raise ValueError(
            "trajetória esperada ausente: passe expected= ou ponha a lista no "
            "reference do exemplo"
        )
    if isinstance(expected, (str, dict)):
        expected = [expected]
    out: list[tuple[str, dict | None]] = []
    for item in expected:
        if isinstance(item, str):
            out.append((item, None))
        elif isinstance(item, dict) and item.get("name"):
            args = item.get("args")
            if args is not None and not isinstance(args, dict):
                raise TypeError(f"args esperados devem ser dict; veio {type(args).__name__}")
            out.append((str(item["name"]), args))
        else:
            raise TypeError(
                "cada passo esperado deve ser o nome da tool ou {'name': ..., 'args': {...}}; "
                f"veio {item!r}"
            )
    return out


def _matches(exp: tuple[str, dict | None], act: tuple[str, Any]) -> bool:
    """Mesmo nome e, se o esperado traz `args`, cada chave com o mesmo valor
    (match parcial: argumentos extras da chamada são aceitos)."""
    nome, args = exp
    if nome != act[0]:
        return False
    if not args:
        return True
    real = act[1] if isinstance(act[1], dict) else {}
    return all(k in real and real[k] == v for k, v in args.items())


def _pair_all(left: list, right: list, ok: Callable[[Any, Any], bool]) -> bool:
    """Cada item de `left` casa com um item distinto de `right` (busca com
    backtracking; as listas de tool calls são curtas)."""
    usados = [False] * len(right)

    def busca(i: int) -> bool:
        if i == len(left):
            return True
        for j, r in enumerate(right):
            if not usados[j] and ok(left[i], r):
                usados[j] = True
                if busca(i + 1):
                    return True
                usados[j] = False
        return False

    return busca(0)


def _trajectory_ok(mode: str, exp: list, act: list) -> bool:
    if mode == "strict":
        return len(exp) == len(act) and all(_matches(e, a) for e, a in zip(exp, act))
    if mode == "unordered":
        return len(exp) == len(act) and _pair_all(exp, act, _matches)
    if mode == "superset":  # chamou tudo o que se esperava (extras permitidos)
        return _pair_all(exp, act, _matches)
    if mode == "subset":  # não chamou nada fora do esperado
        return _pair_all(act, exp, lambda a, e: _matches(e, a))
    # in_order: o esperado aparece na ordem, com chamadas extras no meio
    i = 0
    for a in act:
        if i < len(exp) and _matches(exp[i], a):
            i += 1
    return i == len(exp)


def _fmt(calls: list[tuple[str, Any]]) -> str:
    return "[" + ", ".join(n for n, _ in calls) + "]"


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

    @classmethod
    def trajectory(
        cls,
        key: str = "trajetoria",
        expected: Any = None,
        *,
        mode: str = "strict",
    ) -> "Evaluator":
        """Compara as tools chamadas pelo agente com a trajetória esperada.

        `expected` é uma lista de nomes (`["buscar", "responder"]`) ou de dicts
        `{"name": "buscar", "args": {"q": "frete"}}` (os `args` casam parcialmente:
        cada chave informada precisa ter o mesmo valor). Sem `expected`, usa o
        `reference` do exemplo. A saída avaliada é o `AgentResult` (ou o Completion
        do `run_agent`, que tem `tool_trace`); um `Completion` comum usa `tool_calls`.

        `mode`:
        - `"strict"`: mesmas chamadas, na mesma ordem, sem extras;
        - `"unordered"`: mesmas chamadas em qualquer ordem;
        - `"in_order"`: as esperadas aparecem nessa ordem, extras permitidos;
        - `"superset"`: chamou todas as esperadas (extras permitidos);
        - `"subset"`: não chamou nada fora das esperadas.

        Nota 1.0 ou 0.0; `comment` mostra esperado e chamado quando falha.
        """
        if mode not in TRAJECTORY_MODES:
            raise ValueError(
                f"mode inválido: {mode!r}; use um de {', '.join(TRAJECTORY_MODES)}"
            )

        def run(output: Any, reference: Any) -> EvalResult:
            exp = _expected_calls(expected if expected is not None else reference)
            act = _actual_calls(output)
            ok = _trajectory_ok(mode, exp, act)
            nomes = [n for n, _ in act]
            if ok:
                return EvalResult(score=1.0, metadata={"mode": mode, "called": nomes})
            return EvalResult(
                score=0.0,
                comment=f"trajetória ({mode}) não confere: esperado {_fmt(exp)}, chamado {_fmt(act)}",
                metadata={"mode": mode, "called": nomes},
            )

        return cls(key, run)

    # -- execução --

    def run(self, output: Any, reference: Any = None) -> EvalResult:
        return self._runner(output, reference)

    async def arun(self, output: Any, reference: Any = None) -> EvalResult:
        if self._arunner is not None:
            return await self._arunner(output, reference)
        # heurística é síncrona — roda direto (sem rede)
        return self._runner(output, reference)
