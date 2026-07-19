"""Fluxos: encadeie passos onde a saída de um vira variável do próximo."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .client import LLM
from .message import Completion


@dataclass
class Step:
    name: str
    prompt: str
    system: str | None = None
    llm: LLM | None = None
    output: str | None = None
    schema: Any = None  # se definido, usa parse() e guarda .parsed


@dataclass
class FlowResult:
    outputs: dict[str, str]
    context: dict[str, Any]
    completions: dict[str, Completion]

    def __getitem__(self, key: str) -> str:
        return self.outputs[key]

    def parsed(self, step: str) -> Any:
        return self.completions[step].parsed

    @property
    def last(self) -> str | None:
        return list(self.outputs.values())[-1] if self.outputs else None

    @property
    def usage(self) -> dict[str, int]:
        inp = sum((c.usage or {}).get("input_tokens") or 0 for c in self.completions.values())
        out = sum((c.usage or {}).get("output_tokens") or 0 for c in self.completions.values())
        return {"input_tokens": inp, "output_tokens": out}

    @property
    def cost(self) -> float:
        return sum(c.cost or 0.0 for c in self.completions.values())

    @property
    def cost_complete(self) -> bool:
        """`False` quando algum passo teve custo desconhecido (modelo fora da tabela
        de preços) — nesse caso `cost` é **parcial**, não um total real."""
        return all(c.cost is not None for c in self.completions.values())


class Flow:
    def __init__(self, llm: LLM | None = None, *, debug: bool = False) -> None:
        self.default_llm = llm
        self.steps: list[Step] = []
        self.debug = debug

    def step(self, name, prompt, *, system=None, llm=None, output=None, schema=None) -> "Flow":
        self.steps.append(Step(name, prompt, system=system, llm=llm, output=output, schema=schema))
        return self

    def run(self, **context: Any) -> FlowResult:
        import sys

        ctx: dict[str, Any] = dict(context)
        outputs: dict[str, str] = {}
        completions: dict[str, Completion] = {}
        for n, s in enumerate(self.steps, 1):
            llm = s.llm or self.default_llm
            if llm is None:
                raise ValueError(f"O passo '{s.name}' não tem LLM e o Flow não tem padrão")
            if self.debug:
                print(f"\n=== passo {n}/{len(self.steps)}: {s.name} ===", file=sys.stderr)
            if s.schema is not None:
                comp = llm.parse(s.prompt, s.schema, system=s.system, **ctx)
            else:
                comp = llm.complete(s.prompt, system=s.system, **ctx)
            key = s.output or s.name
            ctx[key] = comp.text
            outputs[key] = comp.text
            completions[s.name] = comp
        return FlowResult(outputs=outputs, context=ctx, completions=completions)

    def __repr__(self) -> str:  # pragma: no cover
        return "Flow(" + " -> ".join(s.name for s in self.steps) + ")"
