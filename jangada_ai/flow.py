"""Fluxos: encadeie passos onde a saída de um vira variável do próximo."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .client import LLM
from .graph import check_reserved, latest_key, visit_key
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
        return self.completions[latest_key(step, self.completions)].parsed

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
        check_reserved([output or name], "Flow.step")
        self.steps.append(Step(name, prompt, system=system, llm=llm, output=output, schema=schema))
        return self

    # ----- execução (sync e async compartilham preparo/registro) -----
    def _prepare(self, context: dict[str, Any]) -> dict[str, Any]:
        check_reserved(context, "Flow.run (variáveis de contexto)")
        return dict(context)

    def _llm_for(self, s: Step, n: int) -> LLM:
        import sys

        llm = s.llm or self.default_llm
        if llm is None:
            raise ValueError(f"O passo '{s.name}' não tem LLM e o Flow não tem padrão")
        if self.debug:
            print(f"\n=== passo {n}/{len(self.steps)}: {s.name} ===", file=sys.stderr)
        return llm

    @staticmethod
    def _record(s: Step, comp: Completion, ctx, outputs, completions) -> None:
        key = s.output or s.name
        ctx[key] = comp.text
        outputs[key] = comp.text
        # passo com nome repetido: `nome#2`... (antes sobrescrevia e subcontava o custo)
        completions[visit_key(s.name, completions)] = comp

    def run(self, **context: Any) -> FlowResult:
        ctx = self._prepare(context)
        outputs: dict[str, str] = {}
        completions: dict[str, Completion] = {}
        for n, s in enumerate(self.steps, 1):
            llm = self._llm_for(s, n)
            if s.schema is not None:
                comp = llm.parse(s.prompt, s.schema, system=s.system, **ctx)
            else:
                comp = llm.complete(s.prompt, system=s.system, **ctx)
            self._record(s, comp, ctx, outputs, completions)
        return FlowResult(outputs=outputs, context=ctx, completions=completions)

    async def arun(self, **context: Any) -> FlowResult:
        """Versão async de `run` (usa `aparse`/`acomplete`) — mesma semântica."""
        ctx = self._prepare(context)
        outputs: dict[str, str] = {}
        completions: dict[str, Completion] = {}
        for n, s in enumerate(self.steps, 1):
            llm = self._llm_for(s, n)
            if s.schema is not None:
                comp = await llm.aparse(s.prompt, s.schema, system=s.system, **ctx)
            else:
                comp = await llm.acomplete(s.prompt, system=s.system, **ctx)
            self._record(s, comp, ctx, outputs, completions)
        return FlowResult(outputs=outputs, context=ctx, completions=completions)

    def __repr__(self) -> str:  # pragma: no cover
        return "Flow(" + " -> ".join(s.name for s in self.steps) + ")"
