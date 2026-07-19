"""Orquestração de agentes além do passo-a-passo linear.

O `Flow` é sequencial. O `Graph` adiciona:
- roteamento condicional: um agente roda e, com base na saída, escolhe o próximo;
- paralelo: roda vários agentes ao mesmo tempo e junta os resultados;
- composição livre: rotear para um bloco paralelo, ou paralelo seguido de rota.

O núcleo é async (usa `acomplete`/`aparse` dos LLMs). `run()` é um atalho
síncrono; em código já async (FastAPI) use `await graph.arun(...)`.
"""
from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .client import LLM
from .message import Completion

# Instrução padrão do `summarize=` (compacta a saída de cada ramo antes do join).
_DEFAULT_SUMMARIZE = (
    "Resuma o texto abaixo em no máximo 3 frases curtas, preservando números, "
    "nomes e conclusões. Responda só o resumo."
)


@dataclass
class AgentNode:
    name: str
    llm: LLM
    prompt: str
    system: str | None = None
    schema: Any = None


@dataclass
class ParallelNode:
    name: str
    branches: dict[str, tuple[LLM, str]]  # branch -> (llm, prompt)
    join: str | None = None
    system: str | None = None
    on_error: str = "raise"          # "raise" (derruba o run) | "skip" (ramo ausente)
    max_concurrency: int | None = None   # limite de ramos simultâneos (semáforo)
    summarize: Any = None            # None | True (instrução padrão) | str (instrução)


@dataclass
class GraphResult:
    outputs: dict[str, str]
    completions: dict[str, Completion]
    context: dict[str, Any]
    path: list[str]  # ordem em que os nós rodaram
    durations: dict[str, float] = field(default_factory=dict)  # wall-clock por nó/ramo (s)
    failures: dict[str, str] = field(default_factory=dict)     # ramo -> erro (on_error="skip")

    def __getitem__(self, key: str) -> str:
        return self.outputs[key]

    def parsed(self, node: str) -> Any:
        return self.completions[node].parsed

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
        """`False` quando algum nó teve custo desconhecido (modelo fora da tabela
        de preços) — nesse caso `cost` é **parcial** (soma só o que tinha preço),
        não um total real. `True` quando todos os nós foram precificados."""
        return all(c.cost is not None for c in self.completions.values())


# Router: recebe o contexto atual e devolve o nome do próximo nó (ou None p/ parar).
Router = Callable[[dict[str, Any]], "str | None"]


class Graph:
    def __init__(self, *, debug: bool = False) -> None:
        self.nodes: dict[str, AgentNode | ParallelNode] = {}
        self._edges: dict[str, tuple[str, Any]] = {}
        self.debug = debug

    # ----- definição -----
    def node(self, name, llm, prompt, *, system=None, schema=None) -> "Graph":
        self.nodes[name] = AgentNode(name, llm, prompt, system=system, schema=schema)
        return self

    def parallel(self, name, branches, *, join=None, system=None,
                 on_error="raise", max_concurrency=None, summarize=None) -> "Graph":
        """Bloco paralelo. `branches` = {nome: (llm, prompt)}; `join` = próximo nó.

        - `on_error`: `"raise"` (padrão, um ramo que falha derruba o run) ou `"skip"`
          (o ramo falho fica ausente do contexto do join — string vazia — e vai para
          `GraphResult.failures`; o fan-out entrega o parcial).
        - `max_concurrency`: teto de ramos simultâneos (semáforo). Evita rate limit
          quando há muitos ramos.
        - `summarize`: `True` (instrução padrão) ou uma instrução `str` — cada ramo
          resume a própria saída antes de ir ao join, cortando o input do join.
        """
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error deve ser 'raise' ou 'skip' (recebido: {on_error!r}).")
        self.nodes[name] = ParallelNode(
            name, dict(branches), join=join, system=system,
            on_error=on_error, max_concurrency=max_concurrency, summarize=summarize,
        )
        return self

    def then(self, frm, to) -> "Graph":
        """Aresta sequencial: depois de `frm`, vai pra `to`."""
        self._edges[frm] = ("then", to)
        return self

    def route(self, frm, router: Router) -> "Graph":
        """Aresta condicional: `router(ctx)` decide o próximo nó (ou None)."""
        self._edges[frm] = ("route", router)
        return self

    # ----- execução -----
    def _next(self, name: str, ctx: dict[str, Any]) -> str | None:
        node = self.nodes[name]
        if isinstance(node, ParallelNode):
            return node.join
        edge = self._edges.get(name)
        if edge is None:
            return None
        kind, value = edge
        nxt = value if kind == "then" else value(ctx)
        if nxt is not None and nxt not in self.nodes:
            raise ValueError(f"roteamento de '{name}' apontou para nó inexistente: '{nxt}'")
        return nxt

    async def _run_agent(self, node: AgentNode, ctx, completions, durations) -> None:
        t0 = time.perf_counter()
        if node.schema is not None:
            comp = await node.llm.aparse(node.prompt, node.schema, system=node.system, **ctx)
        else:
            comp = await node.llm.acomplete(node.prompt, system=node.system, **ctx)
        durations[node.name] = time.perf_counter() - t0
        ctx[node.name] = comp.text
        completions[node.name] = comp

    async def _run_parallel(self, node: ParallelNode, ctx, completions, durations, failures) -> None:
        sem = asyncio.Semaphore(node.max_concurrency) if node.max_concurrency else None

        async def branch(bname: str, llm: LLM, prompt: str):
            async def body():
                t0 = time.perf_counter()
                comp = await llm.acomplete(prompt, system=node.system, **ctx)
                dt = time.perf_counter() - t0
                texto, extra = comp.text, None
                if node.summarize:  # compacta a saída antes do join
                    instr = node.summarize if isinstance(node.summarize, str) else _DEFAULT_SUMMARIZE
                    t1 = time.perf_counter()
                    # {{__c}} evita re-templatar o conteúdo (substituição literal)
                    s = await llm.acomplete(instr + "\n\n---\n{{__c}}", system=node.system, __c=texto)
                    extra, texto = (s, time.perf_counter() - t1), s.text
                return comp, dt, texto, extra
            if sem is not None:
                async with sem:
                    return bname, *(await body())
            return bname, *(await body())

        names = list(node.branches)
        tasks = [branch(bn, llm, pr) for bn, (llm, pr) in node.branches.items()]
        gathered = await asyncio.gather(*tasks, return_exceptions=(node.on_error == "skip"))
        for name, res in zip(names, gathered):
            if isinstance(res, BaseException):  # só em on_error="skip"
                failures[name] = f"{type(res).__name__}: {res}"
                ctx[name] = ""  # placeholder p/ o join renderizar (declarado em failures)
                if self.debug:
                    print(f"  ✗ ramo '{name}' falhou (skip): {res}", file=sys.stderr)
                continue
            bname, comp, dt, texto, extra = res
            ctx[bname] = texto
            completions[bname] = comp
            durations[bname] = dt
            if extra is not None:  # summarize gerou uma 2ª chamada -> conta custo/tempo
                scomp, sdt = extra
                completions[f"{bname}:resumo"] = scomp
                durations[f"{bname}:resumo"] = sdt

    async def arun(self, start: str, **context: Any) -> GraphResult:
        ctx: dict[str, Any] = dict(context)
        completions: dict[str, Completion] = {}
        durations: dict[str, float] = {}
        failures: dict[str, str] = {}
        path: list[str] = []
        current: str | None = start
        while current is not None:
            if current not in self.nodes:
                raise ValueError(f"nó inicial '{current}' não existe")
            node = self.nodes[current]
            path.append(current)
            if self.debug:
                kind = "∥ paralelo" if isinstance(node, ParallelNode) else "agente"
                print(f"\n=== nó: {current} ({kind}) ===", file=sys.stderr)
            if isinstance(node, ParallelNode):
                await self._run_parallel(node, ctx, completions, durations, failures)
            else:
                await self._run_agent(node, ctx, completions, durations)
            current = self._next(current, ctx)
        outputs = {k: v for k, v in ctx.items() if k in completions}
        return GraphResult(outputs=outputs, completions=completions, context=ctx,
                           path=path, durations=durations, failures=failures)

    def run(self, start: str, **context: Any) -> GraphResult:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.arun(start, **context))
        raise RuntimeError(
            "Há um event loop ativo. Use 'await graph.arun(...)' em vez de 'graph.run(...)'."
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"Graph(nós={list(self.nodes)})"
