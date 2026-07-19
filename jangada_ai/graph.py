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
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .client import LLM
from .message import Completion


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


@dataclass
class GraphResult:
    outputs: dict[str, str]
    completions: dict[str, Completion]
    context: dict[str, Any]
    path: list[str]  # ordem em que os nós rodaram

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

    def parallel(self, name, branches, *, join=None, system=None) -> "Graph":
        """Bloco paralelo. `branches` = {nome: (llm, prompt)}; `join` = próximo nó."""
        self.nodes[name] = ParallelNode(name, dict(branches), join=join, system=system)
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

    async def _run_agent(self, node: AgentNode, ctx, completions) -> None:
        if node.schema is not None:
            comp = await node.llm.aparse(node.prompt, node.schema, system=node.system, **ctx)
        else:
            comp = await node.llm.acomplete(node.prompt, system=node.system, **ctx)
        ctx[node.name] = comp.text
        completions[node.name] = comp

    async def _run_parallel(self, node: ParallelNode, ctx, completions) -> None:
        async def branch(bname: str, llm: LLM, prompt: str):
            comp = await llm.acomplete(prompt, system=node.system, **ctx)
            return bname, comp

        results = await asyncio.gather(
            *[branch(bn, llm, pr) for bn, (llm, pr) in node.branches.items()]
        )
        for bname, comp in results:
            ctx[bname] = comp.text
            completions[bname] = comp

    async def arun(self, start: str, **context: Any) -> GraphResult:
        ctx: dict[str, Any] = dict(context)
        completions: dict[str, Completion] = {}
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
                await self._run_parallel(node, ctx, completions)
            else:
                await self._run_agent(node, ctx, completions)
            current = self._next(current, ctx)
        outputs = {k: v for k, v in ctx.items() if k in completions}
        return GraphResult(outputs=outputs, completions=completions, context=ctx, path=path)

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
