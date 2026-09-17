"""Agentes e times (Tema B3) — compõe `run_agent`/`Graph`/`RAG`, sem infra nova.

- `Agent`: um LLM com **papel/objetivo** + tools (function calling) e/ou um
  `MCPClient`, com **memória** opcional (longo prazo via RAG). Roda o loop de
  tool calling até a resposta final (`run`/`arun`).
- `Squad`: orquestra vários `Agent`. Processo **sequencial** (handoff: a saída de
  um vira contexto do próximo) ou **hierárquico** (um `manager` que **delega**
  subtarefas aos membros via tools geradas automaticamente).
- `RAGMemory`: memória de longo prazo sobre um `RAG` (recall = busca; remember =
  indexa). `plan()`: decompõe um objetivo em tarefas (structured output).

Tudo aqui é Python puro (só usa `Message`/`Completion`/`to_tool` + a própria lib).
"""
from __future__ import annotations

import inspect
import re
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

from .message import Message
from .tools import to_tool


# ----------------------------- memória -----------------------------

class RAGMemory:
    """Memória de longo prazo sobre um `RAG` (do `jangada_ai.rag`). `recall`
    busca trechos relevantes; `remember` indexa o que aconteceu."""

    def __init__(self, rag: Any, *, k: int = 3) -> None:
        self._rag = rag
        self.k = k

    def recall(self, query: str) -> str:
        try:
            results = self._rag.search(query, k=self.k)
        except Exception:
            return ""
        return "\n".join(getattr(getattr(r, "chunk", None), "content", "") for r in results).strip()

    def remember(self, text: str) -> None:
        try:
            self._rag.add_texts([text])
        except Exception:
            pass


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "agente"


def _merge_usage(acc: dict[str, int], usage: dict | None) -> None:
    for k, v in (usage or {}).items():
        if isinstance(v, (int, float)):
            acc[k] = acc.get(k, 0) + v


def _warn_limit(comp: Any, max_iterations: int) -> Any:
    """Avisa quando o loop parou por bater em max_iterations com tool_calls
    ainda pendentes — sem isso, o `comp`/`AgentResult` devolvido passa por
    resposta final em silêncio, quando na verdade é só o último passo do loop."""
    if comp is not None and comp.tool_calls:
        warnings.warn(
            f"agente atingiu max_iterations={max_iterations} com tool_calls "
            "pendentes; a resposta devolvida não é a final do modelo. Aumente "
            "max_iterations se a tarefa precisar de mais rodadas.",
            stacklevel=3,
        )
    return comp


# ----------------------------- resultados -----------------------------

@dataclass
class AgentResult:
    text: str
    messages: list[Message] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    cost: float = 0.0
    # False se alguma chamada teve custo desconhecido (modelo sem preço) -> `cost`
    # é parcial (soma só o que tinha preço), não um total real.
    cost_complete: bool = True
    iterations: int = 0
    # True quando o loop parou por bater em max_iterations com tool_calls
    # ainda pendentes — `text`/`messages` NÃO são a resposta final do modelo,
    # são o último passo do loop. Sem este campo isso passava em silêncio.
    stopped_by_limit: bool = False
    # {"call", "result", "is_error"} de TODAS as tool calls do turno (function
    # tools e MCP), na ordem — útil para observabilidade/auditoria.
    tool_trace: list[dict] = field(default_factory=list)


@dataclass
class SquadStep:
    """Métricas de um agente na cadeia sequencial (observabilidade por salto)."""
    role: str
    usage: dict[str, int] = field(default_factory=dict)
    cost: float = 0.0
    cost_complete: bool = True
    dt: float = 0.0     # wall-clock do agente (s)


@dataclass
class SquadResult:
    text: str                                   # saída do último agente (ou do manager)
    outputs: dict[str, str] = field(default_factory=dict)   # papel -> saída
    usage: dict[str, int] = field(default_factory=dict)
    cost: float = 0.0
    # False se algum agente teve custo desconhecido -> `cost` é parcial (ver AgentResult).
    cost_complete: bool = True
    steps: list[SquadStep] = field(default_factory=list)    # métricas por agente (sequencial)


# ----------------------------- agente -----------------------------

class Agent:
    """Um agente: LLM + papel/objetivo + tools/MCP + memória opcional.

        from jangada_ai import LLM, Agent

        def clima(cidade: str) -> str:
            "Retorna o clima de uma cidade."
            return f"ensolarado em {cidade}"

        pesquisador = Agent(LLM("openai", "gpt-4o-mini"),
                            role="Meteorologista", goal="informar o clima",
                            tools=[clima])
        print(pesquisador.run("Como está o clima em Recife?").text)

    `tools` são **callables** (a função é executada localmente). Para um servidor
    MCP, passe `mcp_client=MCPClient(...)` — disponível só no `arun` (async).
    `mcp_allowed_tools` restringe quais tools do MCP ficam visíveis. `on_tool_call`/
    `on_tool_result` (sync ou async no `arun`; só sync no `run`) rodam a cada tool
    call (function ou MCP) — se `on_tool_call` devolver `False`, a chamada é vetada.
    `mcp_tools_cache` pula o `list_tools()` do MCP (e o round-trip que ele faz) toda
    vez que `arun`/`astream` roda — liste uma vez com `await mcp_tools(mcp_client)`
    e passe aqui; sem isso, cada chamada relista as tools do zero (mesmo com
    `keep_alive=True` no `MCPClient`, que só evita reabrir a CONEXÃO).
    `mcp_allowed_tools` continua sendo aplicado por cima de `mcp_tools_cache`
    (filtra a lista já pronta), então dá pra listar sem filtro e restringir
    por instância.
    """

    def __init__(
        self,
        llm: Any,
        *,
        role: str = "assistente",
        goal: str | None = None,
        backstory: str | None = None,
        tools: list[Callable[..., Any]] | None = None,
        mcp_client: Any = None,
        mcp_allowed_tools: list[str] | None = None,
        mcp_tools_cache: list[Any] | None = None,
        on_tool_call: Callable[..., Any] | None = None,
        on_tool_result: Callable[..., Any] | None = None,
        memory: Any = None,
        max_iterations: int = 8,
    ) -> None:
        self.llm = llm
        self.role = role
        self.goal = goal
        self.backstory = backstory
        self.mcp_client = mcp_client
        self.mcp_allowed_tools = mcp_allowed_tools
        self.mcp_tools_cache = mcp_tools_cache
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.memory = memory
        self.max_iterations = max_iterations
        # function tools: guarda o schema (Tool) e o callable por nome
        self._tools = [to_tool(t) for t in (tools or [])]
        self._fns: dict[str, Callable[..., Any]] = {
            t.name: fn for t, fn in zip(self._tools, tools or [])
        }

    # --- prompts ---
    def system_prompt(self) -> str:
        linhas = [f"Você é {self.role}."]
        if self.goal:
            linhas.append(f"Seu objetivo: {self.goal}.")
        if self.backstory:
            linhas.append(self.backstory)
        return " ".join(linhas)

    def card(self, *, url: str | None = None, version: str = "1.0.0") -> dict[str, Any]:
        """Metadados descobríveis do agente, no vocabulário do **Agent Card** A2A.

        Útil para catálogos/descoberta (ex.: servir um `GET /.well-known/agent.json`
        ou um `GET /agents` num servidor A2A próprio). A lib **não** fala o protocolo
        A2A por HTTP (envelope JSON-RPC, SSE, autenticação) — isso fica a cargo da
        aplicação; aqui ela só entrega os metadados prontos para serem servidos.

        Segue os campos da especificação A2A (`name`, `description`, `version`,
        `url`, `capabilities`, `skills`); `url`/`version` vêm de fora porque a lib
        não conhece o endpoint do deploy. `capabilities.streaming=True` reflete que
        o agente suporta `astream`.
        """
        descricao = " ".join(p for p in (self.goal, self.backstory) if p) or self.role
        return {
            "name": self.role,
            "description": descricao,
            "version": version,
            "url": url,
            "capabilities": {"streaming": True, "pushNotifications": False},
            "defaultInputModes": ["text/plain"],
            "defaultOutputModes": ["text/plain"],
            "skills": [
                {
                    "id": t.name,
                    "name": t.name,
                    "description": t.description,
                    "tags": [],
                    "parameters": t.parameters,
                }
                for t in self._tools
            ],
        }

    def _initial_history(
        self, task: str, context: str | None, history: list[Message] | None = None
    ) -> list[Message]:
        # `history` = turnos anteriores fiéis (continuidade multi-turno); a nova
        # tarefa entra como a última mensagem do usuário, após esse histórico.
        msgs = list(history) if history else []
        partes: list[str] = []
        if self.memory is not None:
            lembrado = self.memory.recall(task)
            if lembrado:
                partes.append(f"Memória relevante:\n{lembrado}")
        if context:
            partes.append(f"Contexto recebido:\n{context}")
        partes.append(f"Tarefa:\n{task}")
        msgs.append(Message("user", "\n\n".join(partes)))
        return msgs

    def _remember(self, task: str, resposta: str) -> None:
        if self.memory is not None and resposta:
            self.memory.remember(f"[{self.role}] Tarefa: {task}\nResposta: {resposta}")

    async def _mcp_agent_tools(self) -> list[Any]:
        if self.mcp_client is None:
            return []
        if self.mcp_tools_cache is not None:
            tools = self.mcp_tools_cache
            if self.mcp_allowed_tools is not None:
                # mcp_tools_cache= já vem pronta, mas mcp_allowed_tools= ainda
                # tem que valer — do contrário seria o mesmo bug de "filtro
                # ignorado em silêncio" corrigido no Gemini.
                permitidas = set(self.mcp_allowed_tools)
                tools = [t for t in tools if t.name in permitidas]
            return tools
        from .mcp import mcp_tools
        return await mcp_tools(self.mcp_client, allowed_tools=self.mcp_allowed_tools)

    # --- execução sync (function tools) ---
    def run(
        self, task: str, *, context: str | None = None,
        history: list[Message] | None = None,
    ) -> AgentResult:
        history = self._initial_history(task, context, history)
        usage: dict[str, int] = {}
        cost = 0.0
        cost_known = True
        trace: list[dict] = []
        comp = None
        i = 0
        for i in range(1, self.max_iterations + 1):
            comp = self.llm.complete(None, history=history, system=self.system_prompt(),
                                     tools=self._tools or None)
            if comp.cost is None:
                cost_known = False
            cost += comp.cost or 0.0
            _merge_usage(usage, comp.usage)
            if not comp.tool_calls:
                break
            history.append(comp.assistant_message())
            results = []
            for c in comp.tool_calls:
                r = self._exec_sync(c)
                trace.append({"call": c, "result": r.content, "is_error": r.is_error})
                results.append(r)
            history.append(Message.tool_results(*results))
        else:
            comp = _warn_limit(comp, self.max_iterations)
        texto = comp.text if comp else ""
        self._remember(task, texto)
        return AgentResult(text=texto, messages=history, usage=usage, cost=cost,
                           cost_complete=cost_known, iterations=i,
                           stopped_by_limit=bool(comp and comp.tool_calls),
                           tool_trace=trace)

    def _exec_sync(self, call: Any) -> Any:
        if self.on_tool_call is not None:
            veto = self.on_tool_call(call)
            if inspect.isawaitable(veto):  # callback async não roda no loop sync
                if inspect.iscoroutine(veto):
                    veto.close()
                return call.result("on_tool_call é assíncrono: use Agent.arun (não run)", is_error=True)
            if veto is False:
                result = call.result("chamada de tool vetada por on_tool_call", is_error=True)
                if self.on_tool_result is not None:
                    self.on_tool_result(call, result)
                return result
        fn = self._fns.get(call.name)
        if fn is None:
            result = call.result(f"tool desconhecida: {call.name}", is_error=True)
        else:
            try:
                saida = fn(**call.args)
                if inspect.isawaitable(saida):  # tool async não roda no loop sync
                    if inspect.iscoroutine(saida):
                        saida.close()
                    result = call.result(
                        f"tool {call.name} é assíncrona: use Agent.arun (não run)",
                        is_error=True,
                    )
                else:
                    result = call.result(str(saida))
            except Exception as e:  # erro vira tool_result p/ o modelo reagir
                result = call.result(f"erro ao executar {call.name}: {e}", is_error=True)
        if self.on_tool_result is not None:
            self.on_tool_result(call, result)
        return result

    # --- execução async (function tools + MCP) ---
    async def arun(
        self, task: str, *, context: str | None = None,
        history: list[Message] | None = None,
    ) -> AgentResult:
        tools = list(self._tools) + await self._mcp_agent_tools()
        history = self._initial_history(task, context, history)
        usage: dict[str, int] = {}
        cost = 0.0
        cost_known = True
        trace: list[dict] = []
        comp = None
        i = 0
        for i in range(1, self.max_iterations + 1):
            comp = await self.llm.acomplete(None, history=history, system=self.system_prompt(),
                                            tools=tools or None)
            if comp.cost is None:
                cost_known = False
            cost += comp.cost or 0.0
            _merge_usage(usage, comp.usage)
            if not comp.tool_calls:
                break
            history.append(comp.assistant_message())
            results = []
            for c in comp.tool_calls:
                r = await self._exec_async(c)
                trace.append({"call": c, "result": r.content, "is_error": r.is_error})
                results.append(r)
            history.append(Message.tool_results(*results))
        else:
            comp = _warn_limit(comp, self.max_iterations)
        texto = comp.text if comp else ""
        self._remember(task, texto)
        return AgentResult(text=texto, messages=history, usage=usage, cost=cost,
                           cost_complete=cost_known, iterations=i,
                           stopped_by_limit=bool(comp and comp.tool_calls),
                           tool_trace=trace)

    async def _exec_async(self, call: Any) -> Any:
        if self.on_tool_call is not None:
            from .mcp import _maybe_await
            veto = await _maybe_await(self.on_tool_call, call)
            if veto is False:
                result = call.result("chamada de tool vetada por on_tool_call", is_error=True)
                if self.on_tool_result is not None:
                    await _maybe_await(self.on_tool_result, call, result)
                return result
        if call.name in self._fns:
            try:
                saida = self._fns[call.name](**call.args)
                if inspect.isawaitable(saida):  # tool async: aguarda a corrotina
                    saida = await saida
                result = call.result(str(saida))
            except Exception as e:
                result = call.result(f"erro ao executar {call.name}: {e}", is_error=True)
        elif self.mcp_client is not None:
            from .mcp import tool_result_text
            try:
                res = await self.mcp_client.call_tool(call.name, call.args)
                # isError=True é uma chamada MCP bem-sucedida que a tool
                # reportou como falha — sem isso o modelo não sabe que deu erro.
                result = call.result(tool_result_text(res), is_error=bool(getattr(res, "isError", False)))
            except Exception as e:
                result = call.result(f"erro na tool MCP {call.name}: {e}", is_error=True)
        else:
            result = call.result(f"tool desconhecida: {call.name}", is_error=True)
        if self.on_tool_result is not None:
            from .mcp import _maybe_await
            await _maybe_await(self.on_tool_result, call, result)
        return result

    # --- streaming (resposta final token-a-token) ---
    async def astream(
        self, task: str, *, context: str | None = None,
        history: list[Message] | None = None,
    ):
        """Streama a **resposta final** do agente token-a-token.

        As tool-calls (function tools e MCP) são resolvidas internamente via
        `acomplete` (não há streaming durante a fase de tools, pois o protocolo
        de stream não expõe `tool_calls`); quando o modelo chega à resposta
        final, ela é emitida incrementalmente via `llm.astream`. Se o agente não
        tem tools, streama direto, sem chamada extra.
        """
        tools = list(self._tools) + await self._mcp_agent_tools()
        hist = self._initial_history(task, context, history)
        if tools:  # resolve as tool-calls antes de streamar a resposta final
            for _ in range(1, self.max_iterations + 1):
                comp = await self.llm.acomplete(None, history=hist,
                                                system=self.system_prompt(), tools=tools or None)
                if not comp.tool_calls:
                    break
                hist.append(comp.assistant_message())
                results = [await self._exec_async(c) for c in comp.tool_calls]
                hist.append(Message.tool_results(*results))
        partes: list[str] = []
        async for token in self.llm.astream(None, history=hist, system=self.system_prompt()):
            partes.append(token)
            yield token
        self._remember(task, "".join(partes))


# ----------------------------- time (squad) -----------------------------

class Squad:
    """Orquestra vários `Agent`.

    - **Sequencial** (padrão): cada agente roda em ordem e recebe a saída do
      anterior como contexto (handoff).
    - **Hierárquico** (`manager=`): um agente "gerente" recebe tools
      `delegar_para_<papel>` geradas a partir dos membros e decide a quem delegar.

        squad = Squad([pesquisador, escritor])
        print(squad.run("Escreva sobre jangadas").text)

        # com gerente que delega:
        squad = Squad([pesquisador, escritor], manager=Agent(llm, role="Gerente"))
    """

    def __init__(self, agents: list[Agent], *, manager: Agent | None = None,
                 context: str = "last") -> None:
        if not agents:
            raise ValueError("Squad precisa de pelo menos um agente.")
        if context not in ("last", "full"):
            raise ValueError(f"context deve ser 'last' ou 'full' (recebido: {context!r}).")
        self.agents = agents
        self.manager = manager
        # handoff sequencial: "last" (padrão) passa só a saída do agente anterior;
        # "full" passa o transcript acumulado (todas as saídas rotuladas por papel).
        self.context = context

    def _handoff_context(self, contexto: str | None, transcript: list[str]) -> str | None:
        return ("\n\n".join(transcript) or None) if self.context == "full" else contexto

    # --- sequencial ---
    def _run_sequential(self, task: str) -> SquadResult:
        contexto: str | None = None
        transcript: list[str] = []
        outputs: dict[str, str] = {}
        usage: dict[str, int] = {}
        cost = 0.0
        cost_known = True
        texto = ""
        steps: list[SquadStep] = []
        for agent in self.agents:
            t0 = time.perf_counter()
            res = agent.run(task, context=self._handoff_context(contexto, transcript))
            dt = time.perf_counter() - t0
            outputs[agent.role] = res.text
            contexto = res.text          # handoff
            transcript.append(f"[{agent.role}]\n{res.text}")
            texto = res.text
            _merge_usage(usage, res.usage)
            cost += res.cost
            cost_known = cost_known and res.cost_complete
            steps.append(SquadStep(agent.role, dict(res.usage), res.cost, res.cost_complete, dt))
        return SquadResult(text=texto, outputs=outputs, usage=usage, cost=cost,
                           cost_complete=cost_known, steps=steps)

    # --- hierárquico (delegação) ---
    def _delegation_tools(self) -> list[Callable[..., Any]]:
        ferramentas: list[Callable[..., Any]] = []
        for membro in self.agents:
            def faz(m: Agent) -> Callable[[str], str]:
                def delegar(tarefa: str) -> str:
                    return m.run(tarefa).text
                delegar.__name__ = f"delegar_para_{_slug(m.role)}"
                delegar.__doc__ = (f"Delega uma subtarefa ao agente '{m.role}'"
                                   + (f" ({m.goal})" if m.goal else "") + " e retorna a resposta dele.")
                return delegar
            ferramentas.append(faz(membro))
        return ferramentas

    def _manager_agent(self) -> Agent:
        m = self.manager
        return Agent(m.llm, role=m.role, goal=m.goal, backstory=m.backstory,
                     tools=[*self._fns_of(m), *self._delegation_tools()],
                     memory=m.memory, max_iterations=m.max_iterations)

    @staticmethod
    def _fns_of(agent: Agent) -> list[Callable[..., Any]]:
        return list(agent._fns.values())

    def run(self, task: str) -> SquadResult:
        if self.manager is None:
            return self._run_sequential(task)
        res = self._manager_agent().run(task)
        return SquadResult(text=res.text, outputs={self.manager.role: res.text},
                          usage=res.usage, cost=res.cost, cost_complete=res.cost_complete)

    async def arun(self, task: str) -> SquadResult:
        if self.manager is not None:
            res = await self._manager_agent().arun(task)
            return SquadResult(text=res.text, outputs={self.manager.role: res.text},
                              usage=res.usage, cost=res.cost, cost_complete=res.cost_complete)
        contexto: str | None = None
        transcript: list[str] = []
        outputs: dict[str, str] = {}
        usage: dict[str, int] = {}
        cost = 0.0
        cost_known = True
        texto = ""
        steps: list[SquadStep] = []
        for agent in self.agents:
            t0 = time.perf_counter()
            res = await agent.arun(task, context=self._handoff_context(contexto, transcript))
            dt = time.perf_counter() - t0
            outputs[agent.role] = res.text
            contexto = res.text
            transcript.append(f"[{agent.role}]\n{res.text}")
            texto = res.text
            _merge_usage(usage, res.usage)
            cost += res.cost
            cost_known = cost_known and res.cost_complete
            steps.append(SquadStep(agent.role, dict(res.usage), res.cost, res.cost_complete, dt))
        return SquadResult(text=texto, outputs=outputs, usage=usage, cost=cost,
                           cost_complete=cost_known, steps=steps)


# ----------------------------- planejamento -----------------------------

def plan(llm: Any, goal: str, *, max_tasks: int = 5) -> list[str]:
    """Decompõe um objetivo numa lista ordenada de tarefas (structured output).

        for tarefa in plan(llm, "Lançar uma newsletter sobre IA"):
            ...
    """
    from pydantic import BaseModel

    class _Plano(BaseModel):
        tarefas: list[str]

    comp = llm.parse(
        f"Decomponha o objetivo abaixo em até {max_tasks} tarefas claras, "
        f"ordenadas e acionáveis. Objetivo:\n{goal}",
        _Plano,
    )
    return list(comp.parsed.tarefas)[:max_tasks]
