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

import copy
import inspect
import logging
import re
import time
import unicodedata
import warnings
from dataclasses import dataclass, field
from os import PathLike
from typing import Any, Callable

from .message import Message
from .tools import Tool, apply_approval, coerce_args, to_tool

_log = logging.getLogger("jangada_ai")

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
        except Exception as e:  # memória é best-effort, mas não some em silêncio
            _log.warning("RAGMemory.recall falhou: %s: %s", type(e).__name__, e)
            return ""
        return "\n".join(getattr(getattr(r, "chunk", None), "content", "") for r in results).strip()

    def remember(self, text: str) -> None:
        try:
            self._rag.add_texts([text])
        except Exception as e:
            _log.warning("RAGMemory.remember falhou: %s: %s", type(e).__name__, e)


_PREFIXO_DELEGAR = "delegar_para_"
_MAX_TOOL_NAME = 64  # limite de nome de tool (OpenAI e compatíveis)


def _slug(s: str, *, max_len: int = _MAX_TOOL_NAME) -> str:
    """Slug ASCII para nome de tool: translitera acentos (NFKD) antes de
    descartar o que não é [a-z0-9]; vazio (ex.: papel não latino) vira "agente"."""
    ascii_ = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_.lower()).strip("_") or "agente"
    return slug[:max_len].strip("_") or "agente"


def _unique(base: str, usados: set[str], *, sep: str = "_", max_len: int | None = None) -> str:
    """`base` se livre; senão `base{sep}2`, `base{sep}3`... (respeitando max_len)."""
    nome, n = base, 1
    while nome in usados:
        n += 1
        sufixo = f"{sep}{n}"
        corte = base[: max_len - len(sufixo)] if max_len else base
        nome = f"{corte}{sufixo}"
    usados.add(nome)
    return nome


def _merge_usage(acc: dict[str, int], usage: dict | None) -> None:
    for k, v in (usage or {}).items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            acc[k] = acc.get(k, 0) + v
        elif isinstance(v, dict):  # ex.: server_tool_requests {"web_search": n}
            sub = acc.setdefault(k, {})
            if isinstance(sub, dict):
                for kk, vv in v.items():
                    if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                        sub[kk] = sub.get(kk, 0) + vv


def _trace_server(trace: list[dict], comp: Any) -> None:
    """Execuções de tools NATIVAS (feitas pelo provider) entram no `tool_trace`
    marcadas com `"server": True` — o agente não as executa, só registra."""
    for stc in getattr(comp, "server_tool_calls", None) or []:
        trace.append({"call": stc, "result": stc.output, "is_error": False, "server": True})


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


def _warn_budget(comp: Any, gasto: float, max_cost: float) -> None:
    """Avisa quando o loop parou por bater em `max_cost` com tool_calls pendentes."""
    warnings.warn(
        f"agente atingiu max_cost={max_cost} (gasto: {gasto:.6f}) com tool_calls "
        "pendentes; a resposta devolvida não é a final do modelo. Aumente max_cost "
        "se a tarefa precisar de mais rodadas.",
        stacklevel=3,
    )


def _check_tool_timeout(tool_timeout: float | None) -> float | None:
    if tool_timeout is not None and not tool_timeout > 0:
        raise ValueError(f"tool_timeout precisa ser maior que zero (recebido: {tool_timeout!r}).")
    return tool_timeout


def _timeout_msg(nome: str, prazo: float, origem: str = "tool_timeout") -> str:
    return f"tool {nome} excedeu o prazo de {prazo:g}s ({origem}) e foi interrompida"


class _ToolTimeout(Exception):
    """Prazo da tool estourado (interno: vira tool_result de erro)."""


def _call_with_deadline(fn: Callable[[], Any], prazo: float | None) -> Any:
    """Roda `fn` (sync) com prazo. Sem prazo, roda direto na thread atual. Com
    prazo, roda numa thread daemon e para de esperar quando o prazo estoura: a
    thread NÃO é morta (Python não mata thread), então efeitos colaterais da tool
    podem acontecer depois. Exceção da própria tool (inclusive `TimeoutError`) é
    repassada como está, sem virar estouro de prazo."""
    if prazo is None:
        return fn()
    import threading

    caixa: dict[str, Any] = {}

    def alvo() -> None:
        try:
            caixa["ok"] = fn()
        except BaseException as e:  # noqa: BLE001 - repassado para quem chamou
            caixa["erro"] = e

    t = threading.Thread(target=alvo, name="jangada-tool", daemon=True)
    t.start()
    t.join(prazo)
    if t.is_alive():
        raise _ToolTimeout
    if "erro" in caixa:
        raise caixa["erro"]
    return caixa.get("ok")


async def _await_with_deadline(aw: Any, prazo: float | None) -> Any:
    """Aguarda `aw` com prazo; no estouro cancela a tarefa e levanta `_ToolTimeout`.
    Usa `asyncio.wait` (não `wait_for`) para não confundir um `TimeoutError`
    levantado pela própria tool com o estouro do prazo."""
    if prazo is None:
        return await aw
    import asyncio

    tarefa = asyncio.ensure_future(aw)
    feitas, _ = await asyncio.wait({tarefa}, timeout=prazo)
    if not feitas:
        tarefa.cancel()
        raise _ToolTimeout
    return tarefa.result()


def _check_run_timeout(run_timeout: float | None) -> float | None:
    if run_timeout is not None and not run_timeout > 0:
        raise ValueError(f"run_timeout precisa ser maior que zero (recebido: {run_timeout!r}).")
    return run_timeout


class _RunTimeout(Exception):
    """Prazo da execução inteira (`run_timeout`) estourado (interno)."""


def _fim(run_timeout: float | None) -> float | None:
    """Instante (monotonic) em que a execução precisa parar; None = sem prazo."""
    if run_timeout is None:
        return None
    import time

    return time.monotonic() + run_timeout


def _restante(fim: float | None) -> float | None:
    if fim is None:
        return None
    import time

    return fim - time.monotonic()


def _esgotou(fim: float | None) -> bool:
    resta = _restante(fim)
    return resta is not None and resta <= 0


def _sync_until(fn: Callable[[], Any], fim: float | None) -> Any:
    """Roda `fn` (sync) até o fim da execução; estourou, levanta `_RunTimeout`.
    Com prazo, `fn` roda numa thread que não é morta (como no `tool_timeout`)."""
    if fim is None:
        return fn()
    resta = _restante(fim)
    if resta is None or resta <= 0:
        raise _RunTimeout
    try:
        return _call_with_deadline(fn, resta)
    except _ToolTimeout:
        raise _RunTimeout from None


async def _async_until(aw: Any, fim: float | None) -> Any:
    """Aguarda `aw` até o fim da execução; estourou, cancela e levanta `_RunTimeout`."""
    if fim is None:
        return await aw
    resta = _restante(fim)
    if resta is None or resta <= 0:
        if inspect.iscoroutine(aw):
            aw.close()
        raise _RunTimeout
    try:
        return await _await_with_deadline(aw, resta)
    except _ToolTimeout:
        raise _RunTimeout from None


def _warn_run_timeout(run_timeout: float) -> None:
    warnings.warn(
        f"agente atingiu run_timeout={run_timeout:g}s antes da resposta final; a "
        "resposta devolvida não é a final do modelo. Aumente run_timeout ou retome "
        "com history=result.messages.",
        stacklevel=3,
    )


def _sem_prazo_msg(nome: str, run_timeout: float, interrompida: bool) -> str:
    acao = "foi interrompida" if interrompida else "não foi executada"
    return f"tool {nome} {acao}: o prazo da execução de {run_timeout:g}s (run_timeout) acabou"


def _check_max_cost(max_cost: float | None) -> float | None:
    if max_cost is not None and max_cost < 0:
        raise ValueError(f"max_cost não pode ser negativo (recebido: {max_cost!r}).")
    return max_cost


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
    # True quando o loop parou por bater em `max_cost` com tool_calls ainda
    # pendentes (as tools pedidas não foram executadas). Como em
    # `stopped_by_limit`, `text` NÃO é a resposta final do modelo.
    stopped_by_budget: bool = False
    # True quando a execução parou por bater em `run_timeout` antes da resposta
    # final. `text` NÃO é a resposta final; `messages` termina num ponto válido
    # para retomar (tool calls sem resultado recebem um tool_result de erro).
    stopped_by_timeout: bool = False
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
    # métricas por agente (sequencial) ou por delegação (hierárquico)
    steps: list[SquadStep] = field(default_factory=list)
    # True se o time parou por bater em `max_cost`: algum agente parou no meio,
    # um agente da sequência não rodou ou uma delegação foi recusada.
    stopped_by_budget: bool = False
    # True se o time parou por bater em `run_timeout`: algum agente parou no
    # meio, um agente da sequência não rodou ou uma delegação foi recusada.
    stopped_by_timeout: bool = False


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
    call (function ou MCP) — se `on_tool_call` devolver `False`, a chamada é vetada;
    `ToolDenied("motivo")` veta mandando o motivo ao modelo e `ToolApproved(
    override_args={...})` executa com outros argumentos (o `tool_trace` guarda o
    pedido original do modelo; o `on_tool_result` recebe a chamada executada).
    `mcp_tools_cache` pula o `list_tools()` do MCP (e o round-trip que ele faz) toda
    vez que `arun`/`astream` roda — liste uma vez com `await mcp_tools(mcp_client)`
    e passe aqui; sem isso, cada chamada relista as tools do zero (mesmo com
    `keep_alive=True` no `MCPClient`, que só evita reabrir a CONEXÃO).
    `mcp_allowed_tools` continua sendo aplicado por cima de `mcp_tools_cache`
    (filtra a lista já pronta), então dá pra listar sem filtro e restringir
    por instância.

    `max_cost` (US$) é um teto de custo por execução (`run`/`arun`/`astream`):
    depois de cada chamada ao modelo a lib soma o custo e, se o total chegou ao
    teto e o modelo ainda pediu tools, para sem executá-las e devolve
    `stopped_by_budget=True`. A checagem é entre passos, então o total pode passar
    do teto pelo custo de uma chamada. Chamadas sem preço conhecido
    (`cost_complete=False`) não contam.

    `parallel_tool_calls=False` pede ao modelo no máximo uma tool call por passo
    (útil quando uma tool depende do resultado da outra). `None` mantém o padrão
    do provider. Veja `LLM.complete` para o suporte por provider.

    `tool_timeout` (segundos) é o prazo de cada tool call (function tool ou MCP).
    Estourou, o modelo recebe um tool_result de erro ("excedeu o prazo") e o loop
    segue, como em qualquer erro de tool; o `tool_trace` registra `is_error=True`.
    Tool async (e chamada MCP) é cancelada. Tool sync roda numa thread com prazo:
    a lib para de esperar, mas a thread não é morta e termina sozinha (efeitos
    colaterais podem acontecer depois). `None` (padrão) = sem prazo. Uma tool
    com prazo próprio (`to_tool(fn, timeout=...)`) usa o dela, que vence o
    `tool_timeout`; o prazo próprio não vale para tools MCP.

    `run_timeout` (segundos) é o prazo da execução inteira (`run`/`arun`/`astream`):
    chamadas ao modelo e tool calls. Estourou, o agente para e devolve o que já
    tem com `stopped_by_timeout=True`: a chamada ao modelo em andamento é
    descartada (no async é cancelada; no sync roda numa thread que não é morta, e
    o custo dela não entra na conta), a tool em andamento é interrompida como no
    `tool_timeout` e as tool calls que faltavam recebem um tool_result de erro, de
    modo que `result.messages` pode voltar como `history=` para retomar. O que
    venceu primeiro vale: o prazo da tool vira erro de tool e o loop segue; o da
    execução encerra o loop. `None` (padrão) = sem prazo.

    `skills` recebe Agent Skills (pastas com `SKILL.md`, ou objetos `Skill`): o
    nome e a descrição de cada uma entram no system prompt, e o agente ganha a
    tool `load_skill`, que carrega as instruções completas (e os arquivos da
    pasta) só quando o modelo decide usar a skill. Veja `jangada_ai.skills`.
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
        max_cost: float | None = None,
        parallel_tool_calls: bool | None = None,
        skills: list[Any] | str | PathLike[str] | None = None,
        tool_timeout: float | None = None,
        run_timeout: float | None = None,
    ) -> None:
        self.llm = llm
        self.tool_timeout = _check_tool_timeout(tool_timeout)
        self.run_timeout = _check_run_timeout(run_timeout)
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
        self.max_cost = _check_max_cost(max_cost)
        self.parallel_tool_calls = parallel_tool_calls
        # custo já gasto por outros agentes do mesmo Squad (modo hierárquico):
        # entra na conta do teto do gerente. None fora do Squad.
        self._spent_by_others: Callable[[], float] | None = None
        self.last_stream_result: AgentResult | None = None  # preenchido por astream
        # tools NATIVAS (web_search(), code_execution()...) o provider executa —
        # vão na chamada, mas nunca rodam localmente nem viram skill no card.
        from .native_tools import NativeTool

        self._native = [t for t in (tools or []) if isinstance(t, NativeTool)]
        funcs = [t for t in (tools or []) if not isinstance(t, NativeTool)]
        # Agent Skills: catálogo no system prompt + tool load_skill (sob demanda)
        self.skills: list[Any] = []
        if skills:
            from .skills import load_skills, skill_tool

            self.skills = load_skills(*([skills] if isinstance(skills, (str, PathLike)) else skills))
            funcs = [*funcs, skill_tool(self.skills)]
        # function tools: guarda o schema (Tool) e o callable por nome. Um `Tool`
        # pronto (to_tool(fn, strict=True), prebuilt) roda pela sua `func`; sem
        # `func`, o modelo a vê, mas a chamada volta como erro.
        self._tools = [to_tool(t) for t in funcs]
        self._fns: dict[str, Callable[..., Any]] = {}
        for t, fn in zip(self._tools, funcs):
            alvo = t.func if isinstance(fn, Tool) else fn
            if alvo is not None:
                self._fns[t.name] = alvo
        # prazo próprio por tool (to_tool(fn, timeout=...)): vence o tool_timeout
        self._timeouts: dict[str, float] = {
            t.name: t.timeout for t in self._tools if t.timeout is not None
        }

    def _prazo(self, nome: str) -> tuple[float | None, str]:
        """Prazo de uma function tool e de onde ele veio (para a mensagem de erro)."""
        if nome in self._timeouts:
            return self._timeouts[nome], "timeout da tool"
        return self.tool_timeout, "tool_timeout"

    def _sem_prazo(self, call: Any, interrompida: bool) -> Any:
        return call.result(
            _sem_prazo_msg(call.name, self.run_timeout, interrompida), is_error=True)  # type: ignore[arg-type]

    def _tools_sync(self, calls: list[Any], fim: float | None, trace: list[dict]) -> tuple[list[Any], bool]:
        """Executa as tool calls de um passo até o fim da execução. Devolve os
        resultados (um por call, sempre) e se o prazo da execução acabou."""
        results: list[Any] = []
        acabou = False
        for c in calls:
            acabou = acabou or _esgotou(fim)
            if acabou:
                r = self._sem_prazo(c, False)
            else:
                try:
                    r = _sync_until(lambda c=c: self._exec_sync(c), fim)
                except _RunTimeout:
                    acabou = True
                    r = self._sem_prazo(c, True)
            trace.append({"call": c, "result": r.content, "is_error": r.is_error})
            results.append(r)
        return results, acabou

    async def _tools_async(self, calls: list[Any], fim: float | None, trace: list[dict],
                           mcp_names: set[str] | None) -> tuple[list[Any], bool]:
        results: list[Any] = []
        acabou = False
        for c in calls:
            acabou = acabou or _esgotou(fim)
            if acabou:
                r = self._sem_prazo(c, False)
            else:
                try:
                    r = await _async_until(self._exec_async(c, mcp_names), fim)
                except _RunTimeout:
                    acabou = True
                    r = self._sem_prazo(c, True)
            trace.append({"call": c, "result": r.content, "is_error": r.is_error})
            results.append(r)
        return results, acabou

    def _sem_func(self, call: Any) -> Any:
        return call.result(
            f"tool {call.name} não tem função para executar (Tool sem func)", is_error=True)

    # --- prompts ---
    def _tool_opts(self) -> dict[str, Any]:
        """kwargs extras de tools para o `complete`/`acomplete` (só os definidos)."""
        if self.parallel_tool_calls is None:
            return {}
        return {"parallel_tool_calls": self.parallel_tool_calls}

    def system_prompt(self) -> str:
        linhas = [f"Você é {self.role}."]
        if self.goal:
            linhas.append(f"Seu objetivo: {self.goal}.")
        if self.backstory:
            linhas.append(self.backstory)
        texto = " ".join(linhas)
        if self.skills:
            from .skills import skills_prompt

            texto += "\n\n" + skills_prompt(self.skills)
        return texto

    def card(
        self, *, url: str | None = None, version: str = "1.0.0",
        protocol_version: str = "0.3.0",
        security_schemes: dict[str, Any] | None = None,
        security: list[dict[str, list[str]]] | None = None,
    ) -> dict[str, Any]:
        """Metadados descobríveis do agente, no vocabulário do **Agent Card** A2A.

        Útil para catálogos/descoberta (ex.: servir um `GET /.well-known/agent.json`
        ou um `GET /agents` num servidor A2A próprio). A lib **não** fala o protocolo
        A2A por HTTP (envelope JSON-RPC, SSE, autenticação) — isso fica a cargo da
        aplicação; aqui ela só entrega os metadados prontos para serem servidos.

        Segue os campos da especificação A2A (`name`, `description`, `version`,
        `url`, `capabilities`, `skills`); `url`/`version` vêm de fora porque a lib
        não conhece o endpoint do deploy. `capabilities.streaming=True` reflete que
        o agente suporta `astream`. `protocolVersion`/`preferredTransport`
        (JSON-RPC) são exigidos pela spec ≥0.3; `security_schemes`/`security`
        entram no card só quando informados (a lib não conhece a auth do deploy).
        O schema de parâmetros das tools NÃO vai no card (`parameters` não existe
        em `AgentSkill`) — os nomes dos parâmetros viram `tags` da skill.
        """
        descricao = " ".join(p for p in (self.goal, self.backstory) if p) or self.role
        card: dict[str, Any] = {
            "protocolVersion": protocol_version,
            "name": self.role,
            "description": descricao,
            "version": version,
            "url": url,
            "preferredTransport": "JSONRPC",
            "capabilities": {"streaming": True, "pushNotifications": False},
            "defaultInputModes": ["text/plain"],
            "defaultOutputModes": ["text/plain"],
            "skills": [
                {
                    "id": t.name,
                    "name": t.name,
                    "description": t.description or t.name,
                    "tags": sorted((t.parameters or {}).get("properties", {})),
                }
                for t in self._tools
            ],
        }
        if security_schemes:
            card["securitySchemes"] = security_schemes
        if security:
            card["security"] = security
        return card

    def _budget_hit(self, cost: float) -> bool:
        if self.max_cost is None:
            return False
        extra = self._spent_by_others() if self._spent_by_others is not None else 0.0
        return cost + extra >= self.max_cost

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

    def _remember(self, task: str, resposta: str, *, final: bool = True) -> None:
        # `final=False` (parou em max_iterations): o texto não é a resposta final
        # do modelo — gravar isso poluiria a memória de longo prazo.
        if self.memory is not None and resposta and final:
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
        por_orcamento = False
        por_prazo = False
        fim = _fim(self.run_timeout)
        i = 0
        for i in range(1, self.max_iterations + 1):
            try:
                comp = _sync_until(lambda: self.llm.complete(
                    None, history=history, system=self.system_prompt(),
                    tools=(self._tools + self._native) or None, **self._tool_opts()), fim)
            except _RunTimeout:
                por_prazo = True
                break
            if comp.cost is None:
                cost_known = False
            cost += comp.cost or 0.0
            _merge_usage(usage, comp.usage)
            _trace_server(trace, comp)
            if not comp.tool_calls:
                break
            if self._budget_hit(cost):
                por_orcamento = True
                _warn_budget(comp, cost, self.max_cost)  # type: ignore[arg-type]
                break
            history.append(comp.assistant_message())
            results, por_prazo = self._tools_sync(comp.tool_calls, fim, trace)
            history.append(Message.tool_results(*results))
            if por_prazo:
                break
        else:
            comp = _warn_limit(comp, self.max_iterations)
        if por_prazo:
            _warn_run_timeout(self.run_timeout)  # type: ignore[arg-type]
        texto = comp.text if comp else ""
        self._remember(task, texto, final=not (por_prazo or (comp and comp.tool_calls)))
        return AgentResult(text=texto, messages=history, usage=usage, cost=cost,
                           cost_complete=cost_known, iterations=i,
                           stopped_by_limit=(bool(comp and comp.tool_calls)
                                             and not por_orcamento and not por_prazo),
                           stopped_by_budget=por_orcamento, stopped_by_timeout=por_prazo,
                           tool_trace=trace)

    def _exec_sync(self, call: Any) -> Any:
        if self.on_tool_call is not None:
            veto = self.on_tool_call(call)
            if inspect.isawaitable(veto):  # callback async não roda no loop sync
                if inspect.iscoroutine(veto):
                    veto.close()
                return call.result("on_tool_call é assíncrono: use Agent.arun (não run)", is_error=True)
            call, negada = apply_approval(call, veto)
            if negada is not None:
                if self.on_tool_result is not None:
                    self.on_tool_result(call, negada)
                return negada
        fn = self._fns.get(call.name)
        prazo, origem = self._prazo(call.name)
        if fn is None:
            result = (self._sem_func(call) if any(t.name == call.name for t in self._tools)
                      else call.result(f"tool desconhecida: {call.name}", is_error=True))
        else:
            try:
                args = coerce_args(fn, call.args)
                saida = _call_with_deadline(lambda: fn(**args), prazo)
                if inspect.isawaitable(saida):  # tool async não roda no loop sync
                    if inspect.iscoroutine(saida):
                        saida.close()
                    result = call.result(
                        f"tool {call.name} é assíncrona: use Agent.arun (não run)",
                        is_error=True,
                    )
                else:
                    # dict/list viram JSON em call.result (não o repr do Python)
                    result = call.result(
                        saida if isinstance(saida, (dict, list, tuple)) else str(saida)
                    )
            except _ToolTimeout:
                result = call.result(_timeout_msg(call.name, prazo, origem), is_error=True)  # type: ignore[arg-type]
            except Exception as e:  # erro vira tool_result p/ o modelo reagir
                result = call.result(f"erro ao executar {call.name}: {e}", is_error=True)
        if self.on_tool_result is not None:
            self.on_tool_result(call, result)
        return result

    def _mcp_permitida(self, nome: str, mcp_names: set[str] | None) -> bool:
        if mcp_names is not None:
            return nome in mcp_names
        if self.mcp_allowed_tools is not None:
            return nome in set(self.mcp_allowed_tools)
        return True

    @staticmethod
    def _nomes_mcp(mcp: list[Any]) -> set[str]:
        return {getattr(t, "name", None) for t in mcp} - {None}

    # --- execução async (function tools + MCP) ---
    async def arun(
        self, task: str, *, context: str | None = None,
        history: list[Message] | None = None,
    ) -> AgentResult:
        fim = _fim(self.run_timeout)
        mcp = await self._mcp_agent_tools()
        mcp_names = self._nomes_mcp(mcp)
        tools = list(self._tools) + list(self._native) + mcp
        history = self._initial_history(task, context, history)
        usage: dict[str, int] = {}
        cost = 0.0
        cost_known = True
        trace: list[dict] = []
        comp = None
        por_orcamento = False
        por_prazo = False
        i = 0
        for i in range(1, self.max_iterations + 1):
            try:
                comp = await _async_until(self.llm.acomplete(
                    None, history=history, system=self.system_prompt(),
                    tools=tools or None, **self._tool_opts()), fim)
            except _RunTimeout:
                por_prazo = True
                break
            if comp.cost is None:
                cost_known = False
            cost += comp.cost or 0.0
            _merge_usage(usage, comp.usage)
            _trace_server(trace, comp)
            if not comp.tool_calls:
                break
            if self._budget_hit(cost):
                por_orcamento = True
                _warn_budget(comp, cost, self.max_cost)  # type: ignore[arg-type]
                break
            history.append(comp.assistant_message())
            results, por_prazo = await self._tools_async(comp.tool_calls, fim, trace, mcp_names)
            history.append(Message.tool_results(*results))
            if por_prazo:
                break
        else:
            comp = _warn_limit(comp, self.max_iterations)
        if por_prazo:
            _warn_run_timeout(self.run_timeout)  # type: ignore[arg-type]
        texto = comp.text if comp else ""
        self._remember(task, texto, final=not (por_prazo or (comp and comp.tool_calls)))
        return AgentResult(text=texto, messages=history, usage=usage, cost=cost,
                           cost_complete=cost_known, iterations=i,
                           stopped_by_limit=(bool(comp and comp.tool_calls)
                                             and not por_orcamento and not por_prazo),
                           stopped_by_budget=por_orcamento, stopped_by_timeout=por_prazo,
                           tool_trace=trace)

    async def _exec_async(self, call: Any, mcp_names: set[str] | None = None) -> Any:
        """Executa uma tool call (function local ou MCP). `mcp_names` = nomes das
        tools MCP de fato OFERECIDAS ao modelo nesta rodada (após
        `mcp_allowed_tools`): um nome fora dela vira tool_result de erro e NÃO é
        executado — `mcp_allowed_tools` não pode filtrar só o que o modelo vê
        (prompt injection pediria uma tool proibida pelo nome). `None` = calcula
        pelo `mcp_allowed_tools` (compat com chamadores antigos)."""
        if self.on_tool_call is not None:
            from .mcp import _maybe_await
            veto = await _maybe_await(self.on_tool_call, call)
            call, negada = apply_approval(call, veto)
            if negada is not None:
                if self.on_tool_result is not None:
                    await _maybe_await(self.on_tool_result, call, negada)
                return negada
        if call.name in self._fns:
            prazo, origem = self._prazo(call.name)
            try:
                fn = self._fns[call.name]
                args = coerce_args(fn, call.args)
                if prazo is not None and not (
                    inspect.iscoroutinefunction(fn)
                    or inspect.iscoroutinefunction(getattr(fn, "__call__", None))
                ):
                    # tool sync com prazo: roda numa thread para não travar o loop
                    import asyncio

                    saida = await _await_with_deadline(
                        asyncio.to_thread(fn, **args), prazo)
                else:
                    saida = fn(**args)
                if inspect.isawaitable(saida):  # tool async: aguarda a corrotina
                    saida = await _await_with_deadline(saida, prazo)
                # dict/list viram JSON em call.result (não o repr do Python)
                result = call.result(
                    saida if isinstance(saida, (dict, list, tuple)) else str(saida)
                )
            except _ToolTimeout:
                result = call.result(_timeout_msg(call.name, prazo, origem), is_error=True)  # type: ignore[arg-type]
            except Exception as e:
                result = call.result(f"erro ao executar {call.name}: {e}", is_error=True)
        elif any(t.name == call.name for t in self._tools):
            result = self._sem_func(call)
        elif self.mcp_client is not None and not self._mcp_permitida(call.name, mcp_names):
            result = call.result(
                f"tool MCP não permitida: {call.name} (fora das tools oferecidas)", is_error=True)
        elif self.mcp_client is not None:
            from .mcp import _attr, tool_result_text
            try:
                res = await _await_with_deadline(
                    self.mcp_client.call_tool(call.name, call.args), self.tool_timeout)
                # isError=True é uma chamada MCP bem-sucedida que a tool
                # reportou como falha — sem isso o modelo não sabe que deu erro.
                # mcp 1.x usa `isError`; o 2.x, `is_error`.
                result = call.result(tool_result_text(res),
                                     is_error=bool(_attr(res, "isError", "is_error", default=False)))
            except _ToolTimeout:
                result = call.result(_timeout_msg(call.name, self.tool_timeout), is_error=True)  # type: ignore[arg-type]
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
        history: list[Message] | None = None, chunk_size: int = 24,
    ):
        """Streama a **resposta final** do agente.

        - **Sem tools** (e sem tool calls no histórico): streaming real,
          token-a-token, via `llm.astream` — uma única chamada.
        - **Com tools**: as tool-calls são resolvidas via `acomplete` (o protocolo
          de stream não expõe `tool_calls`) e a resposta final **já obtida** é
          emitida em pedaços de `chunk_size` caracteres. Não há uma segunda
          geração (antes a resposta final era gerada 2×, dobrando o custo) nem
          `astream` sem `tools` sobre um histórico com tool calls (400 na
          Anthropic/Bedrock).

        Ao terminar, `agent.last_stream_result` traz o `AgentResult` do turno
        (`usage`/`cost`/`iterations`/`stopped_by_limit`/`tool_trace`). No caminho
        de streaming real `usage`/`cost` ficam vazios (`cost_complete=False`): o
        stream não expõe usage.
        """
        self.last_stream_result: AgentResult | None = None
        fim = _fim(self.run_timeout)
        mcp = await self._mcp_agent_tools()
        mcp_names = self._nomes_mcp(mcp)
        tools = list(self._tools) + list(self._native) + mcp
        hist = self._initial_history(task, context, history)
        tem_tool_no_hist = any(getattr(m, "role", None) == "tool" for m in hist)
        if not tools and not tem_tool_no_hist:
            partes: list[str] = []
            por_prazo = False
            fluxo = self.llm.astream(None, history=hist, system=self.system_prompt()).__aiter__()
            try:
                while True:
                    try:
                        token = await _async_until(fluxo.__anext__(), fim)
                    except StopAsyncIteration:
                        break
                    except _RunTimeout:
                        por_prazo = True
                        break
                    partes.append(token)
                    yield token
            finally:
                if por_prazo and hasattr(fluxo, "aclose"):
                    try:
                        await fluxo.aclose()
                    except Exception:  # noqa: BLE001 - só liberando o stream
                        pass
            if por_prazo:
                _warn_run_timeout(self.run_timeout)  # type: ignore[arg-type]
            texto = "".join(partes)
            self._remember(task, texto, final=not por_prazo)
            self.last_stream_result = AgentResult(text=texto, messages=hist,
                                                  cost_complete=False, iterations=1,
                                                  stopped_by_timeout=por_prazo)
            return
        usage: dict[str, int] = {}
        cost = 0.0
        cost_known = True
        trace: list[dict] = []
        comp = None
        por_orcamento = False
        por_prazo = False
        i = 0
        for i in range(1, self.max_iterations + 1):
            try:
                comp = await _async_until(self.llm.acomplete(
                    None, history=hist, system=self.system_prompt(),
                    tools=tools or None, **self._tool_opts()), fim)
            except _RunTimeout:
                por_prazo = True
                break
            if comp.cost is None:
                cost_known = False
            cost += comp.cost or 0.0
            _merge_usage(usage, comp.usage)
            _trace_server(trace, comp)
            if not comp.tool_calls:
                break
            if self._budget_hit(cost):
                por_orcamento = True
                _warn_budget(comp, cost, self.max_cost)  # type: ignore[arg-type]
                break
            hist.append(comp.assistant_message())
            results, por_prazo = await self._tools_async(comp.tool_calls, fim, trace, mcp_names)
            hist.append(Message.tool_results(*results))
            if por_prazo:
                break
        else:
            comp = _warn_limit(comp, self.max_iterations)
        if por_prazo:
            _warn_run_timeout(self.run_timeout)  # type: ignore[arg-type]
        texto = (comp.text if comp else "") or ""
        parou = por_prazo or bool(comp and comp.tool_calls)
        passo = max(1, int(chunk_size))
        for k in range(0, len(texto), passo):
            yield texto[k:k + passo]
        self._remember(task, texto, final=not parou)
        self.last_stream_result = AgentResult(
            text=texto, messages=hist, usage=usage, cost=cost, cost_complete=cost_known,
            iterations=i, stopped_by_limit=parou and not por_orcamento and not por_prazo,
            stopped_by_budget=por_orcamento, stopped_by_timeout=por_prazo, tool_trace=trace)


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

    `max_cost` (US$) é um teto de custo para o time inteiro, por execução. No modo
    sequencial, cada agente roda com o que sobrou do teto e os seguintes não rodam
    se ele acabar. No hierárquico, o gerente conta o próprio gasto mais o das
    delegações, e uma delegação pedida com o teto esgotado é recusada. Em ambos,
    `SquadResult.stopped_by_budget=True` indica a parada.

    `run_timeout` (segundos) é o prazo do time inteiro, por execução. Cada agente
    roda com o `run_timeout` que sobrou do time (ou com o próprio, se for menor) e
    para como descrito em `Agent`: devolve o que já tem. No modo sequencial, os
    agentes seguintes não rodam se o prazo acabar. No hierárquico, o gerente roda
    com o prazo do time, cada delegação com o que sobrou, e uma delegação pedida
    com o prazo esgotado é recusada. Em ambos, `SquadResult.stopped_by_timeout=True`
    indica a parada. `None` (padrão) = sem prazo.
    """

    def __init__(self, agents: list[Agent], *, manager: Agent | None = None,
                 context: str = "last", max_cost: float | None = None,
                 run_timeout: float | None = None) -> None:
        if not agents:
            raise ValueError("Squad precisa de pelo menos um agente.")
        if context not in ("last", "full"):
            raise ValueError(f"context deve ser 'last' ou 'full' (recebido: {context!r}).")
        self.agents = agents
        self.manager = manager
        # handoff sequencial: "last" (padrão) passa só a saída do agente anterior;
        # "full" passa o transcript acumulado (todas as saídas rotuladas por papel).
        self.context = context
        self.max_cost = _check_max_cost(max_cost)
        self.run_timeout = _check_run_timeout(run_timeout)

    def _with_budget(self, agent: Agent, gasto: float) -> Agent:
        """O agente com o teto que sobrou do time (cópia rasa só se precisar)."""
        if self.max_cost is None:
            return agent
        restante = max(0.0, self.max_cost - gasto)
        if agent.max_cost is not None and agent.max_cost <= restante:
            return agent
        a = copy.copy(agent)
        a.max_cost = restante
        return a

    @staticmethod
    def _with_deadline(agent: Agent, fim: float | None) -> Agent:
        """O agente com o prazo que sobrou do time (cópia rasa só se precisar).
        Quem chama já conferiu que o prazo não acabou."""
        resta = _restante(fim)
        if resta is None:
            return agent
        resta = max(resta, 1e-3)
        if agent.run_timeout is not None and agent.run_timeout <= resta:
            return agent
        a = copy.copy(agent)
        a.run_timeout = resta
        return a

    def _limits(self, agent: Agent, gasto: float, fim: float | None) -> Agent:
        """O agente com o teto de custo e o prazo que sobraram do time."""
        return self._with_deadline(self._with_budget(agent, gasto), fim)

    def _esgotado(self, gasto: float) -> bool:
        return self.max_cost is not None and gasto >= self.max_cost

    def _handoff_context(self, contexto: str | None, transcript: list[str]) -> str | None:
        return ("\n\n".join(transcript) or None) if self.context == "full" else contexto

    def _output_keys(self) -> list[str]:
        """Chave de `outputs` por agente: o papel, com `#2`, `#3`... quando dois
        agentes têm o mesmo papel (antes um sobrescrevia o outro)."""
        usados: set[str] = {self.manager.role} if self.manager is not None else set()
        return [_unique(a.role, usados, sep="#") for a in self.agents]

    # --- sequencial ---
    def _run_sequential(self, task: str) -> SquadResult:
        acc = _SeqAcc(self)
        fim = _fim(self.run_timeout)
        for agent, key in zip(self.agents, self._output_keys()):
            if acc.parar(fim):
                break
            t0 = time.perf_counter()
            res = self._limits(agent, acc.cost, fim).run(task, context=acc.handoff())
            acc.add(agent, key, res, time.perf_counter() - t0)
        return acc.result()

    # --- hierárquico (delegação) ---
    def _delegation_tools(
        self, *, is_async: bool = False,
        sink: list[tuple[Agent, str, AgentResult, float]] | None = None,
        recusas: list[str] | None = None,
        fim: float | None = None, sem_prazo: list[str] | None = None,
    ) -> list[Callable[..., Any]]:
        """Tools `delegar_para_<papel>` (uma por membro). `is_async=True` gera
        corrotinas que usam `m.arun` — não bloqueia o event loop e preserva
        `mcp_client`/tools async dos membros. `sink` recebe o `AgentResult` de cada
        delegação, para o Squad somar usage/cost dos membros."""
        ferramentas: list[Callable[..., Any]] = []
        usados: set[str] = set(self.manager._fns) if self.manager is not None else set()
        limite = _MAX_TOOL_NAME
        for membro, key in zip(self.agents, self._output_keys()):
            base = _PREFIXO_DELEGAR + _slug(membro.role, max_len=limite - len(_PREFIXO_DELEGAR))
            nome = _unique(base, usados, max_len=limite)

            def faz(m: Agent, k: str) -> Callable[..., Any]:
                def registra(res: AgentResult, dt: float) -> str:
                    if sink is not None:
                        sink.append((m, k, res, dt))
                    return res.text

                def gasto() -> float:
                    return sum(r.cost for _, _, r, _ in sink) if sink is not None else 0.0

                def recusa() -> str | None:
                    if _esgotou(fim):
                        if sem_prazo is not None:
                            sem_prazo.append(m.role)
                        return (f"delegação a '{m.role}' recusada: o prazo do time "
                                f"(run_timeout={self.run_timeout:g}s) acabou. "
                                "Responda com o que já tem.")
                    if not self._esgotado(gasto()):
                        return None
                    if recusas is not None:
                        recusas.append(m.role)
                    return (f"delegação a '{m.role}' recusada: o teto de custo do time "
                            f"(max_cost={self.max_cost}) acabou. Responda com o que já tem.")

                if is_async:
                    async def delegar(tarefa: str) -> str:
                        msg = recusa()
                        if msg is not None:
                            return msg
                        t0 = time.perf_counter()
                        res = await self._limits(m, gasto(), fim).arun(tarefa)
                        return registra(res, time.perf_counter() - t0)
                else:
                    def delegar(tarefa: str) -> str:  # type: ignore[misc]
                        msg = recusa()
                        if msg is not None:
                            return msg
                        t0 = time.perf_counter()
                        res = self._limits(m, gasto(), fim).run(tarefa)
                        return registra(res, time.perf_counter() - t0)
                return delegar

            fn = faz(membro, key)
            fn.__name__ = nome
            fn.__doc__ = (f"Delega uma subtarefa ao agente '{membro.role}'"
                          + (f" ({membro.goal})" if membro.goal else "")
                          + " e retorna a resposta dele.")
            ferramentas.append(fn)
        return ferramentas

    def _manager_agent(
        self, *, is_async: bool = False,
        sink: list[tuple[Agent, str, AgentResult, float]] | None = None,
        recusas: list[str] | None = None,
        fim: float | None = None, sem_prazo: list[str] | None = None,
    ) -> Agent:
        """Cópia do gerente + tools de delegação. É uma **cópia rasa** (não uma
        reconstrução campo a campo): `on_tool_call`/`on_tool_result` (veto de
        tool), `mcp_client`/`mcp_allowed_tools`/`mcp_tools_cache`, memória e
        qualquer campo futuro seguem valendo no modo hierárquico."""
        g = copy.copy(self.manager)
        extras = self._delegation_tools(is_async=is_async, sink=sink, recusas=recusas,
                                        fim=fim, sem_prazo=sem_prazo)
        novas = [to_tool(f) for f in extras]
        g._tools = [*self.manager._tools, *novas]
        g._fns = {**self.manager._fns, **{t.name: f for t, f in zip(novas, extras)}}
        if self.max_cost is not None:
            # o gerente conta o próprio gasto + o das delegações contra o teto do time
            if g.max_cost is None or g.max_cost > self.max_cost:
                g.max_cost = self.max_cost
            itens = sink if sink is not None else []
            g._spent_by_others = lambda: sum(r.cost for _, _, r, _ in itens)
        # o gerente roda com o prazo do time (ou com o próprio, se for menor)
        return self._with_deadline(g, fim)

    @staticmethod
    def _fns_of(agent: Agent) -> list[Callable[..., Any]]:
        return list(agent._fns.values())

    def _hier_result(self, res: AgentResult,
                     sink: list[tuple[Agent, str, AgentResult, float]],
                     recusas: list[str] | None = None,
                     sem_prazo: list[str] | None = None) -> SquadResult:
        usage = dict(res.usage)
        cost = res.cost
        cost_known = res.cost_complete
        outputs: dict[str, str] = {}
        steps: list[SquadStep] = []
        for m, key, r, dt in sink:
            _merge_usage(usage, r.usage)
            cost += r.cost
            cost_known = cost_known and r.cost_complete
            # várias delegações ao mesmo membro: `outputs` guarda a última;
            # `steps` tem uma entrada por delegação.
            outputs[key] = r.text
            steps.append(SquadStep(m.role, dict(r.usage), r.cost, r.cost_complete, dt))
        outputs[self.manager.role] = res.text
        parou = (res.stopped_by_budget or bool(recusas)
                 or any(r.stopped_by_budget for _, _, r, _ in sink))
        sem_tempo = (res.stopped_by_timeout or bool(sem_prazo)
                     or any(r.stopped_by_timeout for _, _, r, _ in sink))
        return SquadResult(text=res.text, outputs=outputs, usage=usage, cost=cost,
                           cost_complete=cost_known, steps=steps, stopped_by_budget=parou,
                           stopped_by_timeout=sem_tempo)

    def run(self, task: str) -> SquadResult:
        if self.manager is None:
            return self._run_sequential(task)
        sink: list[tuple[Agent, str, AgentResult, float]] = []
        recusas: list[str] = []
        sem_prazo: list[str] = []
        fim = _fim(self.run_timeout)
        res = self._manager_agent(sink=sink, recusas=recusas, fim=fim,
                                  sem_prazo=sem_prazo).run(task)
        return self._hier_result(res, sink, recusas, sem_prazo)

    async def arun(self, task: str) -> SquadResult:
        if self.manager is not None:
            sink: list[tuple[Agent, str, AgentResult, float]] = []
            recusas: list[str] = []
            sem_prazo: list[str] = []
            fim = _fim(self.run_timeout)
            res = await self._manager_agent(is_async=True, sink=sink, recusas=recusas,
                                            fim=fim, sem_prazo=sem_prazo).arun(task)
            return self._hier_result(res, sink, recusas, sem_prazo)
        acc = _SeqAcc(self)
        fim = _fim(self.run_timeout)
        for agent, key in zip(self.agents, self._output_keys()):
            if acc.parar(fim):
                break
            t0 = time.perf_counter()
            res = await self._limits(agent, acc.cost, fim).arun(task, context=acc.handoff())
            acc.add(agent, key, res, time.perf_counter() - t0)
        return acc.result()


class _SeqAcc:
    """Acumulador do modo sequencial (compartilhado por `run`/`arun`)."""

    def __init__(self, squad: Squad) -> None:
        self.squad = squad
        self.contexto: str | None = None
        self.transcript: list[str] = []
        self.outputs: dict[str, str] = {}
        self.usage: dict[str, int] = {}
        self.cost = 0.0
        self.cost_known = True
        self.texto = ""
        self.steps: list[SquadStep] = []
        self.stopped_by_budget = False
        self.stopped_by_timeout = False

    def parar(self, fim: float | None) -> bool:
        """True se o próximo agente não deve rodar (teto ou prazo do time acabou)."""
        if self.squad._esgotado(self.cost):
            self.stopped_by_budget = True
        elif _esgotou(fim):
            self.stopped_by_timeout = True
        return self.stopped_by_budget or self.stopped_by_timeout

    def handoff(self) -> str | None:
        return self.squad._handoff_context(self.contexto, self.transcript)

    def add(self, agent: Agent, key: str, res: AgentResult, dt: float) -> None:
        self.outputs[key] = res.text
        self.contexto = res.text          # handoff
        self.transcript.append(f"[{agent.role}]\n{res.text}")
        self.texto = res.text
        _merge_usage(self.usage, res.usage)
        self.cost += res.cost
        self.cost_known = self.cost_known and res.cost_complete
        self.steps.append(SquadStep(agent.role, dict(res.usage), res.cost, res.cost_complete, dt))
        self.stopped_by_budget = self.stopped_by_budget or res.stopped_by_budget
        self.stopped_by_timeout = self.stopped_by_timeout or res.stopped_by_timeout

    def result(self) -> SquadResult:
        return SquadResult(text=self.texto, outputs=self.outputs, usage=self.usage,
                           cost=self.cost, cost_complete=self.cost_known, steps=self.steps,
                           stopped_by_budget=self.stopped_by_budget,
                           stopped_by_timeout=self.stopped_by_timeout)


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
    if comp.parsed is None:  # recusa de guardrail, resposta vazia ou parse falho
        raise ValueError(
            "plan(): o modelo não devolveu um plano estruturado "
            f"(parsed=None; texto: {(comp.text or '')[:200]!r})."
        )
    return list(comp.parsed.tarefas)[:max_tasks]
