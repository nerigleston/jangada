"""MCP (Model Context Protocol): tipo normalizado de servidor + helper.

Dois modelos, conforme o SDK de cada provider:

- **Remoto (URL)** — `MCPServer(url=...)`: o PROVIDER conecta no servidor MCP e
  executa as tools (server-side). Suportado por **Anthropic, OpenAI e Groq**.
- **Client-side (sessão)** — você passa uma `ClientSession` do pacote `mcp`: o
  SDK chama as tools localmente. Suportado por **Gemini**.

Passe os dois jeitos em `mcp_servers=[...]`; cada adapter usa o que sabe e
levanta `UnsupportedError` para o modelo que não suporta.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class MCPServer:
    """Servidor MCP REMOTO (executado pelo provider)."""
    url: str
    name: str
    authorization_token: str | None = None
    allowed_tools: list[str] | None = None
    require_approval: str = "never"  # OpenAI/Groq: "never" | "always" | {...}


def split_mcp(mcp_servers: Any) -> tuple[list[MCPServer], list[Any]]:
    """Separa em (remotos por URL, sessões client-side)."""
    if not mcp_servers:
        return [], []
    remote = [s for s in mcp_servers if isinstance(s, MCPServer)]
    sessions = [s for s in mcp_servers if not isinstance(s, MCPServer)]
    return remote, sessions


# ---------------- cliente MCP + agente client-side (provider-agnóstico) ----------------
# Conecta a um servidor MCP (URL streamable-http ou stdio), lista as tools e roda
# o loop de tool calling da jangada — o modelo pede a tool, o client executa,
# reenvia, até a resposta final. Funciona em QUALQUER provider (usa `tools=`,
# suportado nos 4), diferente do MCP nativo (server-side / sessão).


def _connection_error(exc: BaseException) -> "APIConnectionError":  # noqa: F821
    """Descasca ExceptionGroup (anyio agrupa a falha real com o CancelledError
    das tasks irmãs) até achar a causa de verdade — geralmente o que carrega o
    status HTTP real (ex.: 403 de um token inválido) — e devolve um erro claro
    da própria lib em vez do erro cru do transporte."""
    from .errors import APIConnectionError

    vistos: set[int] = set()
    fila: list[BaseException] = [exc]
    causa: BaseException = exc
    status: int | None = None
    while fila:
        atual = fila.pop()
        if id(atual) in vistos:
            continue
        vistos.add(id(atual))
        sub = getattr(atual, "exceptions", None)  # ExceptionGroup (3.11+ ou backport)
        if sub:
            fila.extend(sub)
            continue
        causa = atual
        resp = getattr(atual, "response", None)
        status = getattr(resp, "status_code", None) or getattr(atual, "status_code", None)
        if status is not None:
            break
    detalhe = f"HTTP {status}" if status is not None else (str(causa) or type(causa).__name__)
    return APIConnectionError(
        f"falha ao conectar no servidor MCP: {detalhe}",
        provider="mcp", status_code=status, original=exc,
    )


class MCPClient:
    """Cliente MCP da jangada (async). Conecta por URL (streamable-http) ou
    stdio (subprocesso). Em cima do pacote oficial `mcp` — `pip install "jangada-ai[mcp]"`.

    Cobre os primitivos do MCP:
    - **Tools** (`list_tools`/`call_tool`) — funções executáveis.
    - **Resources** (`list_resources`/`read_resource`/`resource_text`) — dados/contexto.
    - **Prompts** (`list_prompts`/`get_prompt`/`prompt_messages`) — templates.
    - recursos de **cliente** (o server chama de volta): **roots** (escopo de
      filesystem), **sampling** (o server pede uma geração ao SEU `LLM`),
      **elicitation** (pede input ao usuário) e **logging**.

        from jangada_ai.mcp import MCPClient
        async with MCPClient("https://meu-mcp/mcp/") as mcp:
            tools = await mcp.list_tools()
            res = await mcp.call_tool("roll_dice", {"n_dice": 3})
            doc = await mcp.resource_text("file:///guia.md")
            msgs = await mcp.prompt_messages("revisar", {"texto": "..."})

        # stdio + recursos de cliente (o server pode usar SEU LLM via sampling):
        from jangada_ai import LLM
        async with MCPClient(command="python", args=["server.py"],
                             roots=["./workspace"],
                             sampling_llm=LLM("openai", "gpt-4o-mini")) as mcp:
            ...
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        roots: list[Any] | None = None,
        sampling_llm: Any = None,
        elicitation_callback: Any = None,
        logging_callback: Any = None,
    ) -> None:
        if not url and not command:
            raise ValueError("Informe uma url (http) ou um command (stdio).")
        self.url = url
        self.command = command
        self.args = args or []
        self.env = env
        self.headers = headers
        # recursos de CLIENTE (o server pode chamá-los de volta)
        self.roots = roots
        self.sampling_llm = sampling_llm
        self.elicitation_callback = elicitation_callback
        self.logging_callback = logging_callback
        self._session: Any = None
        self._stack: Any = None

    def _session_callbacks(self) -> dict[str, Any]:
        """Monta os callbacks de cliente (sampling/roots/elicitation/logging)
        que serão passados ao ClientSession — só os que foram configurados."""
        cb: dict[str, Any] = {}
        if self.sampling_llm is not None:
            cb["sampling_callback"] = make_sampling_callback(self.sampling_llm)
        if self.roots is not None:
            cb["list_roots_callback"] = make_roots_callback(self.roots)
        if self.elicitation_callback is not None:
            cb["elicitation_callback"] = self.elicitation_callback
        if self.logging_callback is not None:
            cb["logging_callback"] = self.logging_callback
        return cb

    async def __aenter__(self) -> "MCPClient":
        from contextlib import AsyncExitStack

        try:
            from mcp import ClientSession
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[mcp]"') from exc

        self._stack = AsyncExitStack()
        try:
            if self.url:
                from mcp.client.streamable_http import streamablehttp_client
                read, write, *_ = await self._stack.enter_async_context(
                    streamablehttp_client(self.url, headers=self.headers))
            else:
                from mcp.client.stdio import StdioServerParameters, stdio_client
                params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
                read, write = await self._stack.enter_async_context(stdio_client(params))
            self._session = await self._stack.enter_async_context(
                ClientSession(read, write, **self._session_callbacks()))
            await self._session.initialize()
        except BaseException as exc:
            # O transporte (streamable-http/stdio) roda em task groups do anyio:
            # uma falha real (ex.: 403 de token inválido) chega envelopada num
            # ExceptionGroup, às vezes ao lado de um CancelledError da própria
            # anyio cancelando as tasks irmãs — um `except Exception` comum não
            # pega isso (CancelledError é BaseException) e o erro cru escapava
            # (já visto derrubando o startup de um FastAPI). Convertemos pra um
            # erro claro da lib; um CancelledError "puro" (cancelamento vindo de
            # fora, sem causa real agrupada) é sempre repropagado, intacto.
            await self._stack.aclose()
            if isinstance(exc, Exception) or getattr(exc, "exceptions", None):
                raise _connection_error(exc) from exc
            raise
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._session = None

    async def _paginated(self, list_fn: Any, attr: str) -> list[Any]:
        """Segue `nextCursor` até esgotar as páginas — sem isso, servidores com
        muitas tools/resources/prompts devolvem só a 1ª página em silêncio."""
        itens: list[Any] = []
        cursor: str | None = None
        while True:
            res = await list_fn(cursor)
            itens.extend(getattr(res, attr))
            cursor = getattr(res, "nextCursor", None)
            if not cursor:
                return itens

    # ---- Tools ----
    async def list_tools(self) -> Any:
        return await self._paginated(self._session.list_tools, "tools")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        return await self._session.call_tool(name, arguments)

    # ---- Resources (dados/contexto que o server expõe) ----
    async def list_resources(self) -> Any:
        return await self._paginated(self._session.list_resources, "resources")

    async def read_resource(self, uri: Any) -> Any:
        return await self._session.read_resource(uri)

    async def resource_text(self, uri: Any) -> str:
        """Lê um resource e devolve só o texto concatenado (ignora binários)."""
        res = await self._session.read_resource(uri)
        partes = [getattr(c, "text", None) for c in getattr(res, "contents", [])]
        return "\n".join(t for t in partes if t)

    # ---- Prompts (templates reutilizáveis que o server expõe) ----
    async def list_prompts(self) -> Any:
        return await self._paginated(self._session.list_prompts, "prompts")

    async def get_prompt(self, name: str, arguments: dict[str, str] | None = None) -> Any:
        return await self._session.get_prompt(name, arguments)

    async def prompt_messages(self, name: str, arguments: dict[str, str] | None = None) -> list[Any]:
        """Pega um prompt do server e converte em `list[Message]` da jangada
        (pronto para `history=`/`complete`)."""
        from .message import Message

        res = await self._session.get_prompt(name, arguments)
        return [Message(m.role, getattr(m.content, "text", None) or "") for m in res.messages]

    # ---- Logging (nível de log que o server deve mandar) ----
    async def set_logging_level(self, level: str) -> Any:
        return await self._session.set_logging_level(level)


# ---------------- recursos de cliente: callbacks p/ o ClientSession ----------------


def _to_root(r: Any) -> Any:
    """Normaliza um root em `mcp.types.Root` (uri file:// + name). Aceita `Root`,
    str (caminho), (caminho, nome) ou dict."""
    import os

    from mcp import types as t

    if isinstance(r, t.Root):
        return r
    if isinstance(r, dict):
        return t.Root(**r)
    if isinstance(r, (tuple, list)):
        uri, name = str(r[0]), (r[1] if len(r) > 1 else None)
    else:
        uri, name = str(r), None
    if not uri.startswith("file://"):
        uri = "file://" + os.path.abspath(uri)
    return t.Root(uri=uri, name=name)


def make_roots_callback(roots: list[Any]) -> Any:
    """Cria um `list_roots_callback`: o server pergunta quais diretórios pode usar
    e o client responde com a lista (escopo de filesystem)."""
    from mcp import types as t

    normalizados = [_to_root(r) for r in roots]

    async def callback(context: Any) -> Any:
        return t.ListRootsResult(roots=normalizados)

    return callback


def make_sampling_callback(llm: Any) -> Any:
    """Cria um `sampling_callback`: o SERVER pede uma geração de LLM e o client a
    executa com o `LLM` da jangada — o server fica model-independent e quem paga/
    controla é o cliente (você). Espelha `sampling/createMessage`."""
    from mcp import types as t

    from .message import Message

    async def callback(context: Any, params: Any) -> Any:
        history = [
            Message(m.role, getattr(m.content, "text", None) or "")
            for m in params.messages
        ]
        comp = await llm.acomplete(
            None,
            history=history,
            system=getattr(params, "systemPrompt", None),
            max_tokens=getattr(params, "maxTokens", None),
        )
        return t.CreateMessageResult(
            role="assistant",
            content=t.TextContent(type="text", text=comp.text),
            model=getattr(comp, "model", None) or "jangada",
            stopReason="endTurn",
        )

    return callback


async def mcp_tools(client: Any) -> list["Tool"]:  # noqa: F821
    """Lista as tools do servidor MCP e converte em `Tool` da jangada."""
    from .tools import Tool

    raw = await client.list_tools()
    tools: list[Tool] = []
    for t in raw:
        name = getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else None)
        desc = getattr(t, "description", None) or (t.get("description") if isinstance(t, dict) else "") or ""
        schema = (getattr(t, "inputSchema", None) or getattr(t, "input_schema", None)
                  or (t.get("inputSchema") if isinstance(t, dict) else None)
                  or {"type": "object", "properties": {}})
        if name:
            tools.append(Tool(name=name, description=desc, parameters=schema))
    return tools


def _result_text(res: Any) -> str:
    """Extrai texto do resultado de `call_tool` do servidor MCP."""
    content = getattr(res, "content", None)
    if content:
        textos = [getattr(b, "text", None) for b in content]
        juntos = "\n".join(t for t in textos if t)
        if juntos:
            return juntos
    data = getattr(res, "data", None)
    if data is not None:
        return data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str)
    return str(res)


async def run_agent(
    llm: Any,
    prompt: str,
    *,
    client: Any,
    max_iterations: int = 10,
    system: str | None = None,
) -> Any:
    """Roda o agente MCP: lista as tools do `client`, e itera
    (modelo pede tool → `client.call_tool` → reenvia) até a resposta final ou
    `max_iterations`. Devolve o `Completion` final. Funciona em qualquer provider.

    `client` é um `MCPClient` (ou qualquer objeto com `list_tools`/`call_tool` async).

        from jangada_ai import LLM
        from jangada_ai.mcp import MCPClient, run_agent

        llm = LLM("openai", "gpt-4o-mini")
        async with MCPClient("https://meu-mcp/mcp/") as mcp:
            ans = await run_agent(llm, "Role uns dados", client=mcp)
            print(ans.text)
    """
    import warnings

    from .message import Message

    tools = await mcp_tools(client)
    history: list[Message] = [Message("user", prompt)]
    comp = None
    for _ in range(max_iterations):
        comp = await llm.acomplete(None, history=history, system=system, tools=tools)
        if not comp.tool_calls:
            return comp
        results = []
        for call in comp.tool_calls:
            try:
                res = await client.call_tool(call.name, call.args)
                # isError=True é uma chamada MCP BEM-SUCEDIDA que a tool
                # reportou como falha — sem isso o modelo recebe o erro como
                # se fosse resultado normal e não tem como reagir de propósito.
                results.append(call.result(_result_text(res), is_error=bool(getattr(res, "isError", False))))
            except Exception as e:  # erro vira tool_result p/ o modelo reagir
                results.append(call.result(f"erro ao executar a tool: {e}", is_error=True))
        history.append(comp.assistant_message())
        history.append(Message.tool_results(*results))
    # Atingiu max_iterations com tool_calls ainda pendentes: o `comp` devolvido
    # não é a resposta final do modelo, é o último passo do loop — sem aviso,
    # isso passa por resposta normal em silêncio.
    warnings.warn(
        f"run_agent atingiu max_iterations={max_iterations} com tool_calls pendentes; "
        "a resposta devolvida não é necessariamente a final. Aumente max_iterations "
        "se a tarefa precisar de mais rodadas.",
        stacklevel=2,
    )
    return comp
