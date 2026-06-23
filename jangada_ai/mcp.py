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


class MCPClient:
    """Cliente MCP da jangada (async). Conecta por URL (streamable-http) ou
    stdio (subprocesso). Em cima do pacote oficial `mcp` — `pip install "jangada-ai[mcp]"`.

        from jangada_ai.mcp import MCPClient
        async with MCPClient("https://meu-mcp/mcp/") as mcp:
            tools = await mcp.list_tools()
            res = await mcp.call_tool("roll_dice", {"n_dice": 3})

        # stdio (servidor local como subprocesso):
        async with MCPClient(command="python", args=["server.py"]) as mcp:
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
    ) -> None:
        if not url and not command:
            raise ValueError("Informe uma url (http) ou um command (stdio).")
        self.url = url
        self.command = command
        self.args = args or []
        self.env = env
        self.headers = headers
        self._session: Any = None
        self._stack: Any = None

    async def __aenter__(self) -> "MCPClient":
        from contextlib import AsyncExitStack

        try:
            from mcp import ClientSession
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[mcp]"') from exc

        self._stack = AsyncExitStack()
        if self.url:
            from mcp.client.streamable_http import streamablehttp_client
            read, write, *_ = await self._stack.enter_async_context(
                streamablehttp_client(self.url, headers=self.headers))
        else:
            from mcp.client.stdio import StdioServerParameters, stdio_client
            params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
            read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._session = None

    async def list_tools(self) -> Any:
        return (await self._session.list_tools()).tools

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        return await self._session.call_tool(name, arguments)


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
                results.append(call.result(_result_text(res)))
            except Exception as e:  # erro vira tool_result p/ o modelo reagir
                results.append(call.result(f"erro ao executar a tool: {e}", is_error=True))
        history.append(comp.assistant_message())
        history.append(Message.tool_results(*results))
    return comp  # atingiu o limite de iterações
