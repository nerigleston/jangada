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
