"""E2E local do servidor MCP do jangada: sobe o exemplo por stdio e conecta com
o MCPClient do próprio jangada (sem rede/API). Pula se o SDK `mcp` não estiver."""
from __future__ import annotations

import os
import sys

import pytest

pytest.importorskip("mcp")

from jangada_ai import MCPClient  # noqa: E402

SERVER = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "mcp_server_example.py")


async def test_servidor_jangada_via_mcpclient():
    async with MCPClient(command=sys.executable, args=[SERVER]) as client:
        tools = await client.list_tools()
        nomes = {t.name for t in tools}
        assert {"somar", "saudacao"} <= nomes

        r = await client.call_tool("somar", {"a": 2, "b": 5})
        assert "7" in r.content[0].text

        r2 = await client.call_tool("saudacao", {"nome": "Ana"})
        assert "Ana" in r2.content[0].text
