"""MCP real.

1) `MCPClient` (client-side) contra o servidor oficial de referência
   `@modelcontextprotocol/server-everything` via stdio (precisa de Node/`npx`):
   tools, resources, prompts e o loop `run_agent` (este último com um LLM real).
2) MCP remoto server-side (Anthropic/OpenAI/Groq) contra `LIVE_MCP_URL`, se definido.
"""

from __future__ import annotations

import os
import shutil

import pytest

from ._live import live_llm

pytestmark = pytest.mark.integration


@pytest.fixture
def everything():
    """Comando do servidor de referência (tools+resources+prompts)."""
    if shutil.which("npx") is None:
        pytest.skip("Node/npx não encontrado (necessário p/ o server-everything)")
    pytest.importorskip("mcp", reason="pip install 'jangada-ai[mcp]'")
    return ("npx", ["-y", "@modelcontextprotocol/server-everything"])


async def test_client_lista_tools(everything):
    from jangada_ai.mcp import MCPClient

    cmd, args = everything
    async with MCPClient(command=cmd, args=args) as mcp:
        nomes = [t.name for t in await mcp.list_tools()]
        assert "add" in nomes or "echo" in nomes


async def test_client_resources_e_prompts(everything):
    from jangada_ai.mcp import MCPClient

    cmd, args = everything
    async with MCPClient(command=cmd, args=args) as mcp:
        recursos = await mcp.list_resources()
        assert recursos  # o everything expõe vários resources

        prompts = await mcp.list_prompts()
        assert prompts
        msgs = await mcp.prompt_messages(prompts[0].name, {})
        assert all(hasattr(m, "role") for m in msgs)


async def test_client_call_tool_echo(everything):
    from jangada_ai.mcp import MCPClient, _result_text

    cmd, args = everything
    async with MCPClient(command=cmd, args=args) as mcp:
        res = await mcp.call_tool("echo", {"message": "JANGADA-OK"})
        assert "JANGADA-OK" in _result_text(res)


async def test_run_agent_real(everything):
    """Agente provider-agnóstico: o LLM real decide chamar a tool `echo` e o
    resultado vem do servidor MCP (não da cabeça do modelo)."""
    from jangada_ai.mcp import MCPClient, run_agent

    llm = live_llm("openai")  # pula se faltar OPENAI_API_KEY
    cmd, args = everything
    async with MCPClient(command=cmd, args=args) as mcp:
        comp = await run_agent(
            llm,
            "Use a ferramenta echo para repetir exatamente este texto: JANGADA-OK",
            client=mcp,
        )
        assert "JANGADA-OK" in comp.text


@pytest.mark.parametrize("provider", ["anthropic", "openai", "groq"])
def test_mcp_remoto_serverside(provider):
    """MCP remoto por URL (server-side). Defina LIVE_MCP_URL (e LIVE_MCP_TOKEN)."""
    url = os.environ.get("LIVE_MCP_URL")
    if not url:
        pytest.skip("defina LIVE_MCP_URL=https://seu-mcp/sse para testar MCP remoto")
    from jangada_ai import MCPServer

    llm = live_llm(provider)
    srv = MCPServer(
        url=url, name="live", authorization_token=os.environ.get("LIVE_MCP_TOKEN")
    )
    comp = llm.complete("Liste o que você consegue fazer via MCP.", mcp_servers=[srv])
    assert comp.text.strip()
