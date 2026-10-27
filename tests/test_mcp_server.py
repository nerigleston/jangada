"""Servidor MCP nativo (jangada): coleta de tools/agent + build (stdio/http)."""
from __future__ import annotations

import pytest

from jangada_ai.mcp_server import _collect, _stringify


def soma(a: int, b: int) -> int:
    """Soma dois números."""
    return a + b


class _FakeAgent:
    def run(self, q):
        from jangada_ai.message import Completion
        return Completion(text=f"resposta: {q}", model="fake", provider="fake")


def test_collect_tools_gera_spec_e_func():
    specs, funcs = _collect([soma], None)
    assert [s.name for s in specs] == ["soma"]
    assert "Soma" in specs[0].description
    assert specs[0].parameters["type"] == "object"
    assert funcs["soma"](2, 3) == 5            # executável


def test_collect_agent_vira_tool_ask():
    specs, funcs = _collect(None, _FakeAgent())
    assert [s.name for s in specs] == ["ask"]
    assert "question" in specs[0].parameters.get("properties", {})


def test_collect_vazio_levanta():
    with pytest.raises(ValueError):
        _collect(None, None)


def test_stringify():
    from jangada_ai.message import Completion
    assert _stringify("oi") == "oi"
    assert _stringify(Completion(text="t", model="m", provider="p")) == "t"
    assert _stringify({"a": 1}) == '{"a": 1}'


def test_build_mcp_server_stdio():
    pytest.importorskip("mcp")
    srv = __import__("jangada_ai").build_mcp_server("t", tools=[soma])
    assert srv is not None


def test_build_mcp_app_http():
    pytest.importorskip("mcp")
    pytest.importorskip("starlette")
    app = __import__("jangada_ai").build_mcp_app("t", tools=[soma], path="/mcp")
    assert app is not None  # Starlette app pronto para montar/uvicorn


def test_build_mcp_app_lifespan_reentrante():
    """O mesmo app sobrevive a vários ciclos de lifespan (Mangum na Lambda
    dispara startup+shutdown a cada invocação de um container quente)."""
    pytest.importorskip("mcp")
    pytest.importorskip("starlette")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    app = __import__("jangada_ai").build_mcp_app(
        "t", tools=[soma], path="/mcp", json_response=True, stateless=True)
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    headers = {"accept": "application/json, text/event-stream"}
    for _ in range(3):
        with TestClient(app) as client:  # cada `with` = um ciclo de lifespan
            r = client.post("/mcp/", json=body, headers=headers)
            assert r.status_code == 200
            assert "soma" in r.text
