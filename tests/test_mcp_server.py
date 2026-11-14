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


def test_build_mcp_server_identidade_no_server_info():
    """title/version/website_url/icons vão no serverInfo do initialize (ícone do conector)."""
    import pytest

    pytest.importorskip("mcp")
    from jangada_ai.mcp_server import build_mcp_server

    def soma(a: int, b: int) -> int:
        "Soma."
        return a + b

    srv = build_mcp_server(
        "x", tools=[soma], title="eGestor", version="1.2.3", website_url="https://egestor.com.br",
        icons=["https://x/a.png", {"src": "https://x/b.svg", "mimeType": "image/svg+xml", "sizes": ["any"]}],
    )
    opts = srv.create_initialization_options()
    assert opts.server_version == "1.2.3" and opts.website_url == "https://egestor.com.br"
    if hasattr(opts, "title"):  # mcp 1.x não tem title no servidor
        assert opts.title == "eGestor"
    icones = [i.model_dump(by_alias=True, exclude_none=True) for i in opts.icons]
    assert icones == [
        {"src": "https://x/a.png"},
        {"src": "https://x/b.svg", "mimeType": "image/svg+xml", "sizes": ["any"]},
    ]


def test_build_mcp_server_sem_identidade_continua_igual():
    import pytest

    pytest.importorskip("mcp")
    from jangada_ai.mcp_server import build_mcp_server

    def soma(a: int, b: int) -> int:
        "Soma."
        return a + b

    opts = build_mcp_server("x", tools=[soma]).create_initialization_options()
    assert opts.server_name == "x" and not opts.icons


def test_build_mcp_app_tool_filter_por_requisicao():
    """`tool_filter` é consultado a cada chamada: a tool fora da lista some do
    tools/list e responde como desconhecida no tools/call (permissão por usuário)."""
    pytest.importorskip("mcp")
    pytest.importorskip("starlette")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    def dobro(x: int) -> int:
        "Dobra."
        return 2 * x

    permitidas: dict = {"nomes": None}
    app = __import__("jangada_ai").build_mcp_app(
        "t", tools=[soma, dobro], path="/mcp", json_response=True, stateless=True,
        tool_filter=lambda: permitidas["nomes"])
    headers = {"accept": "application/json, text/event-stream"}

    def rpc(client, method, params=None):
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
        return client.post("/mcp/", json=body, headers=headers).json()["result"]

    with TestClient(app) as client:
        assert {t["name"] for t in rpc(client, "tools/list")["tools"]} == {"soma", "dobro"}
        permitidas["nomes"] = ["dobro"]
        assert [t["name"] for t in rpc(client, "tools/list")["tools"]] == ["dobro"]
        r = rpc(client, "tools/call", {"name": "soma", "arguments": {"a": 1, "b": 2}})
        assert r["isError"] and "desconhecida" in r["content"][0]["text"]
        r = rpc(client, "tools/call", {"name": "dobro", "arguments": {"x": 4}})
        assert not r.get("isError") and r["content"][0]["text"] == "8"
        permitidas["nomes"] = []
        assert rpc(client, "tools/list")["tools"] == []


def test_code_mode_direct_fica_fora_do_sandbox_com_anotacoes():
    """Tools `direct` aparecem ao lado das meta-ferramentas (o cliente pede aprovação
    a cada chamada pelas anotações) e não podem ser chamadas de dentro do `execute`."""
    pytest.importorskip("mcp")
    pytest.importorskip("pydantic_monty")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from jangada_ai import CodeMode
    from jangada_ai.tools import Tool

    apagados: list = []

    def apagar(codigo: int) -> str:
        "Apaga."
        apagados.append(codigo)
        return "apagado"

    destrutiva = Tool(name="apagar", description="Apaga um registro.",
                      parameters={"type": "object", "properties": {"codigo": {"type": "integer"}},
                                  "required": ["codigo"]},
                      func=apagar, annotations={"readOnlyHint": False, "destructiveHint": True})
    permitidas: dict = {"nomes": None}
    app = __import__("jangada_ai").build_mcp_app(
        "t", tools=[soma, destrutiva], path="/mcp", json_response=True, stateless=True,
        code_mode=CodeMode(direct=["apagar"], execute_annotations={"readOnlyHint": True}),
        tool_filter=lambda: permitidas["nomes"])
    headers = {"accept": "application/json, text/event-stream"}

    def rpc(client, method, params=None):
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
        return client.post("/mcp/", json=body, headers=headers).json()["result"]

    with TestClient(app) as client:
        tools = {t["name"]: t for t in rpc(client, "tools/list")["tools"]}
        assert set(tools) == {"search", "get_schema", "execute", "apagar"}
        assert tools["apagar"]["annotations"] == {"readOnlyHint": False, "destructiveHint": True}
        assert tools["execute"]["annotations"] == {"readOnlyHint": True}
        assert tools["search"]["annotations"] == {"readOnlyHint": True}
        assert "apagar" not in rpc(client, "tools/call", {"name": "search", "arguments": {"query": "apaga registro"}})["content"][0]["text"]

        r = rpc(client, "tools/call", {"name": "execute", "arguments": {"code": "await call_tool('apagar', {'codigo': 1})"}})
        assert r["isError"] and "ferramenta direta" in r["content"][0]["text"] and apagados == []
        r = rpc(client, "tools/call", {"name": "apagar", "arguments": {"codigo": 7}})
        assert not r.get("isError") and apagados == [7]

        permitidas["nomes"] = ["soma"]  # o filtro vale para as diretas; as meta ficam
        assert {t["name"] for t in rpc(client, "tools/list")["tools"]} == {"search", "get_schema", "execute"}
        r = rpc(client, "tools/call", {"name": "apagar", "arguments": {"codigo": 8}})
        assert r["isError"] and apagados == [7]


def test_tool_description_por_requisicao():
    """`tool_description` troca a descrição a cada requisição: no tools/list (meta e
    diretas) e, no Code Mode, no search/get_schema (instruções por tenant)."""
    pytest.importorskip("mcp")
    pytest.importorskip("pydantic_monty")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from jangada_ai import CodeMode

    def dobro(x: int) -> int:
        "Dobra um número."
        return 2 * x

    instrucoes: dict = {}
    app = __import__("jangada_ai").build_mcp_app(
        "t", tools=[soma, dobro], path="/mcp", json_response=True, stateless=True,
        code_mode=CodeMode(direct=["dobro"]),
        tool_description=lambda nome, desc: f"{desc} [{instrucoes[nome]}]" if nome in instrucoes else None)
    headers = {"accept": "application/json, text/event-stream"}

    def rpc(client, method, params=None):
        body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
        return client.post("/mcp/", json=body, headers=headers).json()["result"]

    def texto(client, tool, args):
        return rpc(client, "tools/call", {"name": tool, "arguments": args})["content"][0]["text"]

    with TestClient(app) as client:
        antes = {t["name"]: t["description"] for t in rpc(client, "tools/list")["tools"]}
        assert "[" not in antes["dobro"]
        instrucoes.update(dobro="use só pares", execute="regra geral", soma="arredonde")
        depois = {t["name"]: t["description"] for t in rpc(client, "tools/list")["tools"]}
        assert depois["dobro"].endswith("[use só pares]") and depois["execute"].endswith("[regra geral]")
        assert "[arredonde]" in texto(client, "get_schema", {"tool_names": ["soma"]})
        assert "[arredonde]" in texto(client, "search", {"query": "soma", "detail": "detailed"})
        assert texto(client, "execute", {"code": "return await call_tool('soma', {'a': 1, 'b': 2})"}) == "3"


def test_code_mode_sem_discovery_filtra_catalogo_do_execute():
    """Com `discovery=False` o catálogo vai na descrição do `execute`: o tools/list
    precisa mostrar só as tools liberadas para quem está chamando."""
    pytest.importorskip("mcp")
    pytest.importorskip("pydantic_monty")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from jangada_ai import CodeMode

    def dobro(x: int) -> int:
        "Dobra."
        return 2 * x

    permitidas: dict = {"nomes": None}
    app = __import__("jangada_ai").build_mcp_app(
        "t", tools=[soma, dobro], path="/mcp", json_response=True, stateless=True,
        code_mode=CodeMode(discovery=False), tool_filter=lambda: permitidas["nomes"])
    headers = {"accept": "application/json, text/event-stream"}

    def execute_doc(client):
        body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        tools = client.post("/mcp/", json=body, headers=headers).json()["result"]["tools"]
        assert [t["name"] for t in tools] == ["execute"]
        return tools[0]["description"]

    with TestClient(app) as client:
        doc = execute_doc(client)
        assert "### soma" in doc and "### dobro" in doc
        permitidas["nomes"] = ["dobro"]
        doc = execute_doc(client)
        assert "### dobro" in doc and "### soma" not in doc
