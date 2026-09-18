"""Regressões da auditoria 2026-09-17 em mcp.py / mcp_server.py / a2a.py."""
from __future__ import annotations

import asyncio
import json

import pytest

from jangada_ai.a2a import A2AHandler, build_a2a_app
from jangada_ai.errors import APIConnectionError
from jangada_ai.mcp import (
    MCPClient,
    MCPServer,
    _erro_antes_do_envio,
    _parece_erro_de_conexao,
    _stop_reason,
    run_agent,
)
from jangada_ai.message import Completion, ToolCall
from jangada_ai.tools import Tool


# ------------------------------------------------------------------ run_agent
class _LLMQuePedeTool:
    """1ª rodada pede `nome`; 2ª responde texto."""

    def __init__(self, nome: str) -> None:
        self.nome, self.n = nome, 0

    async def acomplete(self, prompt, **kw):
        self.n += 1
        if self.n == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="1", name=self.nome, args={})])
        return Completion(text="fim", model="m", provider="fake")


class _ClientMCP:
    def __init__(self) -> None:
        self.chamadas: list[str] = []

    async def list_tools(self):
        return [{"name": "consultar", "description": "", "inputSchema": {"type": "object"}},
                {"name": "deletar_cliente", "description": "", "inputSchema": {"type": "object"}}]

    async def call_tool(self, name, args):
        self.chamadas.append(name)
        return type("R", (), {"content": [type("B", (), {"text": "ok"})()], "isError": False})()


async def test_run_agent_nao_executa_tool_fora_de_allowed_tools():
    client = _ClientMCP()
    comp = await run_agent(_LLMQuePedeTool("deletar_cliente"), "oi", client=client,
                           allowed_tools=["consultar"])
    assert client.chamadas == []                      # NUNCA executou
    assert comp.tool_trace[0]["is_error"] is True
    assert "não está disponível" in comp.tool_trace[0]["result"]


async def test_run_agent_nao_executa_tool_fora_de_tools_pre_listadas():
    client = _ClientMCP()
    tools = [Tool(name="consultar", description="", parameters={"type": "object"})]
    await run_agent(_LLMQuePedeTool("deletar_cliente"), "oi", client=client, tools=tools)
    assert client.chamadas == []


async def test_run_agent_executa_tool_permitida():
    client = _ClientMCP()
    await run_agent(_LLMQuePedeTool("consultar"), "oi", client=client, allowed_tools=["consultar"])
    assert client.chamadas == ["consultar"]


async def test_run_agent_le_is_error_snake_case_do_mcp_2x():
    class _C(_ClientMCP):
        async def call_tool(self, name, args):
            return type("R", (), {"content": [type("B", (), {"text": "falhou"})()], "is_error": True})()

    comp = await run_agent(_LLMQuePedeTool("consultar"), "oi", client=_C())
    assert comp.tool_trace[0]["is_error"] is True


# ------------------------------------------------------------------ MCPClient
class _StackQueFalhaAoFechar:
    async def aclose(self):
        raise RuntimeError("Attempted to exit cancel scope in a different task")


async def test_aexit_zera_sessao_mesmo_se_aclose_levantar():
    mcp = MCPClient("https://x/mcp")
    mcp._session, mcp._stack = object(), _StackQueFalhaAoFechar()
    with pytest.raises(RuntimeError):
        await mcp.aclose()
    assert mcp._session is None and mcp._stack is None


async def test_reconnect_tolera_erro_do_aclose_e_conecta(monkeypatch):
    mcp = MCPClient("https://x/mcp")
    mcp._session, mcp._stack = object(), _StackQueFalhaAoFechar()
    nova = object()

    async def _aenter(self):
        self._session = nova
        return self

    monkeypatch.setattr(MCPClient, "__aenter__", _aenter)
    await mcp.reconnect()
    assert mcp._session is nova


class ReadTimeout(Exception):
    """Mesmo NOME do httpx.ReadTimeout."""


class ConnectError(Exception):
    """Mesmo NOME do httpx.ConnectError."""


def _client_keep_alive(sessao_velha, sessao_nova, **kw):
    mcp = MCPClient("https://x/mcp", keep_alive=True, **kw)
    mcp._session = sessao_velha
    reconexoes = []

    async def _reconnect():
        reconexoes.append(1)
        mcp._session = sessao_nova
        return mcp

    mcp.reconnect = _reconnect
    return mcp, reconexoes


class _Sessao:
    def __init__(self, erro=None):
        self.erro, self.calls = erro, 0

    async def call_tool(self, name, args):
        self.calls += 1
        if self.erro:
            raise self.erro
        return "ok"

    async def read_resource(self, uri):
        self.calls += 1
        if self.erro:
            raise self.erro
        return "recurso"


async def test_call_tool_nao_repete_em_read_timeout():
    # a tool pode ter executado no servidor: repetir = pedido em dobro
    velha, nova = _Sessao(ReadTimeout("t")), _Sessao()
    mcp, reconexoes = _client_keep_alive(velha, nova)
    with pytest.raises(ReadTimeout):
        await mcp.call_tool("criar_pedido", {})
    assert nova.calls == 0            # não repetiu
    assert reconexoes == [1]          # mas reconectou p/ as próximas chamadas


async def test_call_tool_repete_em_connect_error():
    velha, nova = _Sessao(ConnectError("x")), _Sessao()
    mcp, _ = _client_keep_alive(velha, nova)
    assert await mcp.call_tool("f", {}) == "ok"
    assert nova.calls == 1


async def test_call_tool_repete_em_read_timeout_com_retry_tools():
    velha, nova = _Sessao(ReadTimeout("t")), _Sessao()
    mcp, _ = _client_keep_alive(velha, nova, retry_tools=True)
    assert await mcp.call_tool("f", {}) == "ok"


async def test_operacao_idempotente_repete_em_read_timeout():
    velha, nova = _Sessao(ReadTimeout("t")), _Sessao()
    mcp, _ = _client_keep_alive(velha, nova)
    assert await mcp.read_resource("file:///x") == "recurso"


def test_401_403_nao_sao_conexao_caida():
    class HTTPStatusError(Exception):
        def __init__(self, status):
            self.response = type("R", (), {"status_code": status})()

    assert _parece_erro_de_conexao(HTTPStatusError(401)) is False
    assert _parece_erro_de_conexao(HTTPStatusError(403)) is False
    assert _parece_erro_de_conexao(HTTPStatusError(502)) is True
    assert _erro_antes_do_envio(HTTPStatusError(502)) is False


def test_sse_detectado_pelo_path_ignorando_query():
    assert MCPClient("https://x/sse?token=1").transport == "sse"
    assert MCPClient("https://x/sse/").transport == "sse"
    assert MCPClient("https://x/mcp?next=/sse").transport == "streamable-http"


def test_token_nao_aparece_em_repr():
    mcp = MCPClient("https://x/mcp", auth_token="segredo-123", headers={"X-Key": "outro-segredo"})
    assert "segredo" not in repr(mcp)
    srv = MCPServer(url="https://x", name="n", authorization_token="segredo-123")
    assert "segredo" not in repr(srv)


async def test_timeout_vai_para_a_sessao_inclusive_no_stdio(monkeypatch):
    pytest.importorskip("mcp")
    import contextlib

    capturado: dict = {}

    @contextlib.asynccontextmanager
    async def _stdio_fake(params):
        yield (object(), object())

    class _SessionOk:
        def __init__(self, *a, **kw): capturado.update(kw)
        async def __aenter__(self): return self
        async def __aexit__(self, *exc): return False
        async def initialize(self): return None

    monkeypatch.setattr("mcp.client.stdio.stdio_client", _stdio_fake)
    monkeypatch.setattr("mcp.ClientSession", _SessionOk)
    async with MCPClient(command="python", args=["s.py"], timeout=7):
        pass
    t = capturado["read_timeout_seconds"]
    assert (t.total_seconds() if hasattr(t, "total_seconds") else t) == 7


def test_stop_reason_mapeado():
    assert _stop_reason("length") == "maxTokens"
    assert _stop_reason("tool_calls") == "toolUse"
    assert _stop_reason("stop") == "endTurn"
    assert _stop_reason(None) == "endTurn"


async def test_sampling_recusado_por_on_request():
    pytest.importorskip("mcp")
    from jangada_ai.mcp import make_sampling_callback

    class _LLM:
        async def acomplete(self, *a, **kw):  # pragma: no cover
            raise AssertionError("não devia gerar")

    cb = make_sampling_callback(_LLM(), on_request=lambda params: False)
    res = await cb(None, type("P", (), {"messages": []})())
    assert type(res).__name__ == "ErrorData"


async def test_prompt_messages_preserva_imagem():
    import base64

    from jangada_ai.message import ImagePart

    img = type("I", (), {"type": "image", "data": base64.b64encode(b"\x89PNG").decode(),
                         "mimeType": "image/png"})()
    res = type("R", (), {"messages": [type("M", (), {"role": "user", "content": img})()]})()

    mcp = MCPClient("https://x/mcp")

    async def _get_prompt(name, arguments=None):
        return res

    mcp.get_prompt = _get_prompt
    msgs = await mcp.prompt_messages("p")
    assert isinstance(msgs[0].content, list) and isinstance(msgs[0].content[0], ImagePart)


async def test_cooldown_normaliza_erro_cru():
    mcp = MCPClient("https://x/mcp", keep_alive=True)

    async def _falha():
        raise RuntimeError("cancel scope em outra task")

    async with mcp._lock:
        with pytest.raises(APIConnectionError):
            await mcp._conectar_com_cooldown(_falha)
        with pytest.raises(APIConnectionError):   # dentro do cooldown: mesmo erro normalizado
            await mcp._conectar_com_cooldown(_falha)


# ------------------------------------------------------------------ mcp_server
async def test_tool_sync_roda_fora_do_event_loop():
    import threading

    from jangada_ai.mcp_server import _executar

    principal = threading.get_ident()

    def bloqueante(x: int) -> int:
        return threading.get_ident()

    async def assincrona(x: int) -> int:
        return threading.get_ident()

    assert await _executar(bloqueante, {"x": 1}) != principal
    assert await _executar(assincrona, {"x": 1}) == principal


def test_build_mcp_app_exige_bearer_quando_auth_token():
    pytest.importorskip("mcp")
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from jangada_ai.mcp_server import build_mcp_app

    def soma(a: int, b: int) -> int:
        "Soma."
        return a + b

    app = build_mcp_app("t", tools=[soma], auth_token="tok")
    with TestClient(app) as c:
        assert c.post("/mcp/", json={}).status_code == 401
        assert c.post("/mcp/", json={}, headers={"Authorization": "Bearer errado"}).status_code == 401
        ok = c.post("/mcp/", json={}, headers={"Authorization": "Bearer tok"})
        assert ok.status_code != 401


def test_build_mcp_app_avisa_agente_com_memoria():
    pytest.importorskip("mcp")
    pytest.importorskip("starlette")
    from jangada_ai.mcp_server import build_mcp_app

    class _Ag:
        memory = object()
        async def arun(self, q): return "x"

    with pytest.warns(UserWarning, match="COMPARTILHADO"):
        build_mcp_app("t", agent=_Ag())


# ------------------------------------------------------------------ a2a
class _Agente:
    role = "X"

    def __init__(self, erro: Exception | None = None) -> None:
        self.erro = erro

    async def arun(self, pergunta, history=None):
        if self.erro:
            raise self.erro
        return Completion(text=f"eco:{pergunta}", model="m", provider="fake")

    async def astream(self, pergunta, history=None):
        yield "um "
        if self.erro:
            raise self.erro
        yield "dois"

    def card(self, url=None, version="1.0.0"):
        return {"name": "X", "url": url, "version": version, "skills": []}


def _send(texto, ctx=None, rid=1, method="message/send"):
    msg = {"parts": [{"kind": "text", "text": texto}]}
    if ctx:
        msg["contextId"] = ctx
    return {"jsonrpc": "2.0", "id": rid, "method": method, "params": {"message": msg}}


class _StoreSemMutacaoInPlace(dict):
    """Como shelve/Redis: `get` devolve CÓPIA — só reatribuição persiste."""

    def get(self, k, d=None):
        v = super().get(k, d)
        return list(v) if isinstance(v, list) else v

    def setdefault(self, k, d=None):
        return list(super().setdefault(k, d))


async def test_remember_reatribui_no_store_persistente():
    store = _StoreSemMutacaoInPlace()
    h = A2AHandler(_Agente(), store=store)
    await h.handle_rpc(_send("a", ctx="c1"))
    await h.handle_rpc(_send("b", ctx="c1"))
    assert len(dict.get(store, "\x00c1")) == 4


async def test_tasks_e_contextos_tem_limite_lru():
    h = A2AHandler(_Agente(), max_tasks=3, max_contexts=2)
    ids = [(await h.handle_rpc(_send("x", ctx=f"c{i}")))["result"]["id"] for i in range(5)]
    assert len(h._tasks) == 3 and ids[0] not in h._tasks and ids[-1] in h._tasks
    assert len(h._store) == 2


async def test_task_expira_por_ttl(monkeypatch):
    import jangada_ai.a2a as a2a

    agora = [1000.0]
    monkeypatch.setattr(a2a.time, "monotonic", lambda: agora[0])
    h = A2AHandler(_Agente(), task_ttl=10)
    tid = (await h.handle_rpc(_send("x")))["result"]["id"]
    agora[0] += 11
    resp = await h.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tasks/get", "params": {"id": tid}})
    assert resp["error"]["code"] == -32001


async def test_tasks_get_isolado_por_tenant():
    h = A2AHandler(_Agente(), tenant_key=lambda c: c["t"])
    tid = (await h.handle_rpc(_send("segredo"), {"t": "A"}))["result"]["id"]
    get = {"jsonrpc": "2.0", "id": 2, "method": "tasks/get", "params": {"id": tid}}
    assert (await h.handle_rpc(get, {"t": "B"}))["error"]["code"] == -32001
    assert (await h.handle_rpc(get, {"t": "A"}))["result"]["id"] == tid


async def test_pergunta_vazia_e_params_invalidos():
    h = A2AHandler(_Agente())
    vazio = {"jsonrpc": "2.0", "id": 1, "method": "message/send",
             "params": {"message": {"parts": [{"kind": "file", "file": {}}]}}}
    assert (await h.handle_rpc(vazio))["error"]["code"] == -32602
    assert (await h.handle_rpc([_send("batch")]))["error"]["code"] == -32600
    assert (await h.handle_rpc({"jsonrpc": "2.0", "id": 1}))["error"]["code"] == -32600


async def test_erro_interno_nao_vaza_detalhe(caplog):
    h = A2AHandler(_Agente(RuntimeError("postgres://user:senha@10.0.0.5/db")))
    with caplog.at_level("ERROR", logger="jangada_ai"):
        resp = await h.handle_rpc(_send("x"))
    assert resp["error"]["code"] == -32603
    assert "senha" not in json.dumps(resp)
    assert "senha" in caplog.text            # o detalhe fica no log do servidor


async def test_stream_com_falha_emite_failed_final():
    h = A2AHandler(_Agente(RuntimeError("segredo interno")))
    eventos = [ev async for ev in h.message_stream(_send("x")["params"])]
    assert eventos[-1]["final"] is True and eventos[-1]["status"]["state"] == "failed"
    assert "segredo" not in json.dumps(eventos)
    assert h.tasks_get({"id": eventos[0]["id"]})["status"]["state"] == "failed"


async def test_cancel_durante_stream_para_a_geracao():
    h = A2AHandler(_Agente())
    gen = h.message_stream(_send("x")["params"])
    primeiro = await gen.__anext__()
    cancel = await h.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tasks/cancel",
                                 "params": {"id": primeiro["id"]}})
    assert cancel["result"]["status"]["state"] == "canceled"
    resto = [ev async for ev in gen]
    assert resto[-1]["final"] is True and resto[-1]["status"]["state"] == "canceled"


async def test_mensagens_simultaneas_no_mesmo_contexto_nao_intercalam():
    class _Lento(_Agente):
        async def arun(self, pergunta, history=None):
            await asyncio.sleep(0.01)
            return Completion(text=f"n={len(history or [])}", model="m", provider="fake")

    h = A2AHandler(_Lento())
    r = await asyncio.gather(*[h.handle_rpc(_send(f"m{i}", ctx="c")) for i in range(3)])
    vistos = sorted(x["result"]["status"]["message"]["parts"][0]["text"] for x in r)
    assert vistos == ["n=0", "n=2", "n=4"]      # cada uma viu o histórico da anterior
    assert len(h._store["\x00c"]) == 6


async def test_agente_sync_roda_em_thread():
    import threading

    principal = threading.get_ident()

    class _Sync:
        role = "S"

        def run(self, pergunta, history=None):
            return Completion(text=str(threading.get_ident() != principal), model="m", provider="f")

    resp = await A2AHandler(_Sync()).handle_rpc(_send("x"))
    assert resp["result"]["status"]["message"]["parts"][0]["text"] == "True"


def test_app_json_invalido_batch_e_agent_card_json():
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    client = TestClient(build_a2a_app(A2AHandler(_Agente())))
    r = client.post("/", content=b"{nao e json", headers={"content-type": "application/json"})
    assert r.status_code == 200 and r.json()["error"]["code"] == -32700
    assert client.post("/", json=[_send("x")]).json()["error"]["code"] == -32600
    vazio = _send("", method="message/stream")
    assert client.post("/", json=vazio).json()["error"]["code"] == -32602
    novo = client.get("/.well-known/agent-card.json")
    legado = client.get("/.well-known/agent.json")
    assert novo.status_code == legado.status_code == 200 and novo.json() == legado.json()


async def test_keep_alive_paginacao_estilo_mcp2_conecta_antes_de_ler_assinatura(monkeypatch):
    # Regressão (achado no e2e real com mcp 2.2.0): com keep_alive a sessão só
    # nasce na 1ª chamada; ler a assinatura de `list_tools` ANTES de conectar
    # caía no modo posicional do 1.x → TypeError no `list_tools(*, params=)` do 2.x.
    pytest.importorskip("mcp")

    class _Sessao2x:
        def __init__(self):
            self.params = []

        async def list_tools(self, *, params=None):
            self.params.append(getattr(params, "cursor", None))
            if params is None:
                return type("R", (), {"tools": ["a"], "next_cursor": "c2"})()
            return type("R", (), {"tools": ["b"], "next_cursor": None})()

    sessao = _Sessao2x()
    mcp = MCPClient("https://x/mcp", keep_alive=True)

    async def _connect():
        mcp._session = sessao
        return mcp

    mcp.connect = _connect
    assert await mcp.list_tools() == ["a", "b"]
    assert sessao.params == [None, "c2"]


def test_agent_card_estatico_e_real_seguem_spec_0_3():
    from jangada_ai import Agent

    esquemas = {"bearer": {"type": "http", "scheme": "bearer"}}
    estatico = A2AHandler(resolver=lambda c: None, name="svc",
                          security_schemes=esquemas, security=[{"bearer": []}]).agent_card()
    assert estatico["protocolVersion"] and estatico["preferredTransport"] == "JSONRPC"
    assert estatico["securitySchemes"] == esquemas and estatico["security"] == [{"bearer": []}]

    class _LLM:
        model, provider_name = "m", "fake"

    real = A2AHandler(Agent(_LLM(), role="X"), security_schemes=esquemas,
                      security=[{"bearer": []}]).agent_card()
    assert real["securitySchemes"] == esquemas and real["preferredTransport"] == "JSONRPC"
    assert all("parameters" not in sk for sk in real.get("skills", []))
