"""Servidor A2A: A2AHandler (lógica pura) + build_a2a_app (Starlette)."""
from __future__ import annotations

import pytest

from jangada_ai import Agent
from jangada_ai.a2a import A2AHandler, _text_from_parts, build_a2a_app
from jangada_ai.message import Completion, Message


class FakeLLM:
    """Responde `answer`; via `astream` emite a resposta em pedaços."""

    def __init__(self, answer="pronto"):
        self.answer = answer
        self.last_history = None

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        return Completion(text=self.answer, model="m", provider="fake")

    async def acomplete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.last_history = history
        return Completion(text=self.answer, model="m", provider="fake")

    async def astream(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.last_history = history
        for pedaco in self.answer.split(" "):
            yield pedaco + " "


def _send(texto, *, ctx=None):
    msg = {"role": "user", "parts": [{"kind": "text", "text": texto}]}
    if ctx:
        msg["contextId"] = ctx
    return {"jsonrpc": "2.0", "id": 1, "method": "message/send", "params": {"message": msg}}


def _send_ctx(texto, context_msg_extra=None):
    msg = {"role": "user", "parts": [{"kind": "text", "text": texto}]}
    return {"message": msg}


# ----------------------------- lógica pura -----------------------------

def test_text_from_parts_ignora_nao_texto():
    assert _text_from_parts([{"kind": "text", "text": "oi"}, {"kind": "file"}]) == "oi"


# ----------------------------- multi-tenant (resolver dinâmico) -----------------------------

def test_handler_exige_agent_ou_resolver():
    with pytest.raises(ValueError):
        A2AHandler()                                   # nenhum
    with pytest.raises(ValueError):
        A2AHandler(Agent(FakeLLM(), role="X"), resolver=lambda c: None)  # ambos
    with pytest.raises(ValueError):
        A2AHandler(resolver=lambda c: None)            # resolver sem name


async def test_resolver_escolhe_agente_por_contexto():
    """o agente é montado por request a partir do contexto (ex.: tenant do JWT)."""
    def resolver(ctx):
        tenant = (ctx or {}).get("tenant")
        return Agent(FakeLLM(f"sou do {tenant}"), role="Sofia")

    h = A2AHandler(resolver=resolver, name="Sofia", tenant_key=lambda c: c.get("tenant", ""))

    t1 = await h.message_send(_send_ctx("oi"), {"tenant": "acme"})
    t2 = await h.message_send(_send_ctx("oi"), {"tenant": "globex"})
    assert t1["artifacts"][0]["parts"][0]["text"] == "sou do acme"
    assert t2["artifacts"][0]["parts"][0]["text"] == "sou do globex"


async def test_historico_isolado_por_tenant():
    """conversas de tenants distintos não se misturam, mesmo no mesmo contextId."""
    capturas = {}

    def resolver(ctx):
        llm = FakeLLM("ok")
        capturas[ctx["tenant"]] = llm
        return Agent(llm, role="Sofia")

    h = A2AHandler(resolver=resolver, name="Sofia", tenant_key=lambda c: c["tenant"])

    def turno(texto, tenant):
        return h.message_send(
            {"message": {"parts": [{"text": texto}], "contextId": "c1"}}, {"tenant": tenant})

    # mesmo contextId "c1" para dois tenants, com perguntas distintas
    await turno("segredo-do-acme", "acme")
    await turno("continua acme", "acme")
    await turno("pergunta-do-globex", "globex")       # globex/c1: histórico vazio

    # acme no 2º turno retomou seu 1º turno; globex (mesmo contextId) NÃO o viu
    acme_textos = " ".join(str(m.content) for m in capturas["acme"].last_history)
    globex_textos = " ".join(str(m.content) for m in capturas["globex"].last_history)
    assert "segredo-do-acme" in acme_textos            # acme retomou seu fio
    assert "segredo-do-acme" not in globex_textos      # globex isolado, não vazou


async def test_card_estatico_com_resolver_sem_contexto():
    h = A2AHandler(resolver=lambda c: Agent(FakeLLM(), role="X"),
                   name="Sofia", description="assistente", url="https://x")
    card = h.agent_card()                              # descoberta, sem contexto
    assert card["name"] == "Sofia" and card["description"] == "assistente"
    assert card["capabilities"]["streaming"] is True and card["skills"] == []


def test_agente_fixo_continua_funcionando():
    h = A2AHandler(Agent(FakeLLM(), role="Sofia"))
    assert h.agent_card()["name"] == "Sofia"


async def test_handler_message_send_devolve_task():
    h = A2AHandler(Agent(FakeLLM("resposta da sofia"), role="Sofia"))
    resp = await h.handle_rpc(_send("qual meu saldo?"))

    task = resp["result"]
    assert resp["jsonrpc"] == "2.0" and resp["id"] == 1
    assert task["kind"] == "task" and task["status"]["state"] == "completed"
    assert task["artifacts"][0]["parts"][0]["text"] == "resposta da sofia"
    assert task["contextId"]  # gerou um contextId


async def test_handler_mantem_historico_por_context():
    llm = FakeLLM("ok")
    h = A2AHandler(Agent(llm, role="Sofia"))

    r1 = await h.handle_rpc(_send("primeira"))
    ctx = r1["result"]["contextId"]
    await h.handle_rpc(_send("segunda", ctx=ctx))

    # no 2º turno o agente recebeu o histórico do 1º (pergunta+resposta)
    hist = llm.last_history
    assert hist[0].content == "primeira"
    assert hist[1].content == "ok"
    assert "segunda" in str(hist[-1].content)


async def test_handler_metodo_desconhecido_vira_erro_rpc():
    h = A2AHandler(Agent(FakeLLM(), role="X"))
    resp = await h.handle_rpc({"jsonrpc": "2.0", "id": 9, "method": "foo/bar"})
    assert resp["error"]["code"] == -32601


async def test_tasks_get_e_cancel():
    h = A2AHandler(Agent(FakeLLM("oi"), role="X"))
    enviado = await h.handle_rpc(_send("vai"))
    tid = enviado["result"]["id"]

    got = await h.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tasks/get",
                              "params": {"id": tid}})
    assert got["result"]["id"] == tid

    # task já `completed` é terminal: a spec manda TaskNotCancelableError (-32002),
    # não sobrescrever o estado.
    cancel = await h.handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel",
                                 "params": {"id": tid}})
    assert cancel["error"]["code"] == -32002
    assert h.tasks_get({"id": tid})["status"]["state"] == "completed"


async def test_tasks_get_inexistente_erro():
    h = A2AHandler(Agent(FakeLLM(), role="X"))
    resp = await h.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "tasks/get",
                               "params": {"id": "nao-existe"}})
    assert resp["error"]["code"] == -32001


async def test_handler_stream_emite_task_e_final():
    h = A2AHandler(Agent(FakeLLM("um dois tres"), role="X"))
    eventos = [ev async for ev in h.message_stream({"message": {"parts": [{"text": "vai"}]}})]

    assert eventos[0]["kind"] == "task" and eventos[0]["status"]["state"] == "working"
    assert eventos[-1]["final"] is True
    assert eventos[-1]["status"]["state"] == "completed"
    assert eventos[-1]["status"]["message"]["parts"][0]["text"].strip() == "um dois tres"


# ----------------------------- servidor Starlette -----------------------------

@pytest.fixture
def client():
    starlette = pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    sofia = A2AHandler(Agent(FakeLLM("resposta http"), role="Sofia", goal="finanças"),
                       url="https://x/a2a")
    orc = A2AHandler(Agent(FakeLLM("orçamento ok"), role="Orcamento"))
    return TestClient(build_a2a_app([sofia, orc]))


def test_well_known_serve_agent_card(client):
    card = client.get("/.well-known/agent.json").json()
    assert card["name"] == "Sofia"
    assert card["capabilities"]["streaming"] is True
    assert card["url"] == "https://x/a2a"


def test_catalogo_lista_agentes(client):
    cards = client.get("/agents").json()
    nomes = {c["name"] for c in cards}
    assert nomes == {"Sofia", "Orcamento"}


def test_post_message_send_http(client):
    resp = client.post("/", json=_send("oi")).json()
    assert resp["result"]["artifacts"][0]["parts"][0]["text"] == "resposta http"


def test_post_agente_nomeado(client):
    resp = client.post("/agents/Orcamento", json=_send("oi")).json()
    assert resp["result"]["artifacts"][0]["parts"][0]["text"] == "orçamento ok"


def test_agente_nomeado_inexistente_404(client):
    resp = client.post("/agents/Fantasma", json=_send("oi"))
    assert resp.status_code == 404


def test_message_stream_sse(client):
    body = {"jsonrpc": "2.0", "id": 2, "method": "message/stream",
            "params": {"message": {"parts": [{"text": "vai"}]}}}
    with client.stream("POST", "/", json=body) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        linhas = [l for l in r.iter_lines() if l and l.startswith("data:")]
    assert linhas, "esperava eventos SSE"
    import json as _json
    ultimo = _json.loads(linhas[-1][len("data:"):])
    assert ultimo["result"]["final"] is True


def test_servidor_multitenant_resolve_pelo_header():
    """o agente é escolhido pelo header Authorization de cada request."""
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    def resolver(ctx):
        tenant = (ctx.get("auth") or "").removeprefix("Bearer ")
        return Agent(FakeLLM(f"resposta de {tenant}"), role="Sofia")

    handler = A2AHandler(resolver=resolver, name="Sofia",
                         tenant_key=lambda c: c.get("auth", ""))
    client = TestClient(build_a2a_app(handler))

    a = client.post("/", json=_send("oi"), headers={"Authorization": "Bearer acme"}).json()
    b = client.post("/", json=_send("oi"), headers={"Authorization": "Bearer globex"}).json()
    assert a["result"]["artifacts"][0]["parts"][0]["text"] == "resposta de acme"
    assert b["result"]["artifacts"][0]["parts"][0]["text"] == "resposta de globex"
