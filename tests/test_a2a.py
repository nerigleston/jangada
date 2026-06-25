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


# ----------------------------- lógica pura -----------------------------

def test_text_from_parts_ignora_nao_texto():
    assert _text_from_parts([{"kind": "text", "text": "oi"}, {"kind": "file"}]) == "oi"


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

    cancel = await h.handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "tasks/cancel",
                                 "params": {"id": tid}})
    assert cancel["result"]["status"]["state"] == "canceled"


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
