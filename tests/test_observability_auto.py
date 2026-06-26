"""Testes do modo automático de observabilidade e do campo `capabilities`."""
from __future__ import annotations

import time

import jangada_ai.observability as obs_mod
from jangada_ai import LLM, Observability
from jangada_ai.message import Completion, ToolCall
from jangada_ai.observability import detect_capabilities


def _comp():
    return Completion(
        text="ok", model="gpt-4o-mini", provider="openai",
        usage={"input_tokens": 3, "output_tokens": 2}, cost=0.0001,
    )


# ---- capabilities no log manual ----

def test_log_capabilities_normaliza_e_deduplica():
    class Cap(Observability):
        def __init__(self):
            super().__init__(api_key="x")
            self.sent = []

        def _send(self, payload):
            self.sent.append(payload)

    obs = Cap()
    with obs.trace(name="x") as t:
        t.log(_comp(), capabilities=["RAG", "rag", " Structured_Output "])
    caps = obs.sent[0]["observations"][0]["capabilities"]
    assert caps == ["rag", "structured_output"]


def test_log_deriva_tools_das_tool_calls():
    comp = Completion(
        text="", model="gpt-4o-mini", provider="openai",
        tool_calls=[ToolCall(id="c1", name="get_weather", args={})],
    )

    class Cap(Observability):
        def __init__(self):
            super().__init__(api_key="x")
            self.sent = []

        def _send(self, payload):
            self.sent.append(payload)

    obs = Cap()
    with obs.trace(name="x") as t:
        t.log(comp, capabilities=["mcp"])
    assert obs.sent[0]["observations"][0]["capabilities"] == ["mcp", "tools"]


# ---- detect_capabilities ----

def test_detect_capabilities_dos_argumentos():
    assert detect_capabilities(images=[1]) == ["vision"]
    assert detect_capabilities(files=[1]) == ["documents"]
    assert detect_capabilities(tools=[1]) == ["tools"]
    assert detect_capabilities(mcp_servers=["u"]) == ["mcp"]
    assert detect_capabilities(method="parse") == ["structured_output"]
    assert detect_capabilities(guardrails=[1]) == ["guardrails"]
    assert detect_capabilities() == []


# ---- modo automático via ambiente ----

def test_auto_observability_desligado_sem_env(monkeypatch):
    monkeypatch.delenv("JANGADA_OBSERVABILITY", raising=False)
    monkeypatch.delenv("JANGADA_OBSERVABILITY_API_KEY", raising=False)
    assert obs_mod.auto_observability() is None


def test_auto_observability_precisa_de_flag_e_token(monkeypatch):
    monkeypatch.setenv("JANGADA_OBSERVABILITY", "true")
    monkeypatch.delenv("JANGADA_OBSERVABILITY_API_KEY", raising=False)
    monkeypatch.delenv("JANGADA_OBSERVABILITY_TOKEN", raising=False)
    assert obs_mod.auto_observability() is None  # sem token -> off

    monkeypatch.setenv("JANGADA_OBSERVABILITY_API_KEY", "lobs_x")
    client = obs_mod.auto_observability()
    assert client is not None and client.api_key == "lobs_x"


def test_complete_dispara_auto_report(monkeypatch):
    """Com o modo automático ligado, um complete() envia um trace em background."""
    sent: list[dict] = []

    class Cap(Observability):
        def _send(self, payload):
            sent.append(payload)

    monkeypatch.setattr(obs_mod, "auto_observability", lambda: Cap(api_key="x"))

    # FakeProvider é registrado pela fixture autouse do conftest.
    llm = LLM("fake", "fake-model")
    llm.complete("oi", tools=[lambda x: x])  # tools -> capability "tools"

    # o envio roda numa thread daemon; espera curto e determinístico
    for _ in range(50):
        if sent:
            break
        time.sleep(0.01)

    assert len(sent) == 1
    o = sent[0]["observations"][0]
    assert "tools" in (o.get("capabilities") or [])
