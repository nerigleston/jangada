"""Testes do cliente de observabilidade (montagem do lote, sem rede)."""
from __future__ import annotations

from jangada_ai import Observability
from jangada_ai.message import Completion


class _CapturingObs(Observability):
    """Captura o payload em vez de enviar pela rede."""
    def __init__(self):
        super().__init__(api_key="lobs_x", endpoint="https://api.exemplo.com")
        self.sent: list[dict] = []

    def _send(self, payload):
        self.sent.append(payload)


def _comp(model="gpt-4o-mini", provider="openai"):
    return Completion(
        text="resposta", model=model, provider=provider,
        usage={"input_tokens": 10, "output_tokens": 4}, cost=0.0003,
    )


def test_lote_agrupa_chamadas_em_um_envio():
    obs = _CapturingObs()
    with obs.trace(name="resumo+tradução", id="req-1") as t:
        t.log(_comp())
        t.log(_comp(provider="groq", model="llama-3.3-70b"))

    assert len(obs.sent) == 1                     # UM POST para o lote inteiro
    payload = obs.sent[0]
    assert payload["trace"]["id"] == "req-1"
    assert payload["trace"]["name"] == "resumo+tradução"
    assert len(payload["observations"]) == 2      # 2 chamadas
    o0 = payload["observations"][0]
    assert o0["provider"] == "openai"
    assert o0["promptTokens"] == 10 and o0["completionTokens"] == 4
    assert o0["costUsd"] == 0.0003


def test_excecao_na_request_vira_observation_de_erro():
    obs = _CapturingObs()
    try:
        with obs.trace(name="falha") as t:
            t.log(_comp())
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    payload = obs.sent[0]
    assert payload["observations"][-1]["status"] == "ERROR"
    assert "boom" in payload["observations"][-1]["error"]


def test_startedAt_enviado_e_derivado_da_latencia():
    from datetime import datetime

    obs = _CapturingObs()
    with obs.trace(name="x") as t:
        t.log(_comp(), latency_ms=500)
        t.log(_comp())  # sem latência -> startedAt = agora
    o0, o1 = obs.sent[0]["observations"]
    # ambas têm startedAt (ISO 8601 parseável)
    inicio0 = datetime.fromisoformat(o0["startedAt"])
    inicio1 = datetime.fromisoformat(o1["startedAt"])
    # a 1ª (latency 500ms) começou ANTES da 2ª (sem latência)
    assert inicio0 < inicio1


def test_trace_startedAt_enviado_e_anterior_as_observations():
    from datetime import datetime

    obs = _CapturingObs()
    with obs.trace(name="x") as t:
        t.log(_comp())  # sem latência: observation começa "agora" (após abrir o trace)
    payload = obs.sent[0]
    assert "startedAt" in payload["trace"]
    inicio_trace = datetime.fromisoformat(payload["trace"]["startedAt"])
    inicio_obs = datetime.fromisoformat(payload["observations"][0]["startedAt"])
    assert inicio_trace <= inicio_obs   # o lote abre antes (ou junto) das chamadas


def test_tool_calls_vao_para_a_observation():
    from jangada_ai.message import ToolCall

    comp = Completion(
        text="", model="gpt-4o-mini", provider="openai",
        tool_calls=[ToolCall(id="c1", name="get_weather", args={"city": "Recife"})],
    )
    obs = _CapturingObs()
    with obs.trace(name="x") as t:
        t.log(comp, name="passo")
    o = obs.sent[0]["observations"][0]
    assert o["tools"] == [{"id": "c1", "name": "get_weather", "args": {"city": "Recife"}}]


def test_tool_results_anexa_resultado_executado():
    from jangada_ai.message import ToolCall

    comp = Completion(
        text="", model="gpt-4o-mini", provider="openai",
        tool_calls=[
            ToolCall(id="c1", name="get_weather", args={"city": "Recife"}),
            ToolCall(id="c2", name="somar", args={"a": 1, "b": 2}),
        ],
    )
    obs = _CapturingObs()
    with obs.trace(name="x") as t:
        # casa por id (c1) e por name (somar)
        t.log(comp, tool_results={"c1": "25°C", "somar": 3})
    tools = obs.sent[0]["observations"][0]["tools"]
    assert tools[0]["result"] == "25°C"   # casou por id
    assert tools[1]["result"] == 3        # casou por name


def test_sem_tool_calls_nao_envia_campo_tools():
    obs = _CapturingObs()
    with obs.trace(name="x") as t:
        t.log(_comp())
    assert "tools" not in obs.sent[0]["observations"][0]


def test_id_gerado_quando_nao_informado():
    obs = _CapturingObs()
    with obs.trace(name="x") as t:
        t.log(_comp())
    payload_id = obs.sent[0]["trace"]["id"]
    assert payload_id and len(payload_id) >= 8   # uuid4
