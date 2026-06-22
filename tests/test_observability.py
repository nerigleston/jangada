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


def test_id_gerado_quando_nao_informado():
    obs = _CapturingObs()
    with obs.trace(name="x") as t:
        t.log(_comp())
    payload_id = obs.sent[0]["trace"]["id"]
    assert payload_id and len(payload_id) >= 8   # uuid4
