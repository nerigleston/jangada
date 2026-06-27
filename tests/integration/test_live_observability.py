"""Observabilidade real: ingest da lib → backend (api.jangada.dev.br).

Valida ponta a ponta que uma chamada real de LLM vira uma observation aceita
pelo `/v1/ingest` do backend implantado — incluindo os campos novos `status`
(OK / INCOMPLETE) e `finishReason`.

Requer, além da chave de um provider:
  JANGADA_OBSERVABILITY_API_KEY  = chave do projeto (prefixo "lobs_...")
  JANGADA_OBSERVABILITY_ENDPOINT = opcional (default https://api.jangada.dev.br)

Sem a chave do projeto, TODOS os testes deste arquivo são PULADOS (skip).
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import pytest

from jangada_ai.observability import _build_observation

from ._live import PROVIDERS, live_llm

pytestmark = pytest.mark.integration


def _obs_key() -> str:
    key = os.environ.get("JANGADA_OBSERVABILITY_API_KEY") or os.environ.get(
        "JANGADA_OBSERVABILITY_TOKEN"
    )
    if not key:
        pytest.skip(
            "defina JANGADA_OBSERVABILITY_API_KEY (chave do projeto) para testar o ingest"
        )
    return key


def _endpoint() -> str:
    return os.environ.get(
        "JANGADA_OBSERVABILITY_ENDPOINT", "https://api.jangada.dev.br"
    ).rstrip("/")


def _post_ingest(payload: dict) -> tuple[int, dict]:
    """POST /v1/ingest com a chave do projeto. Devolve (status_http, corpo_json)."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{_endpoint()}/v1/ingest",
        data=data,
        headers={"content-type": "application/json", "x-api-key": _obs_key()},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read().decode("utf-8") or "{}"
            return resp.status, json.loads(body)
    except urllib.error.HTTPError as e:  # 4xx/5xx — devolve para a asserção do teste
        body = e.read().decode("utf-8") or "{}"
        return e.code, json.loads(body)


def _first_live_llm():
    """Primeiro provider com chave/SDK disponível (pula se nenhum)."""
    for provider in PROVIDERS:
        from ._live import _has_key  # import tardio para não acoplar

        if _has_key(provider):
            return live_llm(provider)
    pytest.skip("nenhuma chave de provider disponível")


# ---- ingest de chamada normal (status OK) ----

def test_ingest_completion_ok():
    _obs_key()  # pula cedo se não houver chave de projeto
    llm = _first_live_llm()
    comp = llm.complete("Responda apenas com a palavra: pong")

    obs = _build_observation(comp, latency_ms=120, capabilities=None, name="it-obs-ok")
    assert obs["status"] == "OK"

    status, body = _post_ingest({"trace": {"name": "it-obs-ok"}, "observations": [obs]})
    assert status == 201, body
    assert body.get("traceId")
    assert body.get("observations") == 1


# ---- ingest de resposta truncada (status INCOMPLETE + finishReason "length") ----

def test_ingest_completion_incomplete():
    _obs_key()
    llm = _first_live_llm()
    # max_tokens minúsculo força truncamento → finish_reason "length".
    comp = llm.complete(
        "Liste, em um parágrafo longo, os oito planetas do sistema solar.",
        max_tokens=8,
    )

    obs = _build_observation(comp, latency_ms=120, capabilities=None, name="it-obs-trunc")
    # alguns modelos podem não truncar; só asseguramos consistência status<->finishReason
    if comp.finish_reason == "length":
        assert obs["status"] == "INCOMPLETE"
        assert obs["finishReason"] == "length"
    else:
        assert obs["status"] == "OK"

    status, body = _post_ingest({"trace": {"name": "it-obs-trunc"}, "observations": [obs]})
    assert status == 201, body
    assert body.get("traceId")


# ---- a chave inválida é rejeitada (sanidade da auth do ingest) ----

def test_ingest_rejeita_chave_invalida():
    _obs_key()  # garante que o ambiente está configurado para integração
    data = json.dumps({"trace": {"name": "x"}, "observations": []}).encode("utf-8")
    req = urllib.request.Request(
        f"{_endpoint()}/v1/ingest",
        data=data,
        headers={"content-type": "application/json", "x-api-key": "lobs_invalida_xxx"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            code = resp.status
    except urllib.error.HTTPError as e:
        code = e.code
    assert code in (401, 403), f"esperava 401/403 para chave inválida, veio {code}"
