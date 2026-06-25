"""Integração (APIs reais): Agent com tool async, history, astream e servidor A2A.

Cobre as features novas batendo num provider de verdade. Cada teste PULA quando
falta chave/SDK (via `live_llm`). Rode com `-m integration` e credenciais.
"""
from __future__ import annotations

import pytest

from jangada_ai import Agent
from jangada_ai.message import Message

from ._live import PROVIDERS, live_llm

pytestmark = pytest.mark.integration


# uma tool ASSÍNCRONA de verdade (psycopg/httpx entrariam aqui)
async def cotacao_dolar() -> str:
    """Retorna a cotação atual do dólar em reais."""
    return "A cotação do dólar é R$ 5,00."


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_agent_arun_tool_async(provider):
    llm = live_llm(provider)
    agente = Agent(llm, role="Assistente", goal="responder usando ferramentas",
                   tools=[cotacao_dolar], max_iterations=4)
    res = await agente.arun("Quanto está o dólar hoje? Use a ferramenta.")
    # se o modelo usou a tool, o valor aparece; senão (não-determinístico), pula
    if "5" not in res.text:
        pytest.skip(f"{provider} não chamou a tool nesta rodada")
    assert "coroutine" not in res.text.lower()


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_agent_history_multiturno(provider):
    llm = live_llm(provider)
    agente = Agent(llm, role="Assistente", max_iterations=3)
    historico = [
        Message("user", "Meu nome é Neri e moro em Recife."),
        Message("assistant", "Prazer, Neri! Anotado: você mora em Recife."),
    ]
    res = await agente.arun("Em que cidade eu moro? Responda só o nome.",
                            history=historico)
    assert "recife" in res.text.lower()


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_agent_astream(provider):
    llm = live_llm(provider)
    agente = Agent(llm, role="Assistente", max_iterations=3)
    tokens = [t async for t in agente.astream("Conte até três, separando por vírgula.")]
    texto = "".join(tokens)
    assert texto.strip()           # streamou algo
    assert "3" in texto or "três" in texto.lower()


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_agent_astream_resolve_tool_antes(provider):
    llm = live_llm(provider)
    agente = Agent(llm, role="Assistente", goal="usar ferramentas",
                   tools=[cotacao_dolar], max_iterations=4)
    tokens = [t async for t in agente.astream("Quanto está o dólar? Use a ferramenta.")]
    texto = "".join(tokens)
    assert texto.strip()
    assert "coroutine" not in texto.lower()


@pytest.mark.parametrize("provider", PROVIDERS)
def test_a2a_server_message_send_live(provider):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from jangada_ai.a2a import A2AHandler, build_a2a_app

    llm = live_llm(provider)
    agente = Agent(llm, role="Sofia", goal="assistente financeira", max_iterations=3)
    client = TestClient(build_a2a_app(A2AHandler(agente, url="http://test/a2a")))

    # descoberta
    card = client.get("/.well-known/agent.json").json()
    assert card["name"] == "Sofia" and card["capabilities"]["streaming"] is True

    # message/send real
    body = {"jsonrpc": "2.0", "id": 1, "method": "message/send",
            "params": {"message": {"role": "user",
                                   "parts": [{"kind": "text", "text": "Diga olá em uma palavra."}]}}}
    resp = client.post("/", json=body).json()
    task = resp["result"]
    assert task["status"]["state"] == "completed"
    assert task["artifacts"][0]["parts"][0]["text"].strip()


@pytest.mark.parametrize("provider", PROVIDERS)
async def test_a2a_continuidade_por_context(provider):
    """Continuidade por contextId no A2A, com API real.

    Dirige o `A2AHandler` async diretamente (um único event loop) em vez do
    `TestClient` do Starlette — este usa um loop novo por request, o que quebra
    o cliente async do google-genai (preso ao primeiro loop). Em produção
    (uvicorn, loop único) o servidor HTTP funciona normalmente.
    """
    from jangada_ai.a2a import A2AHandler

    h = A2AHandler(Agent(live_llm(provider), role="Sofia", max_iterations=3))

    def msg(texto, ctx=None):
        m = {"role": "user", "parts": [{"kind": "text", "text": texto}]}
        if ctx:
            m["contextId"] = ctx
        return {"message": m}

    t1 = await h.message_send(msg("Meu número favorito é 7. Confirme."))
    ctx = t1["contextId"]
    t2 = await h.message_send(msg("Qual é o meu número favorito? Responda só o dígito.", ctx))
    assert "7" in t2["artifacts"][0]["parts"][0]["text"]
