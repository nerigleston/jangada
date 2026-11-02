"""Quem chamou: `request_headers()` e `current_user()` dentro das ferramentas.

Passa pelo app HTTP de verdade (`build_mcp_app` + TestClient), com ferramenta
sync E async, e pelo `tool_filter` (permissão por usuário). Pula sem o SDK `mcp`."""
from __future__ import annotations

import base64
import json

import pytest

from jangada_ai import CurrentUser, current_user, request_headers
from jangada_ai.mcp_server import _HEADERS


def _b64(obj) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")


# ─── leitura dos headers (sem SDK) ───────────────────────────────────────
def test_sem_requisicao_nao_ha_usuario_nem_headers():
    assert current_user() is None
    assert request_headers() == {}


def test_le_identidade_e_claims_do_gateway():
    marca = _HEADERS.set({
        "x-jangada-user-id": "u1",
        "x-jangada-user-email": "ana@empresa.com",
        "x-jangada-user-name": "Ana%20Lu%C3%ADsa",
        "x-jangada-claims": _b64({"empresa": "e1", "ferramentas": ["somar"]}),
    })
    try:
        assert current_user() == CurrentUser(
            id="u1", email="ana@empresa.com", name="Ana Luísa", claims={"empresa": "e1", "ferramentas": ["somar"]})
        assert request_headers()["x-jangada-user-id"] == "u1"
    finally:
        _HEADERS.reset(marca)


def test_claims_ilegiveis_viram_none_sem_quebrar():
    marca = _HEADERS.set({"x-jangada-user-id": "u1", "x-jangada-claims": "%%%nao-e-base64"})
    try:
        assert current_user().claims is None
    finally:
        _HEADERS.reset(marca)


def test_request_headers_devolve_copia():
    marca = _HEADERS.set({"a": "1"})
    try:
        request_headers()["a"] = "mexido"
        assert request_headers()["a"] == "1"
    finally:
        _HEADERS.reset(marca)


# ─── ponta a ponta pelo app HTTP ─────────────────────────────────────────
def _cliente(**kwargs):
    pytest.importorskip("mcp")
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    from jangada_ai import build_mcp_app

    return TestClient(build_mcp_app("teste", stateless=True, json_response=True, **kwargs))


def _rpc(client, method, params=None, headers=None):
    corpo = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    r = client.post(
        "/mcp/",
        json=corpo,
        headers={"accept": "application/json, text/event-stream", "mcp-protocol-version": "2025-06-18", **(headers or {})},
    )
    assert r.status_code == 200, r.text
    return r.json()


def quem_sou_sync() -> str:
    """Devolve o e-mail de quem chamou."""
    u = current_user()
    return u.email if u else "anônimo"


async def quem_sou_async() -> str:
    """Devolve o nome de quem chamou."""
    u = current_user()
    return u.name if u else "anônimo"


GATEWAY = {"x-jangada-user-id": "u7", "x-jangada-user-email": "bia@x.com", "x-jangada-user-name": "Bia"}


def test_ferramenta_sync_e_async_enxergam_quem_chamou():
    with _cliente(tools=[quem_sou_sync, quem_sou_async]) as c:
        r1 = _rpc(c, "tools/call", {"name": "quem_sou_sync", "arguments": {}}, GATEWAY)
        r2 = _rpc(c, "tools/call", {"name": "quem_sou_async", "arguments": {}}, GATEWAY)
        r3 = _rpc(c, "tools/call", {"name": "quem_sou_sync", "arguments": {}})
    assert r1["result"]["content"][0]["text"] == "bia@x.com"
    assert r2["result"]["content"][0]["text"] == "Bia"
    assert r3["result"]["content"][0]["text"] == "anônimo"  # sem headers: sem usuário


def test_tool_filter_por_usuario_via_current_user():
    def filtro():
        u = current_user()
        return None if u and u.id == "admin" else ["quem_sou_sync"]

    with _cliente(tools=[quem_sou_sync, quem_sou_async], tool_filter=filtro) as c:
        comum = _rpc(c, "tools/list", headers={"x-jangada-user-id": "u1"})
        admin = _rpc(c, "tools/list", headers={"x-jangada-user-id": "admin"})
    assert [t["name"] for t in comum["result"]["tools"]] == ["quem_sou_sync"]
    assert {t["name"] for t in admin["result"]["tools"]} == {"quem_sou_sync", "quem_sou_async"}
