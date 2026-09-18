"""Ferramentas pré-prontas: lógica dep-free + schema de todas (sem rede)."""
from __future__ import annotations

import pytest

from jangada_ai import to_tool
from jangada_ai.prebuilt import (
    brave_search,
    calculator,
    current_datetime,
    fetch_url,
    http_request,
    openweather,
    wikipedia_search,
)


# ----------------- calculator (lógica) -----------------

@pytest.mark.parametrize("expr,esperado", [
    ("2 + 3 * 4", "14"),
    ("(2 + 3) * 4", "20"),
    ("2 ** 10", "1024"),
    ("10 / 4", "2.5"),
    ("7 % 3", "1"),
])
def test_calculator_avalia(expr, esperado):
    assert calculator(expr) == esperado


def test_calculator_rejeita_codigo():
    # nada de nomes/chamadas — não executa código arbitrário
    assert "Erro" in calculator("__import__('os').system('ls')")


# ----------------- current_datetime (lógica) -----------------

def test_current_datetime_retorna_string():
    out = current_datetime("America/Sao_Paulo")
    assert "-" in out and ":" in out


def test_current_datetime_timezone_invalido_cai_para_utc():
    assert "UTC" in current_datetime("Zona/Inexistente")


# ----------------- schemas (keyword-only NÃO aparece) -----------------

@pytest.mark.parametrize("fn,obrig", [
    (calculator, ["expression"]),
    (fetch_url, ["url"]),
    (http_request, ["url"]),
    (wikipedia_search, ["query"]),
    (brave_search, ["query"]),
    (openweather, ["city"]),
])
def test_schema_required(fn, obrig):
    tool = to_tool(fn)
    assert tool.parameters.get("required", []) == obrig


def test_current_datetime_sem_obrigatorios():
    tool = to_tool(current_datetime)
    assert "required" not in tool.parameters  # timezone tem default


def test_api_key_nao_vaza_no_schema():
    # api_key é keyword-only -> não deve aparecer nas properties
    for fn in (brave_search, openweather):
        props = to_tool(fn).parameters["properties"]
        assert "api_key" not in props


# ----------------- tools com chave: erro claro sem a chave -----------------

def test_brave_sem_chave_levanta(monkeypatch):
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="BRAVE_API_KEY"):
        brave_search("python")


def test_openweather_sem_chave_levanta(monkeypatch):
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENWEATHER_API_KEY"):
        openweather("Recife")


# ----------------- helper HTTP: rate limit, auth, timeout, não-JSON -----------------

import io
import urllib.error

import jangada_ai.prebuilt._http as h


class _Headers:
    def __init__(self, retry_after=None):
        self._ra = retry_after
    def get(self, k, default=None):
        return self._ra if k == "Retry-After" else default
    def get_content_type(self):
        return "application/json"


class _Resp:
    def __init__(self, body=b'{"ok": true}', status=200):
        self.body = body
        self.status = status
        self.headers = _Headers()
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self, n=-1): return self.body if n is None or n < 0 else self.body[:n]


def _http_error(code, retry_after=None, body=b"erro"):
    return urllib.error.HTTPError("http://x", code, "msg", _Headers(retry_after), io.BytesIO(body))


def test_retry_no_429_e_respeita_retry_after(monkeypatch):
    sleeps, calls = [], {"n": 0}
    monkeypatch.setattr(h.time, "sleep", lambda s: sleeps.append(s))

    def fake_open(url, *, headers, data, method, timeout):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _http_error(429, retry_after="2")
        return _Resp()
    monkeypatch.setattr(h, "_open", fake_open)

    assert h.request_json("http://x") == {"ok": True}
    assert calls["n"] == 3           # tentou 3x (2 falhas 429 + sucesso)
    assert sleeps == [2.0, 2.0]      # respeitou o Retry-After


def test_401_nao_faz_retry(monkeypatch):
    monkeypatch.setattr(h.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def fake_open(url, **kw):
        calls["n"] += 1
        raise _http_error(401)
    monkeypatch.setattr(h, "_open", fake_open)

    with pytest.raises(h.ToolError, match="Autentica"):
        h.request_json("http://x")
    assert calls["n"] == 1           # não repetiu


def test_timeout_esgota_retries_e_levanta(monkeypatch):
    monkeypatch.setattr(h.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def fake_open(url, **kw):
        calls["n"] += 1
        raise TimeoutError("demorou")
    monkeypatch.setattr(h, "_open", fake_open)

    with pytest.raises(h.ToolError, match="rede/timeout"):
        h.request_json("http://x", retries=2)
    assert calls["n"] == 3           # 1 + 2 retries


def test_resposta_nao_json_levanta(monkeypatch):
    monkeypatch.setattr(h, "_open", lambda url, **kw: _Resp(body=b"<html>nope"))
    with pytest.raises(h.ToolError, match="não-JSON"):
        h.request_json("http://x")


def test_tool_devolve_string_em_erro(monkeypatch):
    # quando o helper falha, a ferramenta devolve texto (não levanta)
    import jangada_ai.prebuilt.search as search
    monkeypatch.setenv("BRAVE_API_KEY", "x")

    def boom(*a, **k):
        raise h.ToolError("Limite de requisições atingido (429).")
    monkeypatch.setattr(search, "request_json", boom)

    out = brave_search("python")
    assert out.startswith("Erro na busca Brave:") and "429" in out


# ----------------- http_request: escape hatch + retry opcional -----------------

import jangada_ai.prebuilt.web as web


def test_http_request_sem_retry_devolve_corpo_de_erro(monkeypatch):
    calls = {"n": 0}

    def fake_open(url, **kw):
        calls["n"] += 1
        raise _http_error(503, body=b"indisponivel")
    monkeypatch.setattr(web, "_open", fake_open)

    out = http_request("http://x")          # retries=0 (padrão)
    assert out == "HTTP 503\nindisponivel"
    assert calls["n"] == 1                   # não repetiu


def test_http_request_com_retry_repete_transitorio(monkeypatch):
    monkeypatch.setattr(web.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def fake_open(url, **kw):
        calls["n"] += 1
        if calls["n"] < 3:
            raise _http_error(503)
        return _Resp(body=b"ok", status=200)
    monkeypatch.setattr(web, "_open", fake_open)

    out = http_request("http://x", retries=2)
    assert out == "HTTP 200\nok"
    assert calls["n"] == 3


def test_http_request_retries_nao_aparece_no_schema():
    props = to_tool(http_request).parameters["properties"]
    assert "retries" not in props and "timeout" not in props
