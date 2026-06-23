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
