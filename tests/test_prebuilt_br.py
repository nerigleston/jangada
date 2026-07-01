"""Conectores Brasil (prebuilt/br): documentos (lógica pura) + BrasilAPI (mock)."""
from __future__ import annotations

import pytest

from jangada_ai import to_tool
import jangada_ai.prebuilt.br.brasilapi as bapi
from jangada_ai.prebuilt import _http
from jangada_ai.prebuilt.br import (
    cnpj_valido,
    consultar_banco,
    consultar_cep,
    consultar_cnpj,
    consultar_ddd,
    cpf_valido,
    feriados_nacionais,
    taxas_juros,
    validar_cnpj,
    validar_cpf,
    validar_documento,
)

# documentos comprovadamente válidos (dígitos verificadores conferidos à mão)
CPF_OK = "529.982.247-25"
CNPJ_OK = "11.222.333/0001-81"


# ----------------- documentos: CPF -----------------

def test_cpf_valido():
    assert cpf_valido(CPF_OK) is True
    assert cpf_valido("52998224725") is True


@pytest.mark.parametrize("ruim", [
    "111.111.111-11",   # sequência repetida
    "529.982.247-24",   # DV errado
    "529.982.247",      # curto demais
    "12345678901",
])
def test_cpf_invalido(ruim):
    assert cpf_valido(ruim) is False


def test_validar_cpf_texto():
    assert "válido" in validar_cpf(CPF_OK)
    assert "inválido" in validar_cpf("529.982.247-24")
    assert "11 dígitos" in validar_cpf("123")


# ----------------- documentos: CNPJ -----------------

def test_cnpj_valido():
    assert cnpj_valido(CNPJ_OK) is True
    assert cnpj_valido("11222333000181") is True


@pytest.mark.parametrize("ruim", [
    "11.111.111/1111-11",
    "11.222.333/0001-80",   # DV errado
    "11222333000",          # curto
])
def test_cnpj_invalido(ruim):
    assert cnpj_valido(ruim) is False


def test_validar_documento_detecta_tipo():
    assert "CPF" in validar_documento(CPF_OK)
    assert "CNPJ" in validar_documento(CNPJ_OK)
    assert "11" in validar_documento("123") and "14" in validar_documento("123")


# ----------------- BrasilAPI: sucesso (request_json mockado) -----------------

@pytest.fixture
def fake_get(monkeypatch):
    """Substitui request_json na brasilapi por uma resposta canned por rota."""
    def _install(resposta):
        def fake(url, **kw):
            return resposta(url) if callable(resposta) else resposta
        monkeypatch.setattr(bapi, "request_json", fake)
    return _install


def test_consultar_cep_formata(fake_get):
    fake_get({
        "street": "Avenida Paulista", "neighborhood": "Bela Vista",
        "city": "São Paulo", "state": "SP",
        "location": {"coordinates": {"latitude": "-23.5", "longitude": "-46.6"}},
    })
    out = consultar_cep("01310-100")
    assert "Avenida Paulista" in out and "São Paulo/SP" in out
    assert "01310-100" in out and "lat -23.5" in out


def test_consultar_cep_valida_tamanho():
    assert "8 dígitos" in consultar_cep("123")


def test_consultar_cnpj_formata(fake_get):
    fake_get({
        "razao_social": "EMPRESA X LTDA", "nome_fantasia": "X",
        "descricao_situacao_cadastral": "ATIVA", "cnae_fiscal_descricao": "Comércio",
        "municipio": "RECIFE", "uf": "PE", "porte": "ME",
        "qsa": [{"nome_socio": "FULANO"}, {"nome_socio": "BELTRANO"}],
    })
    out = consultar_cnpj("11.222.333/0001-81")
    assert "EMPRESA X LTDA" in out and "ATIVA" in out
    assert "FULANO" in out and "BELTRANO" in out


def test_consultar_banco_por_codigo(fake_get):
    fake_get({"name": "BCO DO BRASIL S.A.", "fullName": "Banco do Brasil S.A.",
              "code": 1, "ispb": "00000000"})
    out = consultar_banco("1")
    assert "Banco do Brasil" in out and "código 1" in out


def test_consultar_banco_por_nome(fake_get):
    fake_get([
        {"name": "ITAU UNIBANCO S.A.", "fullName": "Itaú Unibanco S.A.", "code": 341, "ispb": "6"},
        {"name": "BCO DO BRASIL S.A.", "fullName": "Banco do Brasil", "code": 1, "ispb": "0"},
    ])
    out = consultar_banco("itau")
    assert "Itaú" in out and "341" in out
    assert "Banco do Brasil" not in out   # filtrou


def test_feriados_nacionais(fake_get):
    fake_get([
        {"date": "2026-01-01", "name": "Confraternização mundial", "type": "national"},
        {"date": "2026-04-21", "name": "Tiradentes", "type": "national"},
    ])
    out = feriados_nacionais(2026)
    assert "Tiradentes" in out and "2026-01-01" in out


def test_consultar_ddd_trunca(fake_get):
    fake_get({"state": "SP", "cities": [f"CIDADE{i}" for i in range(30)]})
    out = consultar_ddd("11")
    assert "UF SP" in out and "+15 cidades" in out


def test_taxas_uma_e_todas(fake_get):
    fake_get({"nome": "Selic", "valor": 15})
    assert "Selic: 15%" in taxas_juros("Selic")

    fake_get([{"nome": "CDI", "valor": 14.9}, {"nome": "IPCA", "valor": 4.5}])
    out = taxas_juros()
    assert "CDI: 14.9%" in out and "IPCA: 4.5%" in out


# ----------------- BrasilAPI: erro vira texto (não levanta) -----------------

def test_erro_http_vira_texto(monkeypatch):
    def boom(url, **kw):
        raise _http.ToolError("Recurso não encontrado (404).")
    monkeypatch.setattr(bapi, "request_json", boom)
    out = consultar_cep("01310100")
    assert out.startswith("Erro ao consultar o CEP:") and "404" in out


# ----------------- schemas: keyword-only/opcionais corretos -----------------

@pytest.mark.parametrize("fn,obrig", [
    (validar_cpf, ["cpf"]),
    (validar_cnpj, ["cnpj"]),
    (validar_documento, ["numero"]),
    (consultar_cep, ["cep"]),
    (consultar_cnpj, ["cnpj"]),
    (consultar_banco, ["termo"]),
    (feriados_nacionais, ["ano"]),
    (consultar_ddd, ["ddd"]),
])
def test_schema_required(fn, obrig):
    assert to_tool(fn).parameters.get("required", []) == obrig


def test_taxas_sem_obrigatorio():
    # sigla tem default None -> não é obrigatório
    assert "required" not in to_tool(taxas_juros).parameters
