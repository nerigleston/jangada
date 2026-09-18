"""Conectores sobre a BrasilAPI (https://brasilapi.com.br) — pública, sem chave.

Reúne dados brasileiros muito pedidos: CEP, cadastro de CNPJ, bancos, feriados
nacionais, DDD e taxas/índices (SELIC, CDI, IPCA). Cada função devolve texto
pronto para o modelo; erros de rede/HTTP viram mensagem (via `_http.ToolError`),
nunca exceção que escapa para o loop de tool calling.

Shapes formatados defensivamente (`.get`) porque a BrasilAPI agrega várias
fontes e pode variar campos. Endpoints públicos, sem autenticação.
"""
from __future__ import annotations

import urllib.parse
from typing import Any

from .._http import ToolError, request_json

_BASE = "https://brasilapi.com.br/api"


def _get(path: str) -> Any:
    """GET em `{_BASE}{path}` devolvendo JSON (levanta `ToolError` em falha)."""
    return request_json(f"{_BASE}{path}")


def _seg(valor: Any) -> str:
    """Um segmento de path seguro (sem `/`, `..`, espaço cru)."""
    return urllib.parse.quote(str(valor).strip(), safe="")


def _digitos(valor: str) -> str:
    return "".join(c for c in str(valor) if c in "0123456789")


def consultar_cep(cep: str) -> str:
    """Consulta o endereço de um CEP brasileiro (logradouro, bairro, cidade, UF)
    e, quando disponível, as coordenadas. Use para descobrir o endereço de um CEP.

    cep: o CEP, com ou sem traço (ex.: "01310-100" ou "01310100").
    """
    n = _digitos(cep)
    if len(n) != 8:
        return f"CEP inválido: esperado 8 dígitos, recebi {len(n)}."
    try:
        d = _get(f"/cep/v2/{n}")
    except ToolError as e:
        return f"Erro ao consultar o CEP: {e}"
    partes = [
        d.get("street"),
        d.get("neighborhood"),
        f"{d.get('city', '')}/{d.get('state', '')}".strip("/"),
        f"CEP {n[:5]}-{n[5:]}",
    ]
    linha = ", ".join(p for p in partes if p)
    loc = (d.get("location") or {}).get("coordinates") or {}
    if loc.get("latitude") and loc.get("longitude"):
        linha += f" (lat {loc['latitude']}, lon {loc['longitude']})"
    return linha or "(CEP sem dados)"


def consultar_cnpj(cnpj: str) -> str:
    """Consulta o cadastro de uma empresa pelo CNPJ na Receita (razão social,
    nome fantasia, situação, CNAE, endereço, porte, sócios). Use para saber quem
    é a empresa dona de um CNPJ — diferente de `validar_cnpj`, que só confere os
    dígitos.

    cnpj: o CNPJ, com ou sem pontuação (ex.: "19.131.243/0001-97").
    """
    from .documentos import _cnpj_chars, _cnpj_formato_ok  # aceita CNPJ alfanumérico

    n = _cnpj_chars(cnpj)
    if not _cnpj_formato_ok(n):
        return f"CNPJ inválido: esperado 14 caracteres (2 últimos numéricos), recebi {len(n)}."
    try:
        d = _get(f"/cnpj/v1/{_seg(n)}")
    except ToolError as e:
        return f"Erro ao consultar o CNPJ: {e}"
    linhas = [f"Razão social: {d.get('razao_social', '—')}"]
    if d.get("nome_fantasia"):
        linhas.append(f"Nome fantasia: {d['nome_fantasia']}")
    if d.get("descricao_situacao_cadastral"):
        linhas.append(f"Situação: {d['descricao_situacao_cadastral']}")
    if d.get("data_inicio_atividade"):
        linhas.append(f"Início da atividade: {d['data_inicio_atividade']}")
    if d.get("cnae_fiscal_descricao"):
        linhas.append(f"Atividade principal: {d['cnae_fiscal_descricao']}")
    endereco = ", ".join(
        str(d[k]) for k in ("logradouro", "numero", "bairro", "municipio", "uf") if d.get(k)
    )
    if endereco:
        linhas.append(f"Endereço: {endereco}")
    if d.get("porte"):
        linhas.append(f"Porte: {d['porte']}")
    socios = [s.get("nome_socio") for s in (d.get("qsa") or []) if s.get("nome_socio")]
    if socios:
        linhas.append(f"Sócios: {', '.join(socios)}")
    return "\n".join(linhas)


def consultar_banco(termo: str) -> str:
    """Consulta um banco brasileiro pelo código de compensação (ex.: "341") ou
    por parte do nome (ex.: "itau"). Devolve nome, código e ISPB.

    termo: código numérico do banco OU um trecho do nome.
    """
    termo = str(termo).strip()
    codigo = _digitos(termo)
    try:
        if codigo and codigo == termo.replace(" ", ""):
            b = _get(f"/banks/v1/{int(codigo)}")
            return _fmt_banco(b)
        bancos = _get("/banks/v1")
    except ToolError as e:
        return f"Erro ao consultar bancos: {e}"
    alvo = termo.lower()
    achados = [
        b for b in bancos
        if alvo in str(b.get("name", "")).lower() or alvo in str(b.get("fullName", "")).lower()
    ]
    if not achados:
        return f"Nenhum banco encontrado para '{termo}'."
    return "\n".join(_fmt_banco(b) for b in achados[:10])


def _fmt_banco(b: dict) -> str:
    nome = b.get("fullName") or b.get("name") or "—"
    return f"{nome} — código {b.get('code', '?')}, ISPB {b.get('ispb', '?')}"


def feriados_nacionais(ano: int) -> str:
    """Lista os feriados nacionais de um ano no Brasil (data, nome e tipo). Use
    para saber datas de feriados ou verificar se um dia é feriado nacional.

    ano: o ano (ex.: 2026). Suportado de 1900 a 2199.
    """
    try:
        ano_int = int(ano)
    except (TypeError, ValueError):
        return f"Ano inválido: '{ano}'."
    try:
        feriados = _get(f"/feriados/v1/{ano_int}")
    except ToolError as e:
        return f"Erro ao consultar feriados: {e}"
    if not feriados:
        return f"(sem feriados retornados para {ano_int})"
    linhas = [f"{f.get('date', '?')} — {f.get('name', '?')} ({f.get('type', '')})" for f in feriados]
    return f"Feriados nacionais de {ano_int}:\n" + "\n".join(linhas)


def consultar_ddd(ddd: str) -> str:
    """Consulta o estado (UF) e as cidades atendidas por um código DDD.

    ddd: o código de dois dígitos (ex.: "11", "81").
    """
    n = _digitos(ddd)
    if len(n) != 2:
        return f"DDD inválido: esperado 2 dígitos, recebi '{ddd}'."
    try:
        d = _get(f"/ddd/v1/{n}")
    except ToolError as e:
        return f"Erro ao consultar o DDD: {e}"
    cidades = d.get("cities") or []
    resumo = ", ".join(cidades[:15])
    if len(cidades) > 15:
        resumo += f" … (+{len(cidades) - 15} cidades)"
    return f"DDD {n} — UF {d.get('state', '?')}. Cidades: {resumo or '—'}"


def taxas_juros(sigla: str | None = None) -> str:
    """Consulta taxas de juros e índices oficiais do Brasil (ex.: SELIC, CDI,
    IPCA). Sem argumento, lista todas as disponíveis.

    sigla: a sigla da taxa (ex.: "Selic", "CDI", "IPCA"); vazio para listar tudo.
    """
    try:
        if sigla:
            t = _get(f"/taxas/v1/{_seg(sigla)}")
            return f"{t.get('nome', sigla)}: {t.get('valor', '?')}%"
        taxas = _get("/taxas/v1")
    except ToolError as e:
        return f"Erro ao consultar taxas: {e}"
    if not taxas:
        return "(nenhuma taxa disponível)"
    return "\n".join(f"{t.get('nome', '?')}: {t.get('valor', '?')}%" for t in taxas)
