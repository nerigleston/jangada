"""Conectores de serviços muito usados no Brasil (prontos p/ `tools=[...]`).

Como as demais ferramentas de `prebuilt/`, cada função é um callable comum (o
schema sai da assinatura) que o modelo pode chamar; você executa o resultado e
reenvia. São **dep-free** (só `urllib`, via `prebuilt/_http.py`) e, neste
primeiro corte, **não precisam de chave** — batem em APIs públicas.

Dois grupos:

- **Documentos** (`documentos.py`): validação de CPF/CNPJ. É algoritmo puro,
  sem rede — serve tanto como ferramenta quanto como função de biblioteca
  (`cpf_valido`/`cnpj_valido` devolvem `bool`).
- **BrasilAPI** (`brasilapi.py`): CEP, CNPJ (cadastro), bancos, feriados
  nacionais, DDD e taxas de juros/índices (SELIC/CDI/IPCA) via
  https://brasilapi.com.br — pública e sem chave.

    from jangada_ai import LLM
    from jangada_ai.prebuilt.br import consultar_cep, validar_cpf

    llm = LLM("openai", "gpt-4o-mini")
    comp = llm.complete("Que rua fica no CEP 01310-100?", tools=[consultar_cep])
"""
from .brasilapi import (
    consultar_banco,
    consultar_cep,
    consultar_cnpj,
    consultar_ddd,
    feriados_nacionais,
    taxas_juros,
)
from .documentos import (
    cnpj_valido,
    cpf_valido,
    validar_cnpj,
    validar_cpf,
    validar_documento,
)

__all__ = [
    # documentos (dep-free, sem rede)
    "validar_cpf",
    "validar_cnpj",
    "validar_documento",
    "cpf_valido",
    "cnpj_valido",
    # BrasilAPI (pública, sem chave)
    "consultar_cep",
    "consultar_cnpj",
    "consultar_banco",
    "feriados_nacionais",
    "consultar_ddd",
    "taxas_juros",
]
