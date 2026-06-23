"""Ferramentas pré-prontas para usar em `tools=[...]`.

Cada uma é uma função Python pronta (o schema é derivado da assinatura) que o
modelo pode chamar. Você executa o resultado e reenvia ao modelo.

    from jangada_ai import LLM
    from jangada_ai.prebuilt import tavily_search

    llm = LLM("openai", "gpt-4o-mini")
    comp = llm.complete("Qual a cotação do dólar hoje?", tools=[tavily_search])
    for call in comp.tool_calls:
        resultado = tavily_search(**call.args)   # você executa
        # ... reenvia com Message.tool_results(call.result(resultado))
"""
from .search import brave_search, wikipedia_search
from .tavily import tavily_search, tavily_tool
from .utils import calculator, current_datetime
from .weather import openweather
from .web import fetch_url, http_request

__all__ = [
    # dep-free, sem chave
    "calculator",
    "current_datetime",
    "fetch_url",
    "wikipedia_search",
    "http_request",
    # com chave (env)
    "tavily_search",
    "tavily_tool",
    "brave_search",
    "openweather",
]
