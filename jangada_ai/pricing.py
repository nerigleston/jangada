"""Tabela de preços (aproximada) e cálculo de custo por chamada.

ATENÇÃO: preços de API mudam com frequência. Os valores aqui são um retrato
aproximado (USD por 1M de tokens) e servem de ponto de partida. Verifique a
página de preços do provider e sobrescreva com `register_price()` quando
precisar de exatidão para billing.
"""
from __future__ import annotations

import re

# (regex do modelo, (input_per_mtok, output_per_mtok)). Primeira regra que casa vence.
_PRICES: list[tuple[re.Pattern[str], tuple[float, float]]] = []


def register_price(pattern: str, input_per_mtok: float, output_per_mtok: float) -> None:
    """Registra/sobrescreve preço (no início, tem prioridade)."""
    _PRICES.insert(0, (re.compile(pattern), (input_per_mtok, output_per_mtok)))


def price_for(model: str) -> tuple[float, float] | None:
    for rx, price in _PRICES:
        if rx.search(model):
            return price
    return None


def compute_cost(model: str, usage: dict | None) -> float | None:
    """Custo em USD a partir do usage ({'input_tokens', 'output_tokens'})."""
    if not usage:
        return None
    price = price_for(model)
    if price is None:
        return None
    inp = usage.get("input_tokens") or 0
    out = usage.get("output_tokens") or 0
    return (inp * price[0] + out * price[1]) / 1_000_000


# ---------- preços embutidos (aproximados, USD / 1M tokens) ----------
# Ordem: GENÉRICO primeiro, ESPECÍFICO depois. Como register_price PREPENDE, o
# específico fica no início da lista e é checado antes (ex.: gpt-4o-mini precisa
# vencer gpt-4o). Verificado jun/2026 — confira a página de preços do provider.

# Groq (aprox.)
register_price(r"llama-3\.1-8b", 0.05, 0.08)
register_price(r"llama-3\.3-70b", 0.59, 0.79)

# Anthropic (Claude 4.x)
register_price(r"claude-haiku", 1.00, 5.00)                # Haiku 4.5
register_price(r"claude-sonnet", 3.00, 15.00)             # Sonnet 4.6
register_price(r"claude-opus", 5.00, 25.00)              # Opus 4.8 (antes 15/75 = legado)

# Gemini (genérico antes do -lite, que é mais específico)
register_price(r"gemini-2\.5-flash", 0.30, 2.50)
register_price(r"gemini-2\.5-flash-lite", 0.10, 0.40)
register_price(r"gemini-2\.5-pro", 1.25, 10.00)
register_price(r"gemini-3\.1-flash-lite", 0.10, 0.40)
register_price(r"gemini-3\.5-flash", 1.50, 9.00)

# OpenAI (genérico antes dos mini/nano e do gpt-5.2)
register_price(r"gpt-4o", 2.50, 10.00)
register_price(r"gpt-4o-mini", 0.15, 0.60)
register_price(r"gpt-4\.1", 2.00, 8.00)
register_price(r"gpt-4\.1-mini", 0.40, 1.60)
register_price(r"gpt-4\.1-nano", 0.10, 0.40)
register_price(r"gpt-5", 1.25, 10.00)
register_price(r"gpt-5\.2", 1.75, 14.00)

# Embeddings — só input (output = 0)
register_price(r"text-embedding-3-small", 0.02, 0.0)       # OpenAI
register_price(r"text-embedding-3-large", 0.13, 0.0)       # OpenAI
register_price(r"text-embedding-ada-002", 0.10, 0.0)       # OpenAI (legado)
register_price(r"gemini-embedding", 0.15, 0.0)             # gemini-embedding-001

# OpenRouter — o modelo é qualificado por provedor (ex.: "openai/gpt-4o"), mas
# como price_for usa re.search (substring), as regras acima JÁ casam pelo sufixo
# (openai/gpt-4o, anthropic/claude-sonnet-4.6, google/gemini-2.5-flash, ...). As
# linhas abaixo cobrem modelos populares exclusivos do OpenRouter (preços aprox.
# da página de modelos). Modelos não listados aqui ficam sem custo (cost=None) —
# sobrescreva com register_price() se precisar.
register_price(r"mistral-medium-3", 1.50, 7.50)            # mistralai/mistral-medium-3.5
register_price(r"glm-5", 0.95, 3.00)                       # z-ai/glm-5.2
register_price(r"minimax-m3", 0.30, 1.20)                  # minimax/minimax-m3
