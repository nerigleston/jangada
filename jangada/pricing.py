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
# Ordem importa: regras mais específicas primeiro (são inseridas por último,
# já que register_price prepende — então registramos genéricas antes).
register_price(r"llama-3\.3-70b", 0.59, 0.79)               # Groq (aprox.)
register_price(r"gemini-2\.5-flash", 0.30, 2.50)
register_price(r"gemini-3\.1-flash-lite", 0.10, 0.40)
register_price(r"gemini-3\.5-flash", 1.50, 9.00)            # confirmado (mai/2026)
register_price(r"claude-haiku", 1.00, 5.00)                # aprox.
register_price(r"claude-sonnet", 3.00, 15.00)              # aprox.
register_price(r"claude-opus", 15.00, 75.00)               # aprox.
register_price(r"gpt-4o-mini", 0.15, 0.60)
register_price(r"gpt-4o", 2.50, 10.00)
register_price(r"gpt-5\.2", 1.75, 14.00)                   # confirmado (jun/2026)
