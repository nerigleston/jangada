"""Preços: resolução correta nas sobreposições (específico vence o genérico)."""
from __future__ import annotations

import pytest

from jangada_ai.pricing import compute_cost, price_for, register_price


@pytest.mark.parametrize("model,esperado", [
    ("gpt-4o-mini", (0.15, 0.60)),          # NÃO pode pegar o preço do gpt-4o
    ("gpt-4o", (2.50, 10.00)),
    ("gpt-4.1", (2.00, 8.00)),
    ("gpt-4.1-mini", (0.40, 1.60)),
    ("gpt-4.1-nano", (0.10, 0.40)),
    ("gpt-5", (1.25, 10.00)),
    ("gpt-5.2", (1.75, 14.00)),             # específico vence gpt-5
    ("claude-opus-4-8", (5.00, 25.00)),     # Opus 4.8 (não o legado 15/75)
    ("claude-haiku-4-5", (1.00, 5.00)),
    ("gemini-2.5-flash", (0.30, 2.50)),
    ("gemini-2.5-flash-lite", (0.10, 0.40)),  # -lite vence flash
    ("gemini-2.5-pro", (1.25, 10.00)),
    ("text-embedding-3-small", (0.02, 0.0)),
    ("text-embedding-3-large", (0.13, 0.0)),
    ("gemini-embedding-001", (0.15, 0.0)),
])
def test_price_for(model, esperado):
    assert price_for(model) == esperado


def test_modelo_desconhecido_retorna_none():
    assert price_for("modelo-que-nao-existe-xyz") is None
    assert compute_cost("modelo-que-nao-existe-xyz", {"input_tokens": 10}) is None


def test_compute_cost():
    # gpt-4o-mini: 1M input + 1M output
    custo = compute_cost("gpt-4o-mini", {"input_tokens": 1_000_000, "output_tokens": 1_000_000})
    assert round(custo, 4) == round(0.15 + 0.60, 4)


def test_register_price_sobrescreve():
    register_price(r"meu-modelo", 1.0, 2.0)
    assert price_for("meu-modelo-x") == (1.0, 2.0)
