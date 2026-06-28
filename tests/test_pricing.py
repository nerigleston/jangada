"""Preços: resolução correta nas sobreposições (específico vence o genérico)."""
from __future__ import annotations

import pytest

from jangada_ai.pricing import (
    audio_price_for,
    compute_cost,
    price_for,
    register_audio_price,
    register_price,
)


@pytest.mark.parametrize("model,esperado", [
    ("gpt-4o-mini", (0.15, 0.60)),          # NÃO pode pegar o preço do gpt-4o
    ("openai/gpt-oss-20b", (0.075, 0.30)),  # Groq (id qualificado por provedor)
    ("openai/gpt-oss-120b", (0.15, 0.60)),  # 120b não casa com a regra do 20b
    ("gpt-4o", (2.50, 10.00)),
    ("gpt-4.1", (2.00, 8.00)),
    ("gpt-4.1-mini", (0.40, 1.60)),
    ("gpt-4.1-nano", (0.10, 0.40)),
    ("gpt-5", (1.25, 10.00)),
    ("gpt-5.2", (1.75, 14.00)),             # específico vence gpt-5
    ("gpt-5.4", (2.50, 15.00)),             # específico vence gpt-5
    ("gpt-5.4-mini", (0.75, 4.50)),         # mini vence gpt-5.4
    ("gpt-5.4-nano", (0.20, 1.25)),         # nano vence gpt-5.4 (não pega 2.50/15)
    ("gpt-5.5", (5.00, 30.00)),             # flagship vence gpt-5
    ("gpt-5.5-pro", (30.00, 180.00)),       # Pro vence gpt-5.5 (não pega 5/30)
    ("claude-opus-4-8", (5.00, 25.00)),     # Opus 4.8 (não o legado 15/75)
    ("claude-haiku-4-5", (1.00, 5.00)),
    ("claude-fable-5", (10.00, 50.00)),     # Fable 5 (não cai em claude-opus/sonnet/haiku)
    ("gemini-2.5-flash", (0.30, 2.50)),
    ("gemini-2.5-flash-lite", (0.10, 0.40)),  # -lite vence flash
    ("gemini-2.5-pro", (1.25, 10.00)),
    ("gemini-3.1-pro", (2.00, 12.00)),
    ("gemini-3.1-flash-lite", (0.25, 1.50)),  # corrigido (não é mais 0.10/0.40)
    ("gemini-3.5-flash", (1.50, 9.00)),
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


# ---------- áudio (transcrição por minuto) ----------

@pytest.mark.parametrize("model,por_min", [
    ("whisper-1", 0.006),
    ("gpt-4o-transcribe", 0.006),
    ("gpt-4o-mini-transcribe", 0.003),          # específico vence o gpt-4o-transcribe
    ("whisper-large-v3", 0.111 / 60),
    ("whisper-large-v3-turbo", 0.04 / 60),       # turbo vence o whisper-large-v3 genérico
])
def test_audio_price_for(model, por_min):
    assert audio_price_for(model) == por_min


def test_audio_cost_por_minuto():
    # 90s de whisper-1 a $0.006/min = 1.5min * 0.006
    custo = compute_cost("whisper-1", {"audio_seconds": 90})
    assert round(custo, 6) == round(1.5 * 0.006, 6)


def test_audio_tem_prioridade_e_nao_dupla_conta():
    # gpt-4o-transcribe casa com a tabela de tokens (gpt-4o) E com a de áudio.
    # Com duração presente, deve cobrar por minuto e ignorar tokens (sem somar).
    custo = compute_cost(
        "gpt-4o-transcribe",
        {"audio_seconds": 60, "input_tokens": 1000, "output_tokens": 50},
    )
    assert round(custo, 6) == round(0.006, 6)


def test_audio_sem_preco_cai_para_tokens():
    # modelo multimodal (gemini) sem preço de áudio: usa tokens se houver.
    custo = compute_cost("gemini-2.5-flash", {"audio_seconds": 60, "input_tokens": 1_000_000})
    assert round(custo, 4) == round(0.30, 4)


def test_register_audio_price_sobrescreve():
    register_audio_price(r"meu-stt", 0.01)
    assert audio_price_for("meu-stt-x") == 0.01
    assert round(compute_cost("meu-stt-x", {"audio_seconds": 120}), 4) == round(0.02, 4)
