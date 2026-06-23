"""Function calling real: o modelo pede a tool, executamos e reenviamos."""
from __future__ import annotations

import pytest

from jangada_ai import Message

from ._live import PROVIDERS, live_llm

pytestmark = pytest.mark.integration


def somar(a: int, b: int) -> int:
    """Soma dois números inteiros."""
    return a + b


@pytest.mark.parametrize("provider", PROVIDERS)
def test_tool_round_trip(provider):
    llm = live_llm(provider)
    pergunta = "Quanto é 21 + 21? Use a ferramenta somar e responda só o número."
    comp = llm.complete(pergunta, tools=[somar], tool_choice="auto")
    if not comp.tool_calls:
        pytest.skip(f"{provider} não pediu a tool nesta rodada (não determinístico)")

    call = comp.tool_calls[0]
    assert call.name == "somar"
    saida = somar(**call.args)
    final = llm.complete(
        None,
        history=[
            Message("user", pergunta),
            comp.assistant_message(),
            Message.tool_results(call.result(str(saida))),
        ],
        tools=[somar],
    )
    assert "42" in final.text
