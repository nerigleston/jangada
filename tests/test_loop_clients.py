"""Clientes async x event loop: dois `asyncio.run` seguidos com o mesmo provider.

O httpx/aiohttp dos SDKs fica preso ao loop da 1ª requisição; antes, a 2ª chamada
num loop novo falhava com `RuntimeError: Event loop is closed` (achado ao rodar
`Graph.run` duas vezes com o mesmo `LLM`).
"""
from __future__ import annotations

import asyncio
from typing import Any

from jangada_ai.providers.base import Provider
from jangada_ai.providers.gemini import GeminiProvider
from jangada_ai.providers.openai_compat import GroqProvider


class _Loopy(Provider):
    name = "loopy"
    env_key = "LOOPY_KEY"
    builds = 0

    def _build_client(self) -> Any:
        return object()

    def _build_async_client(self) -> Any:
        type(self).builds += 1
        return object()

    def complete(self, messages, **kw):  # pragma: no cover
        raise NotImplementedError

    async def acomplete(self, messages, **kw):  # pragma: no cover
        raise NotImplementedError

    def parse(self, messages, schema, **kw):  # pragma: no cover
        raise NotImplementedError

    async def aparse(self, messages, schema, **kw):  # pragma: no cover
        raise NotImplementedError

    def stream(self, messages, **kw):  # pragma: no cover
        raise NotImplementedError

    async def astream(self, messages, **kw):  # pragma: no cover
        raise NotImplementedError


async def _pega(p: Provider) -> Any:
    return p.aclient


def test_loop_novo_refaz_o_cliente_async():
    p = _Loopy("m")
    a = asyncio.run(_pega(p))
    b = asyncio.run(_pega(p))  # o loop do 1º run já fechou
    assert a is not b


def test_mesmo_loop_reusa_o_cliente_async():
    p = _Loopy("m")

    async def duas_vezes():
        return p.aclient, p.aclient

    a, b = asyncio.run(duas_vezes())
    assert a is b


def test_cliente_injetado_nao_e_trocado():
    p = _Loopy("m")
    meu = object()
    p._aclient = meu
    assert asyncio.run(_pega(p)) is meu
    assert asyncio.run(_pega(p)) is meu


def test_fora_de_loop_nao_mexe():
    p = _Loopy("m")
    a = p.aclient  # sem loop rodando (uso sync de quem só monta o cliente)
    assert p.aclient is a


def test_gemini_refaz_client_e_aio(monkeypatch):
    p = GeminiProvider("gemini-2.5-flash", api_key="x")

    class _Fake:
        def __init__(self):
            self.aio = object()

    monkeypatch.setattr(GeminiProvider, "_build_client", lambda self: _Fake())
    a = asyncio.run(_pega(p))
    b = asyncio.run(_pega(p))
    assert a is not b


def test_responses_async_do_groq_refeito(monkeypatch):
    # Groq (e Azure) têm um cliente async separado para a Responses API (MCP)
    p = GroqProvider("openai/gpt-oss-20b", api_key="x")
    monkeypatch.setattr(GroqProvider, "_openai_class", lambda self, nome: (lambda **kw: object()))

    async def resp():
        return p._aresponses_client()

    a = asyncio.run(resp())
    b = asyncio.run(resp())
    assert a is not b
