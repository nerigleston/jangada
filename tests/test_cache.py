"""Cache de respostas do LLM: ExactCache e SemanticCache (sync + async)."""
from __future__ import annotations

import pytest

from jangada_ai import LLM, Cache, ExactCache, SemanticCache
from jangada_ai.cache import cache_method, is_cacheable
from jangada_ai.message import Completion, Message
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register


class CountingProvider(Provider):
    """Conta quantas vezes o provider foi realmente chamado (mede cache hit)."""

    name = "counting"
    calls = 0

    def _build_client(self):
        return None

    def _build_async_client(self):
        return None

    def _resp(self, messages):
        type(self).calls += 1
        ult = messages[-1].content
        return Completion(text=f"resposta {type(self).calls}", model=self.model,
                          provider=self.name, raw=ult, usage={"input_tokens": 1, "output_tokens": 1})

    def complete(self, messages, **o):
        return self._resp(messages)

    async def acomplete(self, messages, **o):
        return self._resp(messages)

    def parse(self, messages, schema, **o):
        return self._resp(messages)

    async def aparse(self, messages, schema, **o):
        return self._resp(messages)

    def stream(self, messages, **o):
        yield "ok"

    async def astream(self, messages, **o):
        yield "ok"


@pytest.fixture(autouse=True)
def _register_counting():
    CountingProvider.calls = 0
    register("counting", lambda: CountingProvider)
    yield


class FakeEmbedder:
    """Embeddings determinísticos: cada texto único vira um eixo (cosseno exato)."""

    def __init__(self):
        self._vocab: dict[str, int] = {}

    def _vec(self, text: str) -> list[float]:
        text = text.strip().lower()
        if text not in self._vocab:
            self._vocab[text] = len(self._vocab)
        v = [0.0] * 64
        v[self._vocab[text] % 64] = 1.0
        return v

    def embed(self, text):
        return self._vec(text if isinstance(text, str) else text[0])

    async def aembed(self, text):
        return self._vec(text if isinstance(text, str) else text[0])


# ----------------------------- helpers -----------------------------

def test_cache_method_normaliza_async():
    assert cache_method("acomplete") == "complete"
    assert cache_method("aparse") == "parse"
    assert cache_method("complete") == "complete"


def test_is_cacheable_pula_tools_e_mcp():
    assert is_cacheable("complete", {})
    assert not is_cacheable("complete", {"tools": [object()]})
    assert not is_cacheable("complete", {"mcp_servers": ["x"]})
    assert not is_cacheable("stream", {})


# ----------------------------- ExactCache -----------------------------

def test_exact_cache_evita_segunda_chamada():
    llm = LLM("counting", "m", cache=ExactCache())
    a = llm.complete("oi")
    b = llm.complete("oi")
    assert a.text == b.text == "resposta 1"
    assert CountingProvider.calls == 1            # 2ª veio do cache


def test_exact_cache_difere_por_mensagem():
    llm = LLM("counting", "m", cache=ExactCache())
    llm.complete("oi")
    llm.complete("tchau")
    assert CountingProvider.calls == 2            # prompts diferentes, sem hit


def test_exact_cache_difere_por_params():
    cache = ExactCache()
    quente = LLM("counting", "m", temperature=0.9, cache=cache)
    frio = LLM("counting", "m", temperature=0.1, cache=cache)
    quente.complete("oi")
    frio.complete("oi")
    assert CountingProvider.calls == 2            # escopo (params) diferente


def test_exact_cache_ttl_expira(monkeypatch):
    import jangada_ai.cache as cache_mod
    agora = [1000.0]

    class _Clock:                                 # relógio controlado, local ao módulo cache
        @staticmethod
        def time():
            return agora[0]

    monkeypatch.setattr(cache_mod, "time", _Clock)  # não toca no módulo time global
    llm = LLM("counting", "m", cache=ExactCache(ttl=10))
    llm.complete("oi")
    agora[0] += 20                                # passou do ttl
    llm.complete("oi")
    assert CountingProvider.calls == 2


def test_exact_cache_lru_evicta():
    cache = ExactCache(max_size=1)
    llm = LLM("counting", "m", cache=cache)
    llm.complete("a")
    llm.complete("b")                             # evicta "a"
    llm.complete("a")                             # "a" saiu -> recomputa
    assert CountingProvider.calls == 3


async def test_exact_cache_async():
    llm = LLM("counting", "m", cache=ExactCache())
    await llm.acomplete("oi")
    await llm.acomplete("oi")
    assert CountingProvider.calls == 1


async def test_async_reusa_cache_do_sync():
    """sync e async compartilham a mesma chave (método normalizado)."""
    llm = LLM("counting", "m", cache=ExactCache())
    llm.complete("oi")                            # popula via sync
    res = await llm.acomplete("oi")              # acerta via async
    assert res.text == "resposta 1" and CountingProvider.calls == 1


# ----------------------------- SemanticCache -----------------------------

def test_semantic_cache_hit_exato():
    cache = SemanticCache(FakeEmbedder(), threshold=0.9)
    llm = LLM("counting", "m", cache=cache)
    llm.complete("qual o saldo?")
    b = llm.complete("qual o saldo?")             # mesmo texto -> cosseno 1.0
    assert b.text == "resposta 1" and CountingProvider.calls == 1


def test_semantic_cache_miss_abaixo_do_threshold():
    cache = SemanticCache(FakeEmbedder(), threshold=0.9)
    llm = LLM("counting", "m", cache=cache)
    llm.complete("qual o saldo?")
    llm.complete("como faço um bolo?")           # vetor ortogonal -> cosseno 0
    assert CountingProvider.calls == 2


def test_semantic_cache_respeita_escopo():
    cache = SemanticCache(FakeEmbedder(), threshold=0.9)
    a = LLM("counting", "m", temperature=0.1, cache=cache)
    b = LLM("counting", "m", temperature=0.9, cache=cache)
    a.complete("oi")
    b.complete("oi")                              # mesmo texto, escopo diferente
    assert CountingProvider.calls == 2


async def test_semantic_cache_async():
    cache = SemanticCache(FakeEmbedder(), threshold=0.9)
    llm = LLM("counting", "m", cache=cache)
    await llm.acomplete("oi")
    await llm.acomplete("oi")
    assert CountingProvider.calls == 1


# ----------------------------- integração com guardrails -----------------------------

def test_tools_nao_sao_cacheadas():
    def soma(a: int, b: int) -> int:
        "Soma."
        return a + b

    llm = LLM("counting", "m", cache=ExactCache())
    llm.complete("2+2?", tools=[soma])
    llm.complete("2+2?", tools=[soma])
    assert CountingProvider.calls == 2            # com tools, nunca cacheia
