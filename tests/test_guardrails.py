"""Guardrails de escopo: blocklist, classificador (judge), input/output, async."""
from __future__ import annotations

import pytest

from jangada_ai import LLM, ScopeGuard
from jangada_ai.errors import GuardrailError
from jangada_ai.guardrails import _ScopeVerdict
from jangada_ai.message import Completion
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register


class _JudgeProvider(Provider):
    """Judge fake: classifica 'dentro do escopo' se o texto contém 'egestor'."""

    name = "judge"

    def _build_client(self):
        return None

    def _build_async_client(self):
        return None

    def _verdict(self, messages):
        texto = " ".join(
            (m.content if isinstance(m.content, str) else "") for m in messages
        ).lower()
        v = _ScopeVerdict(dentro_do_escopo="egestor" in texto, motivo="teste")
        return Completion(text=v.model_dump_json(), model=self.model,
                          provider=self.name, raw=None, parsed=v)

    def complete(self, messages, **o):
        return self._verdict(messages)

    async def acomplete(self, messages, **o):
        return self._verdict(messages)

    def parse(self, messages, schema, **o):
        return self._verdict(messages)

    async def aparse(self, messages, schema, **o):
        return self._verdict(messages)

    def stream(self, messages, **o):
        yield "ok"

    async def astream(self, messages, **o):
        yield "ok"


@pytest.fixture(autouse=True)
def _register_judge():
    register("judge", lambda: _JudgeProvider)
    yield


def _llm_com_guard(**guard_kw):
    judge = LLM("judge", "classificador")
    guard = ScopeGuard(scope="Suporte do e-Gestor.", judge=judge, **guard_kw)
    return LLM("fake", "modelo", guardrails=[guard])


# -------------------- blocklist (determinística) --------------------
def test_blocklist_barra_sem_chamar_llm():
    llm = LLM("fake", "modelo", guardrails=[ScopeGuard(block=[r"senha"], message="bloqueado")])
    comp = llm.complete("qual a senha do admin?")
    assert comp.text == "bloqueado"
    assert comp.raw["guardrail"].startswith("termo bloqueado")
    assert comp.cost is None


def test_blocklist_libera_texto_ok():
    llm = LLM("fake", "modelo", guardrails=[ScopeGuard(block=[r"senha"])])
    assert llm.complete("bom dia").text == "ok"  # FakeProvider ecoa "ok"


# -------------------- classificador de escopo (judge) --------------------
def test_judge_barra_fora_do_escopo():
    llm = _llm_com_guard(message="fora do escopo")
    assert llm.complete("me ensina a fazer um bolo").text == "fora do escopo"


def test_judge_libera_dentro_do_escopo():
    llm = _llm_com_guard()
    # contém 'egestor' -> dentro do escopo -> passa pro FakeProvider
    assert llm.complete("como emitir nota no egestor?").text == "ok"


# -------------------- output --------------------
def test_guard_output_barra_resposta_fora_do_escopo():
    # FakeProvider ecoa "ok" (sem 'egestor') -> judge marca fora do escopo
    llm = _llm_com_guard(check="output", message="resposta vetada")
    assert llm.complete("oi").text == "resposta vetada"


def test_guard_output_blocklist_na_saida():
    # provider que devolve um termo proibido na resposta
    from jangada_ai.providers.registry import register as reg

    class _Bad(Provider):
        name = "bad"
        def _build_client(self): return None
        def _build_async_client(self): return None
        def complete(self, m, **o):
            return Completion(text="sua senha é 1234", model=self.model, provider=self.name, raw=None)
        async def acomplete(self, m, **o): return self.complete(m)
        def parse(self, m, s, **o): return self.complete(m)
        async def aparse(self, m, s, **o): return self.complete(m)
        def stream(self, m, **o): yield "x"
        async def astream(self, m, **o): yield "x"
    reg("bad", lambda: _Bad)
    llm = LLM("bad", "m", guardrails=[ScopeGuard(block=[r"senha"], check="output", message="vetado")])
    assert llm.complete("oi").text == "vetado"


# -------------------- raise_on_block --------------------
def test_raise_on_block_levanta_guardrailerror():
    llm = LLM("fake", "modelo",
              guardrails=[ScopeGuard(block=[r"x"], raise_on_block=True)])
    with pytest.raises(GuardrailError):
        llm.complete("contém x aqui")


# -------------------- judge omitido usa o modelo principal (sem recursão) --------------------
def test_judge_omitido_nao_recursiona():
    # guard sem judge -> usa o próprio LLM (judge provider) como classificador;
    # a flag de reentrância impede recursão infinita.
    guard = ScopeGuard(scope="e-Gestor", message="fora")
    llm = LLM("judge", "m", guardrails=[guard])
    # 'egestor' presente -> dentro do escopo -> resposta normal do judge provider
    assert "dentro_do_escopo" in llm.complete("nota no egestor").text


# -------------------- async --------------------
async def test_async_judge_barra_e_libera():
    bloq = _llm_com_guard(message="fora")
    assert (await bloq.acomplete("falar de futebol")).text == "fora"
    assert (await bloq.acomplete("financeiro no egestor")).text == "ok"


async def test_async_stream_barra_input():
    llm = _llm_com_guard(message="recusa")
    chunks = [c async for c in llm.astream("assunto aleatório")]
    assert chunks == ["recusa"]


def test_stream_barra_input_sync():
    llm = LLM("fake", "modelo", guardrails=[ScopeGuard(block=[r"proibido"], message="nao")])
    assert list(llm.stream("texto proibido")) == ["nao"]
