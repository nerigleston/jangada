"""stream_complete / astream_complete: texto incremental + Completion final
(tool_calls, usage, custo) — sync e async, sem rede."""
from __future__ import annotations

import asyncio

import pytest

import jangada_ai.observability as obs_mod
from jangada_ai import LLM, StreamEvent
from jangada_ai.errors import AuthError, RateLimitError
from jangada_ai.message import Completion, Message, ToolCall
from jangada_ai.providers.anthropic import AnthropicProvider
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register

MSGS = [Message("user", "oi")]


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _collect(gen):
    return list(gen)


def _acollect(agen):
    async def run():
        return [ev async for ev in agen]
    return asyncio.run(run())


# ---------------- padrão da base (provider sem stream de eventos) ----------------

def test_padrao_vira_um_texto_e_done_com_custo():
    llm = LLM("fake", "fake-model")
    evs = _collect(llm.stream_complete("oi"))
    assert [e.type for e in evs] == ["text", "done"]
    assert evs[0].text == "ok" and evs[1].completion.text == "ok"
    aevs = _acollect(llm.astream_complete("oi"))
    assert [e.type for e in aevs] == ["text", "done"] and aevs[1].completion.text == "ok"


# ---------------- provider que entrega pedaços + tools ----------------

class _ChunkyProvider(Provider):
    name = "chunky"
    fail_first: list[Exception] = []
    calls = 0

    def _build_client(self):
        return None

    def _build_async_client(self):
        return None

    def _final(self):
        return Completion(text="Vou criar.", model=self.model, provider=self.name,
                          tool_calls=[ToolCall(id="t1", name="write_file", args={"path": "a"})],
                          usage={"input_tokens": 10, "output_tokens": 5}, finish_reason="tool_use")

    def stream_events(self, messages, **o):
        type(self).calls += 1
        if self.fail_first:
            raise self.fail_first.pop(0)
        yield StreamEvent("text", text="Vou ")
        yield StreamEvent("text", text="criar.")
        yield StreamEvent("done", completion=self._final())

    async def astream_events(self, messages, **o):
        type(self).calls += 1
        if self.fail_first:
            raise self.fail_first.pop(0)
        yield StreamEvent("text", text="Vou ")
        yield StreamEvent("text", text="criar.")
        yield StreamEvent("done", completion=self._final())

    complete = acomplete = parse = aparse = stream = astream = lambda self, *a, **k: None  # não usados


@pytest.fixture
def chunky():
    register("chunky", lambda: _ChunkyProvider)
    _ChunkyProvider.fail_first = []
    _ChunkyProvider.calls = 0
    return _ChunkyProvider


def _check(evs):
    assert "".join(e.text for e in evs if e.type == "text") == "Vou criar."
    done = evs[-1].completion
    assert evs[-1].type == "done" and done.tool_calls[0].name == "write_file"
    assert done.usage["output_tokens"] == 5


def test_pedacos_e_tools_sync_e_async(chunky):
    llm = LLM("chunky", "m")
    _check(_collect(llm.stream_complete("oi", tools=[lambda path: path])))
    _check(_acollect(llm.astream_complete("oi", tools=[lambda path: path])))


def test_retry_antes_do_primeiro_evento(chunky, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    chunky.fail_first = [RateLimitError("429", provider="chunky")]
    _check(_collect(LLM("chunky", "m", max_retries=1).stream_complete("oi")))
    assert chunky.calls == 2
    chunky.fail_first, chunky.calls = [RateLimitError("429", provider="chunky")], 0
    _check(_acollect(LLM("chunky", "m", max_retries=1, backoff_base=0).astream_complete("oi")))


def test_erro_definitivo_propaga(chunky):
    chunky.fail_first = [AuthError("401", provider="chunky")]
    with pytest.raises(AuthError):
        _collect(LLM("chunky", "m").stream_complete("oi"))


def test_done_reportado_a_observabilidade_com_streaming(chunky, monkeypatch):
    sent = []
    monkeypatch.setattr("jangada_ai.client.auto_report", lambda comp, **kw: sent.append((comp, kw)))
    _collect(LLM("chunky", "m").stream_complete("oi"))
    assert len(sent) == 1 and "streaming" in sent[0][1]["capabilities"]
    assert sent[0][1]["name"] == "stream_complete"


# ---------------- Anthropic: messages.stream + get_final_message ----------------

def _an_final():
    return _Obj(content=[_Obj(type="text", text="Olá"), _Obj(type="tool_use", id="tu1", name="write_file",
                                                          input={"path": "x"})],
                usage=_Obj(input_tokens=3, output_tokens=7), stop_reason="tool_use")


def test_anthropic_stream_events_sync_e_async():
    final = _an_final()

    class Messages:
        def stream(self, **kw):
            class Ctx:
                def __enter__(s):
                    return _Obj(text_stream=iter(["Ol", "á"]), get_final_message=lambda: final)

                def __exit__(s, *a):
                    return False
            return Ctx()

    class AMessages:
        def stream(self, **kw):
            async def gen():
                for t in ["Ol", "á"]:
                    yield t

            async def final_msg():
                return final

            class Ctx:
                async def __aenter__(s):
                    return _Obj(text_stream=gen(), get_final_message=final_msg)

                async def __aexit__(s, *a):
                    return False
            return Ctx()

    prov = AnthropicProvider(model="claude-haiku-5-5")
    prov._client = _Obj(messages=Messages())
    prov._aclient = _Obj(messages=AMessages())
    for evs in (_collect(prov.stream_events(MSGS)), _acollect(prov.astream_events(MSGS))):
        assert [e.text for e in evs if e.type == "text"] == ["Ol", "á"]
        comp = evs[-1].completion
        assert comp.tool_calls[0].name == "write_file" and comp.tool_calls[0].args == {"path": "x"}
        assert comp.usage["input_tokens"] == 3


# ---------------- OpenAI: chunks crus remontados pelo SDK ----------------

def _oa_chunks():
    from openai.types.chat import ChatCompletionChunk

    base = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-5-mini"}
    raw = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Vou "}}]},
        {"choices": [{"index": 0, "delta": {"content": "criar."}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                                              "function": {"name": "write_file", "arguments": "{\"pa"}}]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "th\": \"a\"}"}}]}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}},
    ]
    return [ChatCompletionChunk.model_validate({**base, **c}) for c in raw]


def test_openai_stream_events_monta_tools_e_usage_sync_e_async():
    pytest.importorskip("openai")  # job "min" do CI roda sem os SDKs
    from jangada_ai.providers.openai_compat import OpenAIProvider

    sent = []

    class Completions:
        def create(self, **kw):
            sent.append(kw)
            return iter(_oa_chunks())

    class ACompletions:
        async def create(self, **kw):
            sent.append(kw)

            async def gen():
                for c in _oa_chunks():
                    yield c
            return gen()

    prov = OpenAIProvider(model="gpt-5-mini")
    prov._client = _Obj(chat=_Obj(completions=Completions()))
    prov._aclient = _Obj(chat=_Obj(completions=ACompletions()))
    tools = [{"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}]
    for evs in (_collect(prov.stream_events(MSGS, tools=tools)), _acollect(prov.astream_events(MSGS, tools=tools))):
        assert "".join(e.text for e in evs if e.type == "text") == "Vou criar."
        comp = evs[-1].completion
        assert comp.tool_calls[0].name == "write_file" and comp.tool_calls[0].args == {"path": "a"}
        assert comp.usage == {"input_tokens": 12, "output_tokens": 6}
        assert comp.finish_reason == "tool_calls"
    assert sent[0]["stream"] is True and sent[0]["stream_options"] == {"include_usage": True}


def test_groq_sem_usage_no_stream_cai_no_padrao():
    from jangada_ai.providers.openai_compat import GroqProvider

    prov = GroqProvider(model="llama-x")
    called = []
    prov.complete = lambda messages, **kw: called.append(1) or Completion(text="t", model="m", provider="groq")
    evs = _collect(prov.stream_events(MSGS))
    assert called == [1] and [e.type for e in evs] == ["text", "done"]
