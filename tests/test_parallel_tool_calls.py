"""`parallel_tool_calls=` canônico: tradução por provider, Agent e run_agent (sync e async)."""
from __future__ import annotations

import pytest

from jangada_ai import LLM, Agent, Message, to_tool
from jangada_ai.message import Completion, ToolCall
from jangada_ai.providers.anthropic import AnthropicProvider
from jangada_ai.providers.openai_compat import GroqProvider, OpenAIProvider


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def clima(cidade: str) -> str:
    """Clima de uma cidade."""
    return "sol"


TOOLS = [to_tool(clima)]
MSGS = [Message("user", "clima?")]


class _Endpoint:
    def __init__(self, resp):
        self.resp, self.calls = resp, []

    def create(self, **kw):
        self.calls.append(kw)
        return self.resp

    async def acreate(self, **kw):
        self.calls.append(kw)
        return self.resp


def _openai(prov_cls=OpenAIProvider, model="gpt-4o-mini"):
    prov = prov_cls(model=model, api_key="k")
    ep = _Endpoint(_Obj(choices=[_Obj(message=_Obj(content="ok", tool_calls=None),
                                      finish_reason="stop")], usage=None))

    class _AsyncCompletions:
        async def create(self, **kw):
            return await ep.acreate(**kw)

    prov._client = _Obj(chat=_Obj(completions=ep))
    prov._aclient = _Obj(chat=_Obj(completions=_AsyncCompletions()))
    return prov, ep


def _llm_com(prov):
    llm = LLM(prov.name, prov.model, api_key="k")
    llm.provider = prov
    return llm


# ------------------------- client (fronteira) -------------------------

def test_tool_extra_so_envia_quando_ha_tools():
    from jangada_ai.client import _tool_extra

    assert _tool_extra(None, None, False) == {}
    assert _tool_extra([clima], None, None).get("parallel_tool_calls") is None
    assert _tool_extra([clima], None, False)["parallel_tool_calls"] is False
    assert _tool_extra([clima], None, 1)["parallel_tool_calls"] is True


def test_nome_reservado_no_graph():
    from jangada_ai.graph import RESERVED_NAMES

    assert "parallel_tool_calls" in RESERVED_NAMES


# ------------------------- OpenAI / Groq (chat.completions) -------------------------

def test_openai_complete_envia_parallel_tool_calls():
    prov, ep = _openai()
    _llm_com(prov).complete("clima?", tools=[clima], parallel_tool_calls=False)
    assert ep.calls[-1]["parallel_tool_calls"] is False


async def test_openai_acomplete_envia_parallel_tool_calls():
    prov, ep = _openai()
    await _llm_com(prov).acomplete("clima?", tools=[clima], parallel_tool_calls=False)
    assert ep.calls[-1]["parallel_tool_calls"] is False


def test_openai_padrao_nao_envia_o_campo():
    prov, ep = _openai()
    _llm_com(prov).complete("clima?", tools=[clima])
    assert "parallel_tool_calls" not in ep.calls[-1]


def test_openai_sem_tools_descarta():
    # a OpenAI devolve 400 se parallel_tool_calls vier sem tools
    prov, _ = _openai()
    kw = prov._kwargs(MSGS, {"parallel_tool_calls": False})
    assert "parallel_tool_calls" not in kw


def test_groq_envia_parallel_tool_calls():
    prov, _ = _openai(GroqProvider, "openai/gpt-oss-120b")
    kw = prov._kwargs(MSGS, {"tools": TOOLS, "parallel_tool_calls": False})
    assert kw["parallel_tool_calls"] is False


def test_openai_responses_envia_parallel_tool_calls():
    prov = OpenAIProvider(model="gpt-4o-mini", api_key="k")
    kw = prov._responses_kwargs(MSGS, {"tools": TOOLS, "parallel_tool_calls": False})
    assert kw["parallel_tool_calls"] is False
    kw = prov._responses_kwargs(MSGS, {"tools": TOOLS})
    assert "parallel_tool_calls" not in kw


# ------------------------- Anthropic -------------------------

@pytest.mark.parametrize("tc, esperado", [
    (None, {"type": "auto", "disable_parallel_tool_use": True}),
    ("auto", {"type": "auto", "disable_parallel_tool_use": True}),
    ("required", {"type": "any", "disable_parallel_tool_use": True}),
    ("clima", {"type": "tool", "name": "clima", "disable_parallel_tool_use": True}),
    ("none", {"type": "none"}),
])
def test_anthropic_vai_dentro_do_tool_choice(tc, esperado):
    prov = AnthropicProvider(model="claude-opus-4-8", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": TOOLS, "tool_choice": tc, "parallel_tool_calls": False})
    assert kw["tool_choice"] == esperado
    assert "parallel_tool_calls" not in kw


def test_anthropic_true_e_o_padrao_nao_mexe():
    prov = AnthropicProvider(model="claude-opus-4-8", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": TOOLS, "parallel_tool_calls": True})
    assert "tool_choice" not in kw and "parallel_tool_calls" not in kw


# ------------------------- Mistral / Gemini / Ollama / Bedrock -------------------------

def test_mistral_chat_envia_e_conversations_descarta():
    from jangada_ai.providers.mistral import MistralProvider

    prov = MistralProvider(model="mistral-large-latest", api_key="k")
    kw = prov._kwargs(MSGS, {"tools": TOOLS, "parallel_tool_calls": False})
    assert kw["parallel_tool_calls"] is False
    conv, _ = prov._conv_kwargs(MSGS, {"tools": TOOLS, "parallel_tool_calls": False})
    assert "parallel_tool_calls" not in str(conv)


def test_gemini_descarta():
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider

    prov = GeminiProvider(model="gemini-2.5-flash", api_key="k")
    assert "parallel_tool_calls" not in prov._translate({"parallel_tool_calls": False, "temperature": 0.1})


def test_ollama_descarta():
    from jangada_ai.providers.ollama import OllamaProvider

    prov = OllamaProvider(model="llama3.2")
    assert "parallel_tool_calls" not in prov._translate({"parallel_tool_calls": False})


def test_bedrock_descarta():
    from jangada_ai.providers.bedrock import BedrockProvider

    prov = BedrockProvider(model="anthropic.claude-x")
    assert prov._translate({"parallel_tool_calls": False, "max_tokens": 5}) == {"maxTokens": 5}


# ------------------------- Agent e run_agent -------------------------

class _GravaLLM:
    """Pede a tool na 1ª chamada e responde na 2ª; grava os kwargs."""

    def __init__(self):
        self.kwargs: list[dict] = []

    def complete(self, prompt, **kw):
        self.kwargs.append(kw)
        if len(self.kwargs) == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="c1", name="clima", args={"cidade": "Recife"})])
        return Completion(text="sol", model="m", provider="fake")

    async def acomplete(self, prompt, **kw):
        return self.complete(prompt, **kw)


def test_agent_run_repassa_parallel_tool_calls():
    llm = _GravaLLM()
    res = Agent(llm, tools=[clima], parallel_tool_calls=False).run("clima em Recife?")
    assert res.text == "sol"
    assert all(k["parallel_tool_calls"] is False for k in llm.kwargs)


async def test_agent_arun_repassa_parallel_tool_calls():
    llm = _GravaLLM()
    await Agent(llm, tools=[clima], parallel_tool_calls=False).arun("clima em Recife?")
    assert all(k["parallel_tool_calls"] is False for k in llm.kwargs)


async def test_agent_astream_repassa_parallel_tool_calls():
    llm = _GravaLLM()
    async for _ in Agent(llm, tools=[clima], parallel_tool_calls=False).astream("clima?"):
        pass
    assert llm.kwargs and all(k["parallel_tool_calls"] is False for k in llm.kwargs)


def test_agent_padrao_nao_envia_o_kwarg():
    # LLMs duck-typed antigos (sem o parâmetro) continuam funcionando
    llm = _GravaLLM()
    Agent(llm, tools=[clima]).run("clima?")
    assert all("parallel_tool_calls" not in k for k in llm.kwargs)


async def test_run_agent_repassa_parallel_tool_calls():
    from jangada_ai.mcp import run_agent

    class _MCP:
        async def list_tools(self):
            return TOOLS

        async def call_tool(self, name, args):
            return "sol"

    llm = _GravaLLM()
    comp = await run_agent(llm, "clima?", client=_MCP(), parallel_tool_calls=False)
    assert comp.text == "sol"
    assert all(k["parallel_tool_calls"] is False for k in llm.kwargs)
    llm2 = _GravaLLM()
    await run_agent(llm2, "clima?", client=_MCP())
    assert all("parallel_tool_calls" not in k for k in llm2.kwargs)


# ------------------------- stream_complete -------------------------

def test_stream_complete_repassa_ao_provider():
    from jangada_ai.providers.registry import register
    from tests.conftest import FakeProvider

    vistos: list[dict] = []

    class _P(FakeProvider):
        name = "fake_ptc"

        def stream_events(self, messages, **o):
            from jangada_ai.message import StreamEvent
            vistos.append(o)
            yield StreamEvent("done", completion=Completion(text="ok", model=self.model,
                                                            provider=self.name))

    register("fake_ptc", lambda: _P)
    list(LLM("fake_ptc", "m").stream_complete("oi", tools=[clima], parallel_tool_calls=False))
    assert vistos[-1]["parallel_tool_calls"] is False


async def test_astream_complete_repassa_ao_provider():
    from jangada_ai.message import StreamEvent
    from jangada_ai.providers.registry import register
    from tests.conftest import FakeProvider

    vistos: list[dict] = []

    class _P(FakeProvider):
        name = "fake_aptc"

        async def astream_events(self, messages, **o):
            vistos.append(o)
            yield StreamEvent("done", completion=Completion(text="ok", model=self.model,
                                                            provider=self.name))

    register("fake_aptc", lambda: _P)
    async for _ in LLM("fake_aptc", "m").astream_complete("oi", tools=[clima],
                                                          parallel_tool_calls=False):
        pass
    assert vistos[-1]["parallel_tool_calls"] is False
