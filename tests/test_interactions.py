"""Interactions API / agentes do Gemini — cliente nativo FALSO (sem rede)."""
from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from jangada_ai.errors import APITimeoutError, NotFoundError, OutputValidationError, RateLimitError
from jangada_ai.interactions import (
    GeminiInteractions,
    InteractionFunctionCall,
    InteractionResult,
    native_to_interactions,
)


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #
def _text_step(text, annotations=None):
    return {"type": "model_output", "content": [{"type": "text", "text": text, "annotations": annotations or []}]}


def _interaction(id="int-1", status="completed", steps=None, usage=None, model="gemini-3.8-flash", **kw):
    d = {"id": id, "status": status, "steps": steps or [], "model": model}
    if usage is not None:
        d["usage"] = usage
    d.update(kw)
    return d


class _Erro(Exception):
    def __init__(self, status_code, msg="erro"):
        super().__init__(msg)
        self.status_code = status_code


class FakeAPI:
    def __init__(self, creates=(), gets=(), stream=None):
        self.creates = list(creates)
        self.gets = list(gets)
        self.stream_events = stream
        self.create_calls: list[dict] = []
        self.get_calls: list[tuple] = []
        self.cancelled: list[str] = []
        self.deleted: list[str] = []

    def _pop(self, fila):
        item = fila.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def create(self, **body):
        self.create_calls.append(body)
        if body.get("stream"):
            return _FakeStream(self.stream_events)
        return self._pop(self.creates)

    def get(self, id, **kw):
        self.get_calls.append((id, kw))
        if kw.get("stream"):
            return _FakeStream(self.stream_events)
        return self._pop(self.gets)

    def cancel(self, id, **kw):
        self.cancelled.append(id)
        return _interaction(id=id, status="cancelled")

    def delete(self, id, **kw):
        self.deleted.append(id)


class FakeAsyncAPI:
    def __init__(self, sync: FakeAPI):
        self.s = sync

    async def create(self, **body):
        r = self.s.create(**body)
        if isinstance(r, _FakeStream):
            return _FakeAsyncStream(r.events)
        return r

    async def get(self, id, **kw):
        r = self.s.get(id, **kw)
        if isinstance(r, _FakeStream):
            return _FakeAsyncStream(r.events)
        return r

    async def cancel(self, id, **kw):
        return self.s.cancel(id)

    async def delete(self, id, **kw):
        return self.s.delete(id)


class _FakeStream:
    def __init__(self, events):
        self.events = list(events or [])
        self.closed = False

    def __iter__(self):
        return iter(self.events)

    def close(self):
        self.closed = True


class _FakeAsyncStream:
    def __init__(self, events):
        self.events = list(events)
        self.closed = False

    def __aiter__(self):
        async def gen():
            for e in self.events:
                yield e
        return gen()

    async def close(self):
        self.closed = True


def _gi(api: FakeAPI, model="gemini-3.8-flash") -> GeminiInteractions:
    gi = GeminiInteractions(api_key="k", model=model)
    gi._provider._client = SimpleNamespace(interactions=api, aio=SimpleNamespace(interactions=FakeAsyncAPI(api)))
    return gi


# --------------------------------------------------------------------------- #
# create simples
# --------------------------------------------------------------------------- #
def test_create_simples_texto_usage_citacoes():
    usage = {
        "total_input_tokens": 100, "total_output_tokens": 20, "total_thought_tokens": 5,
        "total_cached_tokens": 40, "total_tool_use_tokens": 10, "total_tokens": 135,
        "grounding_tool_count": [{"type": "google_search", "count": 2}],
    }
    ann = [{"type": "url_citation", "url": "https://a.com", "title": "A", "start_index": 0, "end_index": 5}]
    api = FakeAPI(creates=[_interaction(steps=[_text_step("Olá mundo", ann)], usage=usage, output_text="Olá mundo")])
    r = _gi(api).create("oi", system="seja breve", max_tokens=50, stop="FIM", temperature=0.2)
    assert r.text == "Olá mundo" and r.status == "completed" and r.done
    assert r.citations == [{"type": "url", "url": "https://a.com", "title": "A", "start": 0, "end": 5}]
    assert r.usage == {
        "input_tokens": 110, "output_tokens": 25, "reasoning_tokens": 5, "cache_read_tokens": 40,
        "tool_use_tokens": 10, "server_tool_requests": {"google_search": 2}, "total_tokens": 135,
    }
    body = api.create_calls[0]
    assert body["model"] == "gemini-3.8-flash" and body["input"] == "oi"
    assert body["system_instruction"] == "seja breve"
    assert body["generation_config"] == {"max_output_tokens": 50, "stop_sequences": ["FIM"]}
    assert "temperature" not in str(body)  # não existe na Interactions API


def test_texto_derivado_dos_steps_quando_sem_output_text():
    api = FakeAPI(creates=[_interaction(steps=[{"type": "user_input", "content": []}, _text_step("a"), _text_step("b")])])
    assert _gi(api).create("x").text == "ab"


def test_model_e_agent_sao_exclusivos_e_model_obrigatorio():
    gi = _gi(FakeAPI(), model=None)
    with pytest.raises(ValueError):
        gi.create("x")
    with pytest.raises(ValueError):
        gi.create("x", model="m", agent="a")


def test_response_format_pydantic_preenche_parsed_e_valida():
    class Resp(BaseModel):
        n: int

    api = FakeAPI(creates=[_interaction(steps=[_text_step('{"n": 3}')]), _interaction(steps=[_text_step("nada")])])
    gi = _gi(api)
    r = gi.create("x", response_format=Resp)
    assert r.parsed == Resp(n=3)
    fmt = api.create_calls[0]["response_format"]
    assert fmt["mime_type"] == "application/json" and fmt["schema"]["properties"]["n"]["type"] == "integer"
    with pytest.raises(OutputValidationError):
        gi.create("x", response_format=Resp)


# --------------------------------------------------------------------------- #
# tools mistas
# --------------------------------------------------------------------------- #
def test_tools_mistas_callable_dict_nativo_e_canonico():
    def clima(cidade: str) -> str:
        """Clima atual."""
        return "sol"

    class Nat:  # objeto com contrato explícito
        def to_interactions(self):
            return {"type": "url_context"}

    api = FakeAPI(creates=[_interaction(steps=[_text_step("ok")])])
    _gi(api).create("x", tools=[clima, {"type": "google_search"}, Nat()], tool_choice="required")
    tools = api.create_calls[0]["tools"]
    assert tools[0]["type"] == "function" and tools[0]["name"] == "clima"
    assert tools[0]["parameters"]["properties"]["cidade"]["type"] == "string"
    assert tools[1] == {"type": "google_search"} and tools[2] == {"type": "url_context"}
    assert api.create_calls[0]["generation_config"]["tool_choice"] == "any"


def test_native_to_interactions_mapeia_nomes_e_opcoes():
    assert native_to_interactions("web_search") == {"type": "google_search"}
    assert native_to_interactions("web_fetch") == {"type": "url_context"}
    assert native_to_interactions("file_search", {"stores": "fileSearchStores/x", "top_k": 3, "lixo": 1}) == {
        "type": "file_search", "file_search_store_names": ["fileSearchStores/x"], "top_k": 3,
    }
    assert native_to_interactions("google_maps", {"lat": 1.0, "lng": 2.0}) == {
        "type": "google_maps", "latitude": 1.0, "longitude": 2.0,
    }
    from jangada_ai.errors import UnsupportedError
    with pytest.raises(UnsupportedError):
        native_to_interactions("image_generation")


def test_native_tools_canonicas_da_lib():
    nt = pytest.importorskip("jangada_ai.native_tools")
    api = FakeAPI(creates=[_interaction(steps=[_text_step("ok")])])
    _gi(api).create("x", tools=[
        nt.web_search(max_uses=3, blocked_domains=["x.com"]),
        nt.url_context(),
        nt.code_execution(),
        nt.file_search(["fileSearchStores/a"], top_k=2, filter='a="b"'),
        nt.google_maps(lat=-8.05, lng=-34.9, provider_overrides={"gemini": {"enable_widget": True}}),
        nt.native_tool("gemini", {"type": "retrieval", "x": 1}),
    ])
    assert api.create_calls[0]["tools"] == [
        {"type": "google_search"},
        {"type": "url_context"},
        {"type": "code_execution"},
        {"type": "file_search", "file_search_store_names": ["fileSearchStores/a"], "top_k": 2,
         "metadata_filter": 'a="b"'},
        {"type": "google_maps", "latitude": -8.05, "longitude": -34.9, "enable_widget": True},
        {"type": "retrieval", "x": 1},
    ]
    from jangada_ai.errors import UnsupportedError
    with pytest.raises(UnsupportedError):
        _gi(api).create("x", tools=[nt.native_tool("anthropic", {"type": "web_search_20250305"})])
    with pytest.raises(UnsupportedError):
        _gi(api).create("x", tools=[nt.image_generation()])


def test_tool_choice_nome_especifico():
    api = FakeAPI(creates=[_interaction(steps=[_text_step("ok")])])
    _gi(api).create("x", tool_choice="clima")
    assert api.create_calls[0]["generation_config"]["tool_choice"] == {
        "allowed_tools": {"mode": "any", "tools": ["clima"]}
    }


# --------------------------------------------------------------------------- #
# loop de function calling
# --------------------------------------------------------------------------- #
def _fc(id, name, args):
    return {"type": "function_call", "id": id, "name": name, "arguments": args}


def test_run_executa_funcoes_e_encadeia_previous_interaction_id():
    chamadas = []

    def somar(a: int, b: int) -> int:
        chamadas.append((a, b))
        return a + b

    def quebra() -> str:
        raise RuntimeError("boom")

    u = {"total_input_tokens": 10, "total_output_tokens": 2}
    api = FakeAPI(creates=[
        _interaction(id="i1", status="requires_action",
                     steps=[_fc("c1", "somar", {"a": 1, "b": 2}), _fc("c2", "quebra", {}), _fc("c3", "sumida", {})],
                     usage=u),
        _interaction(id="i2", steps=[_text_step("deu 3")], usage=u),
    ])
    r = _gi(api).run("some", tools=[somar, quebra], system="sys")
    assert r.text == "deu 3" and r.iterations == 1 and not r.stopped_by_limit
    assert chamadas == [(1, 2)]
    segundo = api.create_calls[1]
    assert segundo["previous_interaction_id"] == "i1" and "system_instruction" not in segundo
    res = {x["call_id"]: x for x in segundo["input"]}
    assert res["c1"]["result"] == [{"type": "text", "text": "3"}] and "is_error" not in res["c1"]
    assert res["c2"]["is_error"] is True and "boom" in res["c2"]["result"][0]["text"]
    assert res["c3"]["is_error"] is True
    assert [t["name"] for t in r.tool_trace] == ["somar", "quebra", "sumida"]
    assert r.usage_total == {"input_tokens": 20, "output_tokens": 4}
    assert r.cost_total is not None  # gemini-3.8-flash tem preço (ou 0.0 se ausente)


def test_run_para_no_limite_e_veto():
    def f() -> str:
        return "x"

    loop = _interaction(id="i", status="requires_action", steps=[_fc("c", "f", {})])
    api = FakeAPI(creates=[loop, dict(loop), dict(loop)])
    r = _gi(api).run("x", tools=[f], max_iterations=2, on_tool_call=lambda c: False)
    assert r.stopped_by_limit and r.iterations == 2
    assert all(t["is_error"] for t in r.tool_trace)


async def test_arun_tools_async_e_sync():
    async def dobro(n: int) -> int:
        return n * 2

    def triplo(n: int) -> int:
        return n * 3

    api = FakeAPI(creates=[
        _interaction(id="i1", status="requires_action", steps=[_fc("a", "dobro", {"n": 2}), _fc("b", "triplo", {"n": 2})]),
        _interaction(id="i2", steps=[_text_step("feito")]),
    ])
    r = await _gi(api).arun("x", tools=[dobro, triplo])
    assert r.text == "feito"
    outs = {x["call_id"]: x["result"][0]["text"] for x in api.create_calls[1]["input"]}
    assert outs == {"a": "4", "b": "6"}


def test_function_call_result_helper():
    c = InteractionFunctionCall(id="1", name="f", args={})
    assert c.result({"ok": True}) == {
        "type": "function_result", "name": "f", "call_id": "1", "result": [{"type": "text", "text": '{"ok": true}'}],
    }


# --------------------------------------------------------------------------- #
# background + wait (Deep Research)
# --------------------------------------------------------------------------- #
def test_deep_research_background_store_e_polling():
    api = FakeAPI(
        creates=[_interaction(id="dr", status="in_progress", model=None, agent="deep-research-preview-04-2026")],
        gets=[_interaction(id="dr", status="in_progress", model=None),
              _interaction(id="dr", status="completed", model=None, agent="deep-research-preview-04-2026",
                           steps=[_text_step("relatório")])],
    )
    vistos = []
    r = _gi(api).deep_research("pesquise", poll_interval=0, on_update=lambda x: vistos.append(x.status),
                               agent_config={"type": "deep-research", "visualization": "off"})
    body = api.create_calls[0]
    assert body["agent"] == "deep-research-preview-04-2026" and "model" not in body
    assert body["background"] is True and body["store"] is True
    assert body["agent_config"]["type"] == "deep-research"
    assert r.text == "relatório" and r.status == "completed" and r.cost is None
    assert vistos == ["in_progress", "completed"]


def test_wait_timeout():
    api = FakeAPI(gets=[_interaction(status="in_progress")] * 5)
    with pytest.raises(APITimeoutError):
        _gi(api).wait("int-1", poll_interval=0.01, timeout=0.0)


async def test_await_e_deep_research_async():
    api = FakeAPI(
        creates=[_interaction(id="dr", status="queued")],
        gets=[_interaction(id="dr", status="completed", steps=[_text_step("fim")])],
    )
    gi = _gi(api)
    r = await gi.adeep_research("x", poll_interval=0)
    assert r.text == "fim"
    assert gi.await_result is not None


def test_get_cancel_delete():
    api = FakeAPI(gets=[_interaction(id="z", status="failed", errors=[{"code": "x", "message": "falhou"}])])
    gi = _gi(api)
    r = gi.get("z")
    assert r.status == "failed" and r.errors[0]["message"] == "falhou"
    from jangada_ai.errors import ProviderError
    with pytest.raises(ProviderError):
        r.raise_for_status()
    assert gi.cancel("z").status == "cancelled" and api.cancelled == ["z"]
    gi.delete("z")
    assert api.deleted == ["z"]


# --------------------------------------------------------------------------- #
# stream
# --------------------------------------------------------------------------- #
_EVENTS = [
    {"event_type": "interaction.created", "interaction": {"id": "s1", "status": "in_progress"}, "event_id": "e1"},
    {"event_type": "step.start", "index": 0, "step": {"type": "model_output", "content": []}},
    {"event_type": "step.delta", "index": 0, "delta": {"type": "thought_summary", "content": {"type": "text", "text": "pensando"}}},
    {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "Olá "}},
    {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "mundo"}},
    {"event_type": "step.stop", "index": 0, "usage": {"total_input_tokens": 3, "total_output_tokens": 2}},
    {"event_type": "interaction.completed", "interaction": {
        "id": "s1", "status": "completed", "steps": [_text_step("Olá mundo")],
        "usage": {"total_input_tokens": 3, "total_output_tokens": 2}}},
]


def test_stream_eventos_normalizados():
    api = FakeAPI(stream=_EVENTS)
    evs = list(_gi(api).stream("oi"))
    assert api.create_calls[0]["stream"] is True
    assert [e.type for e in evs] == ["created", "step_start", "thought", "text", "text", "step_stop", "completed"]
    assert "".join(e.text for e in evs if e.type == "text") == "Olá mundo"
    final = evs[-1].result
    assert final.text == "Olá mundo" and final.usage == {"input_tokens": 3, "output_tokens": 2}


async def test_astream_e_resume():
    api = FakeAPI(stream=_EVENTS)
    gi = _gi(api)
    evs = [e async for e in gi.astream("oi")]
    assert evs[-1].type == "completed"
    evs2 = [e async for e in gi.aresume_stream("s1", last_event_id="e1")]
    assert evs2[-1].result.text == "Olá mundo"
    assert api.get_calls[-1] == ("s1", {"stream": True, "last_event_id": "e1"})


def test_stream_evento_de_erro_levanta():
    from jangada_ai.errors import LLMError
    api = FakeAPI(stream=[{"event_type": "error", "error": {"code": "500", "message": "caiu"}}])
    with pytest.raises(LLMError):
        list(_gi(api).stream("oi"))


# --------------------------------------------------------------------------- #
# erros e import preguiçoso
# --------------------------------------------------------------------------- #
def test_erros_classificados_sync_e_async():
    api = FakeAPI(creates=[_Erro(429, "quota")], gets=[_Erro(404, "não existe")])
    gi = _gi(api)
    with pytest.raises(RateLimitError):
        gi.create("x")
    with pytest.raises(NotFoundError):
        gi.get("nope")


async def test_erro_async_classificado():
    api = FakeAPI(creates=[_Erro(429)])
    with pytest.raises(RateLimitError):
        await _gi(api).acreate("x")


def test_compat_com_tipos_reais_do_sdk():
    it = pytest.importorskip("google.genai._gaos.types.interactions")
    real = it.Interaction.model_validate({
        "id": "r1", "status": "requires_action", "created": "2026-01-01T00:00:00Z", "updated": "2026-01-01T00:00:00Z",
        "steps": [{"type": "function_call", "id": "c1", "name": "f", "arguments": {"x": 1}}],
        "usage": {"total_input_tokens": 5, "total_output_tokens": 1, "total_thought_tokens": 2},
    })
    api = FakeAPI(creates=[real])
    r = _gi(api).create("x")
    assert r.requires_action and r.function_calls[0].args == {"x": 1}
    assert r.usage["output_tokens"] == 3 and r.usage["reasoning_tokens"] == 2
    assert r.steps[0]["type"] == "function_call"


def test_import_preguicoso():
    code = (
        "import sys, jangada_ai, jangada_ai.interactions; "
        "print(any(m == 'google.genai' or m.startswith('google.genai.') for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
