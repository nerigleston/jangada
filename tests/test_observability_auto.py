"""Testes da observabilidade automática: detecção, envio e agrupamento por lote."""
from __future__ import annotations

import threading
import time

import jangada_ai.observability as obs_mod
from jangada_ai import LLM, observability_session
from jangada_ai.message import Completion, ToolCall
from jangada_ai.observability import _build_observation, detect_capabilities


def _comp():
    return Completion(
        text="ok", model="gpt-4o-mini", provider="openai",
        usage={"input_tokens": 3, "output_tokens": 2}, cost=0.0001,
    )


class _CapReporter:
    """Reporter fake: captura os payloads em vez de enviar pela rede."""

    def __init__(self):
        self.sent = []

    def send(self, payload):
        self.sent.append(payload)


def _wait(pred, tries=80):
    for _ in range(tries):
        if pred():
            return
        time.sleep(0.01)


# ---- montagem da observation ----

def test_build_observation_normaliza_capabilities_e_deriva_tools():
    comp = Completion(
        text="", model="gpt-4o-mini", provider="openai",
        tool_calls=[ToolCall(id="c1", name="get_weather", args={})],
    )
    obs = _build_observation(comp, latency_ms=500, capabilities=["RAG", "rag", " MCP "], name="x")
    assert obs["capabilities"] == ["rag", "mcp", "tools"]  # dedupe + tools derivado
    assert obs["tools"][0]["name"] == "get_weather"
    assert obs["status"] == "OK"


def test_build_observation_status_incomplete_quando_truncado():
    # finish_reason "length" (resposta truncada) → status INCOMPLETE + finishReason.
    comp = Completion(
        text="resposta cortada", model="gpt-4o-mini", provider="openai",
        finish_reason="length",
    )
    obs = _build_observation(comp, latency_ms=10, capabilities=None, name=None)
    assert obs["status"] == "INCOMPLETE"
    assert obs["finishReason"] == "length"


def test_build_observation_finish_reason_normal_fica_ok():
    comp = Completion(
        text="ok", model="gpt-4o-mini", provider="openai", finish_reason="stop",
    )
    obs = _build_observation(comp, latency_ms=10, capabilities=None, name=None)
    assert obs["status"] == "OK"
    assert obs["finishReason"] == "stop"


def test_build_observation_envia_tokens_detalhados():
    # reasoning/cache/tools nativas vão no payload para o servidor recalcular o custo.
    comp = Completion(
        text="ok", model="gemini-2.5-pro", provider="gemini",
        usage={
            "input_tokens": 1000, "output_tokens": 800,
            "reasoning_tokens": 600, "cache_read_tokens": 400, "cache_write_tokens": 50,
            "server_tool_requests": {"google_search": 2, "ruim": "x", "zero": 0},
        },
        cost=0.01,
    )
    obs = _build_observation(comp, latency_ms=10, capabilities=None, name=None)
    assert obs["promptTokens"] == 1000
    assert obs["completionTokens"] == 800
    assert obs["reasoningTokens"] == 600
    assert obs["cacheReadTokens"] == 400
    assert obs["cacheWriteTokens"] == 50
    assert obs["serverToolRequests"] == {"google_search": 2}
    assert obs["costUsd"] == 0.01


def test_build_observation_omite_tokens_detalhados_ausentes():
    obs = _build_observation(_comp(), latency_ms=10, capabilities=None, name=None)
    for k in ("reasoningTokens", "cacheReadTokens", "cacheWriteTokens", "serverToolRequests"):
        assert k not in obs
    assert obs["promptTokens"] == 3 and obs["completionTokens"] == 2


def test_build_observation_expoe_origem_do_usage_estimado():
    comp = Completion(
        text="1 embedding(s), 768 dimensions",
        model="gemini-embedding-001",
        provider="gemini",
        usage={"input_tokens": 25, "source": "estimated", "estimated": True},
        cost=0.00000375,
    )
    obs = _build_observation(comp, latency_ms=10, capabilities=["embeddings"], name="embed")
    assert obs["promptTokens"] == 25
    assert obs["usageSource"] == "estimated"
    assert obs["usageEstimated"] is True


def test_feedback_sem_chave_retorna_false(monkeypatch):
    from jangada_ai import feedback

    monkeypatch.delenv("JANGADA_OBSERVABILITY_API_KEY", raising=False)
    monkeypatch.delenv("JANGADA_OBSERVABILITY_TOKEN", raising=False)
    # sem chave: no-op best-effort, não levanta e devolve False
    assert feedback("trace-123", 1, comment="ok") is False


def test_feedback_envia_payload_com_chave(monkeypatch):
    from jangada_ai import observability as obs

    monkeypatch.setenv("JANGADA_OBSERVABILITY_API_KEY", "lobs_x")
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b""

    def fake_urlopen(req, timeout=None):
        import json

        captured["url"] = req.full_url
        captured["key"] = req.headers.get("X-api-key")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setattr(obs.urllib.request, "urlopen", fake_urlopen)
    ok = obs.feedback("trace-abc", -1, name="thumbs", comment="errado")
    assert ok is True
    assert captured["url"].endswith("/v1/feedback")
    assert captured["key"] == "lobs_x"
    assert captured["body"] == {"traceId": "trace-abc", "name": "thumbs", "value": -1.0, "comment": "errado"}


def test_detect_capabilities_dos_argumentos():
    assert detect_capabilities(images=[1]) == ["vision"]
    assert detect_capabilities(files=[1]) == ["documents"]
    assert detect_capabilities(tools=[1]) == ["tools"]
    assert detect_capabilities(mcp_servers=["u"]) == ["mcp"]
    assert detect_capabilities(method="parse") == ["structured_output"]
    assert detect_capabilities() == []


# ---- modo automático via ambiente ----

def test_auto_observability_desligado_sem_env(monkeypatch):
    monkeypatch.delenv("JANGADA_OBSERVABILITY", raising=False)
    monkeypatch.delenv("JANGADA_OBSERVABILITY_API_KEY", raising=False)
    assert obs_mod.auto_observability() is None


def test_auto_observability_precisa_de_flag_e_token(monkeypatch):
    monkeypatch.setenv("JANGADA_OBSERVABILITY", "true")
    monkeypatch.delenv("JANGADA_OBSERVABILITY_API_KEY", raising=False)
    monkeypatch.delenv("JANGADA_OBSERVABILITY_TOKEN", raising=False)
    assert obs_mod.auto_observability() is None  # sem token -> off
    monkeypatch.setenv("JANGADA_OBSERVABILITY_API_KEY", "lobs_x")
    client = obs_mod.auto_observability()
    assert client is not None and client.api_key == "lobs_x"


def test_complete_dispara_auto_report(monkeypatch):
    rep = _CapReporter()
    monkeypatch.setattr(obs_mod, "auto_observability", lambda: rep)
    monkeypatch.setattr(obs_mod.sys, "argv", ["-c"], raising=False)  # força fallback p/ método

    llm = LLM("fake", "fake-model")  # FakeProvider vem do conftest (autouse)
    llm.complete("oi", tools=[lambda x: x])  # tools -> capability "tools"

    _wait(lambda: len(rep.sent) == 1)
    assert len(rep.sent) == 1
    obs = rep.sent[0]["observations"][0]
    assert "tools" in (obs.get("capabilities") or [])
    # sem session: cada chamada tem seu próprio trace id
    assert rep.sent[0]["trace"]["id"]
    # e o trace herda o nome do método (não fica "(sem nome)" no dashboard)
    assert rep.sent[0]["trace"]["name"] == "complete"


def test_session_agrupa_chamadas_no_mesmo_trace(monkeypatch):
    rep = _CapReporter()
    monkeypatch.setattr(obs_mod, "auto_observability", lambda: rep)

    llm = LLM("fake", "fake-model")
    with observability_session(name="lote-x", user_id="u1") as group_id:
        llm.complete("a")
        llm.complete("b")

    _wait(lambda: len(rep.sent) == 2)
    assert len(rep.sent) == 2
    # ambas usam o MESMO trace id (= id do lote) e carregam name/userId
    ids = {p["trace"]["id"] for p in rep.sent}
    assert ids == {group_id}
    assert rep.sent[0]["trace"]["name"] == "lote-x"
    assert rep.sent[0]["trace"]["userId"] == "u1"


def test_flush_espera_envio_em_voo(monkeypatch):
    # flush() deve segurar até o POST em background terminar — sem isso, o processo
    # encerraria e o último trace se perderia (thread daemon morta no meio).
    liberou = threading.Event()

    class _SlowReporter:
        def __init__(self):
            self.sent = []

        def send(self, payload):
            liberou.wait(2.0)  # simula um POST lento
            self.sent.append(payload)

    rep = _SlowReporter()
    monkeypatch.setattr(obs_mod, "auto_observability", lambda: rep)

    llm = LLM("fake", "fake-model")
    llm.complete("oi")
    # a thread está viva mas ainda não completou o envio
    assert rep.sent == []
    liberou.set()
    obs_mod.flush(timeout=2.0)
    assert len(rep.sent) == 1  # flush esperou o envio concluir


def test_flush_respeita_prazo_e_nao_trava(monkeypatch):
    # Se o envio nunca termina, flush desiste ao esgotar o prazo (não trava o exit).
    class _HangReporter:
        def send(self, payload):
            time.sleep(30)  # nunca conclui dentro do teste

    monkeypatch.setattr(obs_mod, "auto_observability", lambda: _HangReporter())
    llm = LLM("fake", "fake-model")
    llm.complete("oi")
    inicio = time.monotonic()
    obs_mod.flush(timeout=0.2)
    assert time.monotonic() - inicio < 1.0  # respeitou o prazo curto


def test_trace_nome_deriva_do_script(monkeypatch):
    # sem session, o trace herda o nome do script de entrada (ex.: 02_multi),
    # distinguindo scripts diferentes no dashboard em vez de virar tudo "complete".
    monkeypatch.setattr(obs_mod.sys, "argv", ["examples/02_multi.py"], raising=False)
    assert obs_mod._entry_script_name() == "02_multi"
    assert obs_mod._default_trace_name("complete") == "02_multi"


def test_trace_nome_recua_para_metodo_em_entrypoint_generico(monkeypatch):
    # REPL/-c/-m/runner genérico -> sem nome de script -> recua para o método.
    for argv0 in ("", "-c", "python3", "/usr/bin/pytest"):
        monkeypatch.setattr(obs_mod.sys, "argv", [argv0], raising=False)
        assert obs_mod._entry_script_name() is None
        assert obs_mod._default_trace_name("parse") == "parse"


def test_summarize_input_inclui_args_e_resultado_das_tools():
    # o input registrado deve provar de ONDE vieram os dados: args da tool call e
    # conteúdo do tool_result (não só marcadores "[tool_result]").
    from jangada_ai.client import _summarize_input
    from jangada_ai.message import Message, TextPart, ToolCallPart, ToolResultPart

    msgs = [
        Message("assistant", [
            TextPart("Vou consultar."),
            ToolCallPart(id="c1", name="consultar_estoque", args={"produto": "cabo HDMI"}),
        ]),
        Message("tool", [
            ToolResultPart(tool_call_id="c1", content='{"disponivel": 0, "previsao_dias": 12}'),
            ToolResultPart(tool_call_id="c2", content="falhou", is_error=True),
        ]),
    ]
    out = _summarize_input(msgs)
    assistant, tool = out[0]["content"], out[1]["content"]
    assert "consultar_estoque" in assistant and "cabo HDMI" in assistant  # args visíveis
    assert '"disponivel": 0' in tool and "previsao_dias" in tool          # retorno visível
    assert "[tool_result erro] falhou" in tool                            # erro sinalizado


def test_summarize_input_trunca_resultado_gigante():
    from jangada_ai.client import _TOOL_PART_MAX, _summarize_input
    from jangada_ai.message import Message, ToolResultPart

    grande = "x" * (_TOOL_PART_MAX + 5000)
    out = _summarize_input([Message("tool", [ToolResultPart(tool_call_id="c1", content=grande)])])
    conteudo = out[0]["content"]
    assert conteudo.endswith("…")                       # truncado
    assert len(conteudo) <= _TOOL_PART_MAX + len("[tool_result] ") + 1


def test_sem_env_nao_envia_nada(monkeypatch):
    monkeypatch.delenv("JANGADA_OBSERVABILITY", raising=False)
    monkeypatch.delenv("JANGADA_OBSERVABILITY_API_KEY", raising=False)
    llm = LLM("fake", "fake-model")
    # não deve levantar nem tentar enviar (auto_observability -> None)
    assert llm.complete("oi").text == "ok"


# ---- credenciais por escopo (multi-tenant) ----

class _KeyCapture:
    """Captura o que iria para a fila: (api_key, endpoint, payload) do reporter.

    Intercepta `_enqueue` (e não a fila) para não depender do estado global dos
    workers, que outros testes manipulam."""

    def __init__(self, monkeypatch):
        self.sent = []
        cap = self

        def enqueue(client, payload):
            cap.sent.append((client.api_key, client.endpoint, payload))
            return True

        monkeypatch.setattr(obs_mod, "_enqueue", enqueue)


def _sem_env(monkeypatch):
    for k in ("JANGADA_OBSERVABILITY", "JANGADA_OBSERVABILITY_API_KEY",
              "JANGADA_OBSERVABILITY_TOKEN", "JANGADA_OBSERVABILITY_ENDPOINT"):
        monkeypatch.delenv(k, raising=False)


def test_session_com_api_key_liga_sem_env(monkeypatch):
    _sem_env(monkeypatch)
    assert obs_mod.auto_observability() is None
    with observability_session(api_key="lobs_empresa_a"):
        rep = obs_mod.auto_observability()
        assert rep is not None and rep.api_key == "lobs_empresa_a"
        assert rep.endpoint == obs_mod.DEFAULT_ENDPOINT.rstrip("/")
    assert obs_mod.auto_observability() is None  # fora do with, volta ao ambiente


def test_session_api_key_vence_o_ambiente(monkeypatch):
    monkeypatch.setenv("JANGADA_OBSERVABILITY", "true")
    monkeypatch.setenv("JANGADA_OBSERVABILITY_API_KEY", "lobs_global")
    with observability_session(api_key="lobs_tenant", endpoint="https://obs.exemplo.com/"):
        rep = obs_mod.auto_observability()
        assert rep.api_key == "lobs_tenant"
        assert rep.endpoint == "https://obs.exemplo.com"
    assert obs_mod.auto_observability().api_key == "lobs_global"


def test_session_endpoint_inseguro_desliga(monkeypatch):
    _sem_env(monkeypatch)
    with observability_session(api_key="lobs_x", endpoint="http://obs.exemplo.com"):
        assert obs_mod.auto_observability() is None


def test_session_interna_herda_credenciais(monkeypatch):
    _sem_env(monkeypatch)
    with observability_session(api_key="lobs_a"):
        with observability_session(name="interno"):
            assert obs_mod.auto_observability().api_key == "lobs_a"
        with observability_session(api_key="lobs_b"):
            assert obs_mod.auto_observability().api_key == "lobs_b"
        assert obs_mod.auto_observability().api_key == "lobs_a"


def test_complete_envia_com_a_chave_de_cada_tenant(monkeypatch):
    _sem_env(monkeypatch)
    cap = _KeyCapture(monkeypatch)
    llm = LLM("fake", "fake-model")
    with observability_session(api_key="lobs_a", user_id="ana"):
        llm.complete("a")
    with observability_session(api_key="lobs_b", user_id="bia"):
        llm.complete("b")
    _wait(lambda: len(cap.sent) == 2)
    por_chave = {k: p["trace"]["userId"] for k, _, p in cap.sent}
    assert por_chave == {"lobs_a": "ana", "lobs_b": "bia"}


def test_acomplete_concorrente_nao_mistura_tenants(monkeypatch):
    import asyncio

    _sem_env(monkeypatch)
    cap = _KeyCapture(monkeypatch)
    llm = LLM("fake", "fake-model")

    async def tenant(key, user):
        with observability_session(api_key=key, user_id=user):
            await asyncio.sleep(0)
            await llm.acomplete(user)
            await asyncio.sleep(0)
            await llm.acomplete(user)

    async def main():
        await asyncio.gather(tenant("lobs_a", "ana"), tenant("lobs_b", "bia"))

    asyncio.run(main())
    _wait(lambda: len(cap.sent) == 4)
    assert len(cap.sent) == 4
    for key, _, payload in cap.sent:
        assert {"lobs_a": "ana", "lobs_b": "bia"}[key] == payload["trace"]["userId"]


def test_feedback_usa_chave_explicita_e_do_escopo(monkeypatch):
    _sem_env(monkeypatch)
    keys = []

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b""

    def fake_urlopen(req, timeout=None):
        keys.append((req.headers.get("X-api-key"), req.full_url))
        return _Resp()

    monkeypatch.setattr(obs_mod.urllib.request, "urlopen", fake_urlopen)
    assert obs_mod.feedback("t1", 1) is False  # sem chave nenhuma
    assert obs_mod.feedback("t1", 1, api_key="lobs_x", endpoint="https://o.exemplo.com") is True
    with observability_session(api_key="lobs_escopo"):
        assert obs_mod.feedback("t2", -1) is True
    assert keys == [
        ("lobs_x", "https://o.exemplo.com/v1/feedback"),
        ("lobs_escopo", obs_mod.DEFAULT_ENDPOINT.rstrip("/") + "/v1/feedback"),
    ]
