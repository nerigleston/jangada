"""Integração entre frentes da auditoria 2026-09-17: profile_model e classify(request=)."""
from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from jangada_ai import coerce_args
from jangada_ai.errors import BadRequestError, OutputValidationError, classify
from jangada_ai.providers.openai_compat import AzureOpenAIProvider


def test_profile_model_nao_vai_para_o_sdk_e_aplica_regras_do_modelo_base():
    p = AzureOpenAIProvider("meu-deploy", api_key="k", profile_model="gpt-5",
                            azure_endpoint="https://x.openai.azure.com")
    assert p.profile_model == "gpt-5"
    assert "profile_model" not in p.client_kwargs
    from jangada_ai.message import Message
    kw = p._kwargs([Message(role="user", content="oi")], {"temperature": 0.3, "max_tokens": 100})
    # gpt-5: sem temperature, max_tokens -> max_completion_tokens
    assert "temperature" not in kw
    assert kw.get("max_completion_tokens") == 100 and "max_tokens" not in kw


def test_sem_profile_model_deployment_nao_casa_regra():
    p = AzureOpenAIProvider("meu-deploy", api_key="k", azure_endpoint="https://x.openai.azure.com")
    from jangada_ai.message import Message
    kw = p._kwargs([Message(role="user", content="oi")], {"temperature": 0.3})
    assert kw["temperature"] == 0.3


class _M(BaseModel):
    x: int


def _verr() -> ValidationError:
    with pytest.raises(ValidationError) as ei:
        _M.model_validate({"x": "nao-int"})
    return ei.value


def test_classify_request_true_vira_bad_request():
    assert isinstance(classify(_verr(), "gemini", request=True), BadRequestError)
    assert isinstance(classify(_verr(), "gemini"), OutputValidationError)


def test_coerce_args_exportado():
    def f(m: _M) -> int:
        return m.x
    assert coerce_args(f, {"m": {"x": 2}})["m"] == _M(x=2)


# ---- observabilidade: erro final e started_at (client ↔ observability) ----
from jangada_ai import LLM
from jangada_ai.errors import RateLimitError
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register
import jangada_ai.client as _client


class _Falha(Provider):
    name = "falha"

    def _build_client(self):
        return None

    def _build_async_client(self):
        return None

    def complete(self, messages, **o):
        raise RateLimitError("limite", provider="falha")

    async def acomplete(self, messages, **o):
        raise RateLimitError("limite", provider="falha")

    def parse(self, *a, **o): ...
    async def aparse(self, *a, **o): ...
    def stream(self, *a, **o): yield ""
    async def astream(self, *a, **o):
        yield ""


@pytest.fixture
def capt(monkeypatch):
    register("falha", lambda: _Falha)
    ok, err = [], []
    monkeypatch.setattr(_client, "auto_report", lambda c, **kw: ok.append(kw))
    monkeypatch.setattr(_client, "auto_report_error", lambda e, **kw: err.append((e, kw)))
    return ok, err


def test_erro_final_reportado_uma_vez_apos_fallback(capt):
    ok, err = capt
    llm = LLM("falha", "m", max_retries=0).with_fallback(LLM("falha", "m2", max_retries=0))
    with pytest.raises(RateLimitError):
        llm.complete("oi")
    assert len(err) == 1
    e, kw = err[0]
    assert isinstance(e, RateLimitError) and kw["name"] == "complete"
    assert kw["started_at"] > 0 and kw["latency_ms"] >= 0


async def test_erro_final_reportado_async(capt):
    ok, err = capt
    with pytest.raises(RateLimitError):
        await LLM("falha", "m", max_retries=0).acomplete("oi")
    assert len(err) == 1 and err[0][1]["name"] == "acomplete"


def test_sucesso_passa_started_at(capt):
    ok, err = capt
    LLM("fake", "m").complete("oi")
    assert ok and ok[0]["started_at"] > 0 and not err


def test_interactions_sdk_antigo_erro_claro():
    from jangada_ai import GeminiInteractions
    from jangada_ai.errors import UnsupportedError
    gi = GeminiInteractions(api_key="k", model="gemini-3.8-flash")
    gi._provider._client = object()  # cliente sem .interactions (google-genai<2.3)
    with pytest.raises(UnsupportedError, match="2.3"):
        gi.create("oi")


def test_custo_inclui_taxa_de_server_tool_pelo_provider(monkeypatch):
    from jangada_ai import pricing
    from jangada_ai.message import Completion

    vistos = []
    real = pricing.compute_cost

    def espia(model, usage, *, provider=None):
        vistos.append(provider)
        return real(model, usage, provider=provider)

    monkeypatch.setattr(_client, "compute_cost", espia)
    comp = Completion(text="x", model="m", provider="anthropic", usage={"input_tokens": 1})
    LLM._finalize(comp)
    assert vistos == ["anthropic"]
