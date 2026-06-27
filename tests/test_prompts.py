"""Prompt registry (lib): pull/push/render, sem rede (mock do urlopen)."""
from __future__ import annotations

import json

import pytest

from jangada_ai import PromptVersion
from jangada_ai import prompts as mod


class _Resp:
    def __init__(self, payload):
        self._b = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self._b


def test_render_aplica_template():
    p = PromptVersion("x", 3, "Olá {{ nome }}!")
    assert p.render(nome="Ana") == "Olá Ana!"
    assert str(p) == "Olá {{ nome }}!"


def test_pull_sem_chave_levanta(monkeypatch):
    monkeypatch.delenv("JANGADA_OBSERVABILITY_API_KEY", raising=False)
    monkeypatch.delenv("JANGADA_OBSERVABILITY_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        PromptVersion.pull("qualquer")


def test_pull_resolve(monkeypatch):
    monkeypatch.setenv("JANGADA_OBSERVABILITY_API_KEY", "lobs_x")
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        return _Resp({"name": "saudacao", "version": 2, "template": "Oi {{ n }}", "tag": "production"})

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    p = PromptVersion.pull("saudacao", tag="production")
    assert p.version == 2 and p.render(n="Bia") == "Oi Bia"
    assert "/v1/prompts/saudacao/resolve?tag=production" in captured["url"]
    assert captured["method"] == "GET"


def test_use_injeta_prompt_na_observation():
    from jangada_ai.observability import _build_observation
    from jangada_ai.message import Completion

    comp = Completion(text="ok", model="m", provider="fake")
    p = PromptVersion("assistente-fiscal", 3, "...")
    # fora do with: sem prompt na observation
    obs0 = _build_observation(comp, latency_ms=1, capabilities=None, name=None)
    assert "promptName" not in obs0
    # dentro do with: registra name+version
    with p.use():
        obs = _build_observation(comp, latency_ms=1, capabilities=None, name=None)
    assert obs["promptName"] == "assistente-fiscal"
    assert obs["promptVersion"] == 3


def test_push_cria_versao(monkeypatch):
    monkeypatch.setenv("JANGADA_OBSERVABILITY_API_KEY", "lobs_x")
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["body"] = json.loads(req.data.decode())
        return _Resp({"id": "p1", "name": "saudacao", "version": 5, "tag": "production"})

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    p = PromptVersion.push("saudacao", "Oi {{ n }}", tag="production")
    assert p.version == 5
    assert captured["method"] == "POST"
    assert captured["url"].endswith("/v1/prompts/saudacao/versions")
    assert captured["body"] == {"template": "Oi {{ n }}", "tag": "production"}
