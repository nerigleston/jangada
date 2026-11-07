"""Preços: resolução correta nas sobreposições (específico vence o genérico)."""
from __future__ import annotations

import json
import threading
import warnings

import pytest

from tests.conftest import FakeProvider
from jangada_ai import LLM, pricing
from jangada_ai.providers.registry import register
from jangada_ai.pricing import (
    audio_price_for,
    compute_cost,
    export_prices,
    load_prices,
    price_for,
    refresh_prices,
    register_audio_price,
    register_price,
)


@pytest.mark.parametrize("model,esperado", [
    ("gpt-4o-mini", (0.15, 0.60)),          # NÃO pode pegar o preço do gpt-4o
    ("openai/gpt-oss-20b", (0.075, 0.30)),  # Groq (id qualificado por provedor)
    ("openai/gpt-oss-120b", (0.15, 0.60)),  # 120b não casa com a regra do 20b
    ("gpt-4o", (2.50, 10.00)),
    ("gpt-4.1", (2.00, 8.00)),
    ("gpt-4.1-mini", (0.40, 1.60)),
    ("gpt-4.1-nano", (0.10, 0.40)),
    ("gpt-5", (1.25, 10.00)),
    ("gpt-5.2", (1.75, 14.00)),             # específico vence gpt-5
    ("gpt-5.4", (2.50, 15.00)),             # específico vence gpt-5
    ("gpt-5.4-mini", (0.75, 4.50)),         # mini vence gpt-5.4
    ("gpt-5.5", (5.00, 30.00)),             # flagship vence gpt-5
    ("claude-opus-4-8", (5.00, 25.00)),     # Opus 4.8 (não o legado 15/75)
    ("claude-haiku-4-5", (1.00, 5.00)),
    ("claude-fable-5", (10.00, 50.00)),     # Fable 5 (não cai em claude-opus/sonnet/haiku)
    ("gemini-2.5-flash", (0.30, 2.50)),
    ("gemini-2.5-flash-lite", (0.10, 0.40)),  # -lite vence flash
    ("gemini-2.5-pro", (1.25, 10.00)),
    ("gemini-3.1-pro", (2.00, 12.00)),
    ("gemini-3.1-flash-lite", (0.25, 1.50)),  # corrigido (não é mais 0.10/0.40)
    ("gemini-3.5-flash", (1.50, 9.00)),
    ("text-embedding-3-small", (0.02, 0.0)),
    ("text-embedding-3-large", (0.13, 0.0)),
    ("gemini-embedding-001", (0.15, 0.0)),
    ("gemini-embedding-2", (0.20, 0.0)),  # específico vence gemini-embedding
])
def test_price_for(model, esperado):
    assert price_for(model) == esperado


def test_modelo_desconhecido_retorna_none():
    assert price_for("modelo-que-nao-existe-xyz") is None
    assert compute_cost("modelo-que-nao-existe-xyz", {"input_tokens": 10}) is None


def test_compute_cost():
    # gpt-4o-mini: 1M input + 1M output
    custo = compute_cost("gpt-4o-mini", {"input_tokens": 1_000_000, "output_tokens": 1_000_000})
    assert round(custo, 4) == round(0.15 + 0.60, 4)


def test_register_price_sobrescreve():
    register_price(r"meu-modelo", 1.0, 2.0)
    assert price_for("meu-modelo-x") == (1.0, 2.0)


# ---------- áudio (transcrição por minuto) ----------

@pytest.mark.parametrize("model,por_min", [
    ("whisper-1", 0.006),
    ("gpt-4o-transcribe", 0.006),
    ("gpt-4o-mini-transcribe", 0.003),          # específico vence o gpt-4o-transcribe
    ("whisper-large-v3", 0.111 / 60),
    ("whisper-large-v3-turbo", 0.04 / 60),       # turbo vence o whisper-large-v3 genérico
])
def test_audio_price_for(model, por_min):
    assert audio_price_for(model) == por_min


def test_audio_cost_por_minuto():
    # 90s de whisper-1 a $0.006/min = 1.5min * 0.006
    custo = compute_cost("whisper-1", {"audio_seconds": 90})
    assert round(custo, 6) == round(1.5 * 0.006, 6)


def test_audio_tem_prioridade_e_nao_dupla_conta():
    # gpt-4o-transcribe casa com a tabela de tokens (gpt-4o) E com a de áudio.
    # Com duração presente, deve cobrar por minuto e ignorar tokens (sem somar).
    custo = compute_cost(
        "gpt-4o-transcribe",
        {"audio_seconds": 60, "input_tokens": 1000, "output_tokens": 50},
    )
    assert round(custo, 6) == round(0.006, 6)


def test_audio_sem_preco_cai_para_tokens():
    # modelo multimodal (gemini) sem preço de áudio: usa tokens se houver.
    custo = compute_cost("gemini-2.5-flash", {"audio_seconds": 60, "input_tokens": 1_000_000})
    assert round(custo, 4) == round(0.30, 4)


def test_register_audio_price_sobrescreve():
    register_audio_price(r"meu-stt", 0.01)
    assert audio_price_for("meu-stt-x") == 0.01
    assert round(compute_cost("meu-stt-x", {"audio_seconds": 120}), 4) == round(0.02, 4)


# ---------- catálogo embutido vem do prices.json empacotado ----------

def test_prices_json_empacotado_carrega():
    # o fallback offline é o JSON empacotado, não mais hardcoded no .py.
    from importlib.resources import files
    raw = files("jangada_ai").joinpath("prices.json").read_text(encoding="utf-8")
    d = json.loads(raw)
    assert d["token"] and d["audio"]
    # alguns modelos representativos resolvem a partir do embutido:
    assert price_for("gpt-4o-mini") == (0.15, 0.60)
    assert price_for("claude-fable-5") == (10.0, 50.0)
    assert audio_price_for("whisper-1") == 0.006


# ---------- catálogo remoto (refresh/export/load) — opt-in, sem rede ----------

def test_export_roundtrip_preserva_precedencia():
    # exportar a tabela embutida e re-carregar reproduz as mesmas resoluções
    # (inclusive específico-vence-genérico, ex.: gpt-4o-mini vs gpt-4o).
    snap = export_prices()
    assert snap["version"] == 1
    assert load_prices(snap) == (len(snap["token"]) + len(snap["audio"])
                                 + len(snap.get("tool_fees", [])))
    assert price_for("gpt-4o-mini") == (0.15, 0.60)
    assert price_for("gpt-4o") == (2.50, 10.00)


def test_load_prices_sobrepoe_embutido():
    # o catálogo remoto vence a tabela embutida para o mesmo modelo.
    load_prices({"token": [{"pattern": r"gpt-4o-mini", "input": 0.99, "output": 1.99}]})
    assert price_for("gpt-4o-mini") == (0.99, 1.99)


def test_load_prices_ignora_malformado():
    n = load_prices({"token": [
        {"pattern": r"bom-modelo", "input": 1.0, "output": 2.0},
        {"pattern": r"sem-output", "input": 1.0},          # falta 'output'
        {"input": 1.0, "output": 2.0},                      # falta 'pattern'
    ]})
    assert n == 1
    assert price_for("bom-modelo-x") == (1.0, 2.0)


def test_load_prices_avisa_ordem_invertida():
    # catálogo FORA DE ORDEM: específico antes do genérico. Como o registro PREPENDE,
    # o genérico (que vem depois) fica na frente e OFUSCA o específico -> cobra errado.
    # load_prices deve AVISAR (senão a inversão passa silenciosa).
    saved = list(pricing._PRICES)
    try:
        with pytest.warns(UserWarning, match="ofuscada"):
            load_prices({"token": [
                {"pattern": r"zztest-4\.7-flash", "input": 1.0, "output": 2.0},  # específico
                {"pattern": r"zztest-4\.7", "input": 8.6, "output": 8.6},        # genérico
            ]})
        # e a resolução de fato inverteu: o genérico cobra no lugar do específico
        assert price_for("zztest-4.7-flash") == (8.6, 8.6)
    finally:
        pricing._PRICES[:] = saved


def test_load_prices_ordem_correta_nao_avisa():
    # genérico ANTES, específico DEPOIS: sem aviso, e o específico vence.
    saved = list(pricing._PRICES)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")   # qualquer UserWarning falha o teste
            load_prices({"token": [
                {"pattern": r"yytest-9", "input": 5.0, "output": 5.0},        # genérico
                {"pattern": r"yytest-9-turbo", "input": 1.0, "output": 2.0},  # específico
            ]})
        assert price_for("yytest-9-turbo") == (1.0, 2.0)
    finally:
        pricing._PRICES[:] = saved


def test_refresh_prices_le_arquivo_local_via_cache(tmp_path, monkeypatch):
    # sem rede: aponta o cache para um arquivo nosso e força o caminho de cache fresco.
    cache = tmp_path / "prices.json"
    cache.write_text(json.dumps({
        "token": [{"pattern": r"modelo-remoto", "input": 3.0, "output": 4.0}],
        "audio": [{"pattern": r"stt-remoto", "per_minute": 0.5}],
    }), encoding="utf-8")
    monkeypatch.setattr(pricing, "_cache_path", lambda: cache)
    assert refresh_prices() is True                         # usa cache fresco, sem tocar a rede
    assert price_for("modelo-remoto-x") == (3.0, 4.0)
    assert audio_price_for("stt-remoto-x") == 0.5


def test_refresh_prices_rede_falha_sem_cache_retorna_false(tmp_path, monkeypatch):
    monkeypatch.setattr(pricing, "_cache_path", lambda: tmp_path / "inexistente.json")

    def _boom(*a, **k):
        raise OSError("sem rede")

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", _boom)
    # nunca levanta; sem cache e sem rede, fica só no embutido.
    assert refresh_prices(url="http://exemplo.invalido/prices.json", force=True) is False


# ---------- auto-refresh embutido (compute_cost dispara em background, 1x) -------

def _esperar(cond, timeout=2.0):
    import time as _t
    fim = _t.monotonic() + timeout
    while _t.monotonic() < fim:
        if cond():
            return True
        _t.sleep(0.01)
    return cond()


def test_compute_cost_dispara_auto_refresh_uma_vez(monkeypatch, tmp_path):
    # re-habilita o auto-refresh (o conftest desliga por padrão) e troca o
    # refresh_prices real por um recorder — sem rede. Sem cache em disco, então
    # a busca remota precisa disparar.
    monkeypatch.delenv("JANGADA_NO_PRICE_REFRESH", raising=False)
    monkeypatch.setattr(pricing, "_auto_refresh_started", False, raising=False)
    monkeypatch.setattr(pricing, "_cache_path", lambda: tmp_path / "inexistente.json")
    chamadas = []
    monkeypatch.setattr(pricing, "refresh_prices", lambda *a, **k: chamadas.append(1))

    compute_cost("gpt-4o-mini", {"input_tokens": 10})
    assert _esperar(lambda: len(chamadas) == 1)         # rodou em background, 1x

    compute_cost("gpt-4o-mini", {"input_tokens": 10})   # 2ª vez: guard impede
    compute_cost("gpt-4o", {"input_tokens": 10})
    import time as _t
    _t.sleep(0.05)
    assert len(chamadas) == 1


def test_auto_refresh_desligado_por_env(monkeypatch):
    monkeypatch.setenv("JANGADA_NO_PRICE_REFRESH", "1")
    monkeypatch.setattr(pricing, "_auto_refresh_started", False, raising=False)
    chamadas = []
    monkeypatch.setattr(pricing, "refresh_prices", lambda *a, **k: chamadas.append(1))

    compute_cost("gpt-4o-mini", {"input_tokens": 10})
    import time as _t
    _t.sleep(0.05)
    assert chamadas == []                               # env desliga o auto-refresh


# ---------- 1ª chamada do processo: cache em disco aplicado ANTES do cálculo ------

_MODELO_SO_NO_CACHE = "zzcache-modelo-novo-1"


@pytest.fixture
def _tabelas_restauradas():
    saved = (list(pricing._PRICES), list(pricing._AUDIO_PRICES), list(pricing._TOOL_FEES))
    yield
    pricing._PRICES, pricing._AUDIO_PRICES, pricing._TOOL_FEES = (
        list(saved[0]), list(saved[1]), list(saved[2]),
    )


def _cache_com_modelo_novo(tmp_path, monkeypatch, *, idade_s: float = 0.0):
    import os as _os
    import time as _t

    cache = tmp_path / "prices.json"
    cache.write_text(json.dumps({
        "token": [{"pattern": r"zzcache-modelo-novo", "input": 2.0, "output": 8.0}],
    }), encoding="utf-8")
    if idade_s:
        velho = _t.time() - idade_s
        _os.utime(cache, (velho, velho))
    monkeypatch.setattr(pricing, "_cache_path", lambda: cache)
    monkeypatch.delenv("JANGADA_NO_PRICE_REFRESH", raising=False)
    monkeypatch.setattr(pricing, "_auto_refresh_started", False, raising=False)
    return cache


def test_primeira_chamada_usa_cache_vencido_na_hora(tmp_path, monkeypatch, _tabelas_restauradas):
    # cache de 3 dias (vencido): entra SÍNCRONO no 1º cálculo; a rede vai em background.
    _cache_com_modelo_novo(tmp_path, monkeypatch, idade_s=3 * 86400)
    rede = threading.Event()
    chamadas = []

    def _refresh_lento(*a, **k):
        rede.wait(2.0)  # simula rede lenta: o 1º custo NÃO pode depender dela
        chamadas.append(1)

    monkeypatch.setattr(pricing, "refresh_prices", _refresh_lento)
    assert price_for(_MODELO_SO_NO_CACHE) is None  # fora da tabela embutida
    custo = compute_cost(_MODELO_SO_NO_CACHE, {"input_tokens": 1_000_000, "output_tokens": 0})
    assert custo == pytest.approx(2.0)
    rede.set()
    assert _esperar(lambda: chamadas == [1])  # cache vencido: refresh remoto disparou


def test_primeira_chamada_cache_fresco_nao_vai_a_rede(tmp_path, monkeypatch, _tabelas_restauradas):
    _cache_com_modelo_novo(tmp_path, monkeypatch)
    chamadas = []
    monkeypatch.setattr(pricing, "refresh_prices", lambda *a, **k: chamadas.append(1))
    custo = compute_cost(_MODELO_SO_NO_CACHE, {"input_tokens": 0, "output_tokens": 1_000_000})
    assert custo == pytest.approx(8.0)
    import time as _t
    _t.sleep(0.05)
    assert chamadas == []  # cache dentro do TTL: nada de rede


def test_cache_corrompido_cai_para_a_rede(tmp_path, monkeypatch, _tabelas_restauradas):
    cache = _cache_com_modelo_novo(tmp_path, monkeypatch)
    cache.write_text("{nao é json", encoding="utf-8")
    chamadas = []
    monkeypatch.setattr(pricing, "refresh_prices", lambda *a, **k: chamadas.append(1))
    assert compute_cost(_MODELO_SO_NO_CACHE, {"input_tokens": 10}) is None
    assert _esperar(lambda: chamadas == [1])


def test_env_desliga_tambem_o_cache_local(tmp_path, monkeypatch, _tabelas_restauradas):
    _cache_com_modelo_novo(tmp_path, monkeypatch)
    monkeypatch.setenv("JANGADA_NO_PRICE_REFRESH", "1")
    monkeypatch.setattr(pricing, "refresh_prices", lambda *a, **k: None)
    assert compute_cost(_MODELO_SO_NO_CACHE, {"input_tokens": 1_000_000}) is None


def test_threads_concorrentes_na_1a_chamada_veem_o_cache(tmp_path, monkeypatch, _tabelas_restauradas):
    _cache_com_modelo_novo(tmp_path, monkeypatch)
    monkeypatch.setattr(pricing, "refresh_prices", lambda *a, **k: None)
    real = pricing._carregar_cache_local

    def _lento(*a, **k):
        import time as _t
        _t.sleep(0.05)  # alarga a janela da corrida
        return real(*a, **k)

    monkeypatch.setattr(pricing, "_carregar_cache_local", _lento)
    custos = []
    ts = [
        threading.Thread(target=lambda: custos.append(
            compute_cost(_MODELO_SO_NO_CACHE, {"input_tokens": 1_000_000})))
        for _ in range(8)
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert custos == [pytest.approx(2.0)] * 8


class _UsageProvider(FakeProvider):
    name = "fake-usage"

    def _echo(self, messages):
        c = super()._echo(messages)
        c.usage = {"input_tokens": 1_000_000, "output_tokens": 0}
        return c


def test_complete_sync_1a_chamada_tem_custo_do_cache(tmp_path, monkeypatch, _tabelas_restauradas):
    register("fake-usage", lambda: _UsageProvider)
    _cache_com_modelo_novo(tmp_path, monkeypatch, idade_s=3 * 86400)
    monkeypatch.setattr(pricing, "refresh_prices", lambda *a, **k: None)
    r = LLM("fake-usage", _MODELO_SO_NO_CACHE).complete("oi")
    assert r.cost == pytest.approx(2.0)


async def test_acomplete_1a_chamada_tem_custo_do_cache(tmp_path, monkeypatch, _tabelas_restauradas):
    register("fake-usage", lambda: _UsageProvider)
    _cache_com_modelo_novo(tmp_path, monkeypatch, idade_s=3 * 86400)
    monkeypatch.setattr(pricing, "refresh_prices", lambda *a, **k: None)
    r = await LLM("fake-usage", _MODELO_SO_NO_CACHE).acomplete("oi")
    assert r.cost == pytest.approx(2.0)
