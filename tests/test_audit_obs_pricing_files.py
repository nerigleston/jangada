"""Regressões da auditoria 2026-09-17: pricing (casamento/cache/refresh),
observability (fila, https, erro) e files (encoding, tsv, pdf, magic bytes)."""
from __future__ import annotations

import io
import json
import math
import threading
import time

import pytest

import jangada_ai.observability as obs
from jangada_ai import pricing
from jangada_ai.files import Document, DocumentError, _rows_to_markdown, to_part, to_parts
from jangada_ai.message import Completion, ImagePart, TextPart
from jangada_ai.pricing import compute_cost, load_prices, price_for, refresh_prices


# =============================== pricing ===============================

@pytest.mark.parametrize("model,esperado", [
    # Opus 4 / 4.1 legados custam 15/75 — antes caíam no genérico 5/25
    ("claude-opus-4-20250514", (15.0, 75.0)),
    ("claude-opus-4", (15.0, 75.0)),
    ("anthropic.claude-opus-4-20250514-v1:0", (15.0, 75.0)),
    ("claude-opus-4-1-20250805", (15.0, 75.0)),
    ("anthropic/claude-opus-4.1", (15.0, 75.0)),
    ("claude-opus-4-5", (5.0, 25.0)),
    ("claude-opus-4-8", (5.0, 25.0)),
    ("claude-opus-5", (5.0, 25.0)),
    ("claude-3-5-haiku-20241022", (0.8, 4.0)),
    # variantes não herdam o preço da regra genérica
    ("gpt-5-pro", (15.0, 120.0)),
    ("gpt-5.1", (1.25, 10.0)),
    ("o3-mini", (1.1, 4.4)),
    ("o3-pro", (20.0, 80.0)),
    ("gemini-3.8-flash", (0.75, 3.75)),
    ("gemini-3.6-flash", (0.75, 3.75)),
    ("gemini-2.5-flash-preview-tts", (0.5, 10.0)),
    ("deepseek-flash", (0.3, 1.2)),
    # case-insensitive (ids do Together/HF)
    ("meta-llama/Llama-3.3-70B-Instruct-Turbo", (0.59, 0.79)),
])
def test_precos_das_variantes(model, esperado):
    assert price_for(model) == esperado


@pytest.mark.parametrize("model", [
    "gpt-5.7",               # versão sem regra: None (honesto), não o preço do gpt-5
    "grok-4-fast",           # marcado como sem preço confirmado
    "gemini-2.5-flash-image",  # cobrado por imagem, não por token
    "o1-mini",
    "foo3",                  # 'o3' não casa no meio de outra palavra
    "glm-4.5v",
])
def test_variantes_sem_preco_confirmado_devolvem_none(model):
    assert price_for(model) is None
    assert compute_cost(model, {"input_tokens": 100, "output_tokens": 100}) is None


def test_sufixos_de_data_e_versao_seguem_casando():
    assert price_for("gpt-4o-2024-08-06") == (2.5, 10.0)
    assert price_for("o4-mini-2025-04-16") == (1.1, 4.4)
    assert price_for("us.amazon.nova-lite-v1:0") == (0.06, 0.24)


def test_compute_cost_precifica_cache_da_anthropic():
    # sonnet-5: 2/10; hit 0.1× (0.2), write 1.25× (2.5)
    usage = {"input_tokens": 1_000_000, "output_tokens": 0,
             "cache_read_tokens": 500_000, "cache_write_tokens": 100_000}
    esperado = (400_000 * 2.0 + 500_000 * 0.2 + 100_000 * 2.5) / 1e6
    assert compute_cost("claude-sonnet-5", usage) == pytest.approx(esperado)


def test_compute_cost_usa_cache_read_explicito_da_regra():
    # gpt-4o tem cached input 1.25 (0.5×) no catálogo
    usage = {"input_tokens": 1_000_000, "cache_read_tokens": 1_000_000, "output_tokens": 0}
    assert compute_cost("gpt-4o", usage) == pytest.approx(1.25)


def test_reasoning_tokens_nao_cobrados_em_dobro():
    base = {"input_tokens": 0, "output_tokens": 1_000_000}
    com = {**base, "reasoning_tokens": 800_000}
    assert compute_cost("gpt-5", base) == compute_cost("gpt-5", com) == pytest.approx(10.0)


def test_familia_desconhecida_nao_ganha_desconto_de_cache():
    usage = {"input_tokens": 1_000_000, "cache_read_tokens": 1_000_000, "output_tokens": 0}
    assert compute_cost("mistral-large", usage) == pytest.approx(0.5)


def test_cache_maior_que_input_nunca_fica_negativo():
    usage = {"input_tokens": 10, "cache_read_tokens": 999, "cache_write_tokens": 999, "output_tokens": 0}
    assert compute_cost("claude-sonnet-5", usage) >= 0


def test_faixa_acima_de_200k():
    abaixo = compute_cost("gemini-2.5-pro", {"input_tokens": 200_000, "output_tokens": 0})
    acima = compute_cost("gemini-2.5-pro", {"input_tokens": 300_000, "output_tokens": 1_000})
    assert abaixo == pytest.approx(200_000 * 1.25 / 1e6)
    assert acima == pytest.approx((300_000 * 2.5 + 1_000 * 15.0) / 1e6)


def test_hit_de_cache_da_lib_com_usage_zero_nao_quebra():
    assert compute_cost("gpt-4o", {"input_tokens": 0, "output_tokens": 0}) is None


def _salvar():
    return list(pricing._PRICES), list(pricing._AUDIO_PRICES)


def _restaurar(s):
    pricing._PRICES, pricing._AUDIO_PRICES = s


def test_load_prices_rejeita_valores_invalidos():
    s = _salvar()
    try:
        n = load_prices({"token": [
            {"pattern": "neg-x", "input": -1, "output": 1},
            {"pattern": "nan-x", "input": float("nan"), "output": 1},
            {"pattern": "inf-x", "input": 1, "output": math.inf},
            {"pattern": "(a+)+$", "input": 1, "output": 1},       # ReDoS
            {"pattern": "x" * 500, "input": 1, "output": 1},       # longo demais
            {"pattern": "bom-x", "input": 1, "output": 2},
        ]})
        assert n == 1
        assert price_for("bom-x") == (1.0, 2.0)
        assert price_for("neg-x") is None
    finally:
        _restaurar(s)


def test_load_prices_aceita_lista_ou_lixo_sem_levantar():
    assert load_prices([1, 2, 3]) == 0  # type: ignore[arg-type]
    assert load_prices({"token": "nada"}) == 0


def test_refresh_repetido_substitui_regras_remotas(tmp_path, monkeypatch):
    s = _salvar()
    try:
        cache = tmp_path / "prices.json"
        cache.write_text(json.dumps({"token": [{"pattern": "remoto-zz", "input": 3, "output": 4}]}))
        monkeypatch.setattr(pricing, "_cache_path", lambda: cache)
        antes = len(pricing._PRICES)
        assert refresh_prices() is True
        assert refresh_prices() is True
        assert refresh_prices() is True
        assert len(pricing._PRICES) == antes + 1  # não acumula a cada refresh
        assert price_for("remoto-zz") == (3.0, 4.0)
        # register_price do usuário continua vencendo o remoto
        pricing.register_price("remoto-zz", 9.0, 9.0)
        assert refresh_prices() is True
        assert price_for("remoto-zz") == (9.0, 9.0)
    finally:
        _restaurar(s)


def test_refresh_recusa_url_insegura_sem_rede(tmp_path, monkeypatch):
    monkeypatch.setattr(pricing, "_cache_path", lambda: tmp_path / "nada.json")
    import urllib.request

    chamadas = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: chamadas.append(a))
    assert refresh_prices(url="file:///etc/passwd", force=True) is False
    assert refresh_prices(url="http://evil.example/prices.json", force=True) is False
    assert chamadas == []


def test_refresh_cache_corrompido_nao_levanta(tmp_path, monkeypatch):
    cache = tmp_path / "prices.json"
    cache.write_text("[1, 2, 3]")
    monkeypatch.setattr(pricing, "_cache_path", lambda: cache)
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    assert refresh_prices() is False


def test_export_roundtrip_preserva_padroes_originais_e_extras():
    snap = pricing.export_prices()
    pats = {t["pattern"] for t in snap["token"]}
    assert "gpt-4o-mini" in pats  # sem as fronteiras implícitas
    gpt4o = next(t for t in snap["token"] if t["pattern"] == "gpt-4o")
    assert gpt4o["cache_read"] == 1.25
    img = next(t for t in snap["token"] if t["pattern"] == r"gemini-2\.5-flash-image")
    assert img["input"] is None


def test_catalogo_embutido_bate_com_a_lp():
    """O embutido é snapshot do canônico da LP (quando o workspace estiver presente)."""
    from pathlib import Path

    lp = Path(__file__).resolve().parents[2] / "lp" / "public" / "prices.json"
    if not lp.exists():
        pytest.skip("workspace sem a LP")
    from importlib.resources import files

    emb = json.loads(files("jangada_ai").joinpath("prices.json").read_text(encoding="utf-8"))
    assert json.loads(lp.read_text(encoding="utf-8"))["token"] == emb["token"]


# ============================ observability ============================

class _Rep:
    def __init__(self):
        self.sent = []

    def send(self, payload):
        self.sent.append(payload)


def _comp(**kw):
    base = dict(text="ok", model="gpt-4o-mini", provider="openai",
                usage={"input_tokens": 3, "output_tokens": 2}, cost=0.0001)
    base.update(kw)
    return Completion(**base)


def test_endpoint_http_remoto_desliga(monkeypatch):
    monkeypatch.setenv("JANGADA_OBSERVABILITY", "true")
    monkeypatch.setenv("JANGADA_OBSERVABILITY_API_KEY", "k")
    monkeypatch.setenv("JANGADA_OBSERVABILITY_ENDPOINT", "http://api.exemplo.com")
    assert obs.auto_observability() is None
    monkeypatch.setenv("JANGADA_OBSERVABILITY_ENDPOINT", "file:///tmp/x")
    assert obs.auto_observability() is None
    monkeypatch.setenv("JANGADA_OBSERVABILITY_ENDPOINT", "http://localhost:3000")
    assert obs.auto_observability() is not None
    monkeypatch.setenv("JANGADA_OBSERVABILITY_ENDPOINT", "https://api.exemplo.com/")
    assert obs.auto_observability().endpoint == "https://api.exemplo.com"


def test_feedback_recusa_endpoint_inseguro(monkeypatch):
    monkeypatch.setenv("JANGADA_OBSERVABILITY_API_KEY", "k")
    monkeypatch.setenv("JANGADA_OBSERVABILITY_ENDPOINT", "http://api.exemplo.com")
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: pytest.fail("não deveria enviar"))
    assert obs.feedback("t1", 1) is False


def test_output_grande_e_truncado():
    o = obs._build_observation(_comp(text="x" * 50_000), 10, None, "complete")
    assert len(o["output"]) < 21_000 and o["output"].endswith("(truncado)")


def test_started_at_real_e_cache_vira_capability():
    t0 = time.time() - 3
    comp = _comp(cost=0.0)
    comp.cached = True
    o = obs._build_observation(comp, 5, None, "complete", started_at=t0)
    assert abs(obs.datetime.fromisoformat(o["startedAt"]).timestamp() - t0) < 0.01
    assert "cache" in o["capabilities"]
    assert o["costUsd"] == 0.0


def test_auto_report_error_envia_status_error(monkeypatch):
    rep = _Rep()
    monkeypatch.setattr(obs, "auto_observability", lambda: rep)
    obs.auto_report_error(RuntimeError("boom"), provider="openai", model="gpt-4o",
                          latency_ms=12, name="complete", input="oi", capabilities=["Tools"])
    obs.flush(timeout=2.0)
    assert len(rep.sent) == 1
    o = rep.sent[0]["observations"][0]
    assert o["status"] == "ERROR"
    assert o["error"] == "RuntimeError: boom"
    assert o["model"] == "gpt-4o" and o["capabilities"] == ["tools"]
    assert rep.sent[0]["trace"]["id"]


def test_auto_report_error_desligado_nao_faz_nada(monkeypatch):
    monkeypatch.setattr(obs, "auto_observability", lambda: None)
    obs.auto_report_error("x")  # não levanta


def test_fila_cheia_descarta_sem_bloquear(monkeypatch):
    libera = threading.Event()

    class _Lento:
        def __init__(self):
            self.n = 0

        def send(self, payload):
            libera.wait(5)
            self.n += 1

    rep = _Lento()
    monkeypatch.setattr(obs, "auto_observability", lambda: rep)
    monkeypatch.setattr(obs, "_queue", obs.queue.Queue(maxsize=3))
    antes = obs.dropped_count()
    inicio = time.monotonic()
    for _ in range(50):
        obs.auto_report(_comp(), latency_ms=1, name="complete")
    assert time.monotonic() - inicio < 1.0  # nunca bloqueia a chamada
    assert obs.dropped_count() > antes
    assert obs._workers <= obs.MAX_WORKERS
    libera.set()
    obs.flush(timeout=3.0)
    assert obs._pending == 0


def test_falha_de_envio_vai_para_log_debug(monkeypatch, caplog):
    class _Quebra:
        def send(self, payload):
            raise ConnectionError("fora do ar")

    monkeypatch.setattr(obs, "auto_observability", lambda: _Quebra())
    with caplog.at_level("DEBUG", logger="jangada_ai"):
        obs.auto_report(_comp(), latency_ms=1, name="complete")
        obs.flush(timeout=2.0)
    assert any("falha ao enviar trace" in r.getMessage() for r in caplog.records)


# ================================ files ================================

def test_csv_cp1252_nao_vira_caractere_de_substituicao():
    data = "nome;cidade\nJoão;São Paulo\n".encode("cp1252")
    part = to_part(Document(data, name="d.csv"))
    assert "João" in part.text and "São Paulo" in part.text and "�" not in part.text


def test_txt_latin1_decodificado():
    part = to_part(Document("ação".encode("latin-1"), name="a.txt"))
    assert "ação" in part.text


def test_tsv_usa_extractor_e_respeita_max_rows():
    data = b"a\tb\n" + b"".join(f"{i}\t{i}\n".encode() for i in range(10))
    part = to_part(Document(data, name="t.tsv", max_rows=3))
    assert "| a | b |" in part.text and "truncado em 3 linhas" in part.text


def test_rows_to_markdown_para_de_consumir_no_limite():
    consumidas = []

    def gen():
        for i in range(1_000_000):
            consumidas.append(i)
            yield [str(i)]

    _rows_to_markdown(gen(), max_rows=5)
    assert len(consumidas) <= 7


def test_pipe_e_quebra_de_linha_escapados():
    md = _rows_to_markdown([["h|1", "h2"], ["a|b", "linha1\nlinha2"]])
    assert "h\\|1" in md and "a\\|b" in md and "linha1 linha2" in md


def test_xlsx_formula_sem_valor_em_cache():
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["a", "b", "soma"])
    ws.append([1, 2, "=A2+B2"])
    buf = io.BytesIO()
    wb.save(buf)  # openpyxl não calcula: sem valor em cache
    part = to_part(Document(buf.getvalue(), name="p.xlsx"))
    assert "[fórmula sem valor calculado: =A2+B2]" in part.text


def test_magic_bytes_sem_nome(xlsx_bytes, docx_bytes):
    assert isinstance(to_part(Document(xlsx_bytes)), TextPart)
    assert "Aba" in to_part(Document(xlsx_bytes)).text
    assert isinstance(to_part(Document(docx_bytes)), TextPart)
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 20
    part = to_part(Document(png))
    assert isinstance(part, ImagePart) and part.mime_type == "image/png"
    jpg = b"\xff\xd8\xff\xe0" + b"0" * 20
    assert to_part(Document(jpg, mode="vision")).mime_type == "image/jpeg"


def test_pdf_criptografado_com_senha_vira_document_error():
    pypdf = pytest.importorskip("pypdf")
    w = pypdf.PdfWriter()
    w.add_blank_page(100, 100)
    w.encrypt(user_password="segredo", owner_password="dono")
    buf = io.BytesIO()
    w.write(buf)
    with pytest.raises(DocumentError, match="senha"):
        to_part(Document(buf.getvalue(), name="x.pdf"))


def test_pdf_corrompido_vira_document_error():
    with pytest.raises(DocumentError):
        to_part(Document(b"%PDF-1.4 lixo", name="x.pdf"))


def test_pdf_em_vision_nunca_vira_imagepart_de_pdf(pdf_bytes, monkeypatch):
    import builtins

    real = builtins.__import__

    def sem_renderizador(name, *a, **k):
        if name in ("pypdfium2", "fitz"):
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", sem_renderizador)
    with pytest.raises(DocumentError, match="pypdfium2"):
        to_parts(Document(pdf_bytes, name="scan.pdf", mode="vision"))
    with pytest.raises(DocumentError, match="pypdfium2"):
        to_parts(Document(pdf_bytes, mode="vision", mime_type="application/pdf"))


def test_pdf_em_vision_renderiza_paginas_quando_ha_renderizador(pdf_bytes):
    pytest.importorskip("pypdfium2")
    parts = to_parts(Document(pdf_bytes, name="scan.pdf", mode="vision"))
    assert parts and all(p.mime_type == "image/png" for p in parts)


def test_mensagem_de_pdf_escaneado_aponta_renderizador(pdf_bytes):
    with pytest.raises(DocumentError, match="pypdfium2"):
        to_part(Document(pdf_bytes, name="scan.pdf"))
