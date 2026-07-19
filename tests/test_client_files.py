"""Integração: o parâmetro files= no LLM monta a mensagem com os parts certos."""
from __future__ import annotations

import pytest

from jangada_ai import LLM, Document
from jangada_ai.message import Image, ImagePart, TextPart

from .conftest import CSV_BYTES


def _llm():
    return LLM("fake", "fake-1")


def test_max_tokens_default_alto_e_configuravel():
    assert LLM("fake", "fake-1").params["max_tokens"] == 8192
    assert LLM("fake", "fake-1", max_tokens=16384).params["max_tokens"] == 16384


def test_complete_anexa_arquivo_como_textpart():
    comp = _llm().complete("Resuma:", files=[Document(CSV_BYTES, name="d.csv")])
    parts = comp.raw  # FakeProvider devolve o content da última mensagem
    assert isinstance(parts, list)
    assert isinstance(parts[0], TextPart) and parts[0].text == "Resuma:"
    assert any(isinstance(p, TextPart) and "d.csv" in p.text for p in parts[1:])


def test_sem_files_mantem_content_string():
    comp = _llm().complete("Oi")
    assert comp.raw == "Oi"


def test_files_e_images_coexistem(xlsx_bytes):
    comp = _llm().complete(
        "Analise",
        files=[Document(xlsx_bytes, name="r.xlsx")],
        images=[Image.from_bytes(b"x", "image/png")],
    )
    parts = comp.raw
    assert any(isinstance(p, TextPart) and "Aba: Vendas" in p.text for p in parts)
    assert any(isinstance(p, ImagePart) for p in parts)


def test_template_renderiza_com_files():
    comp = _llm().complete("Olá {{nome}}", nome="Ana", files=[Document(CSV_BYTES, name="d.csv")])
    assert comp.raw[0].text == "Olá Ana"


@pytest.mark.asyncio
async def test_acomplete_anexa_arquivo():
    comp = await _llm().acomplete("X", files=[Document(CSV_BYTES, name="d.csv")])
    assert any(isinstance(p, TextPart) and "d.csv" in p.text for p in comp.raw)


def test_images_rotuladas_intercala_label_e_imagem():
    # (rótulo, imagem) -> TextPart(rótulo) seguido da ImagePart, na ordem dada
    a = Image.from_bytes(b"a", "image/png")
    b = Image.from_bytes(b"b", "image/png")
    comp = _llm().complete("Compare:", images=[("frente", a), ("verso", b)])
    parts = comp.raw
    kinds = [(type(p).__name__, getattr(p, "text", None)) for p in parts]
    assert kinds == [
        ("TextPart", "Compare:"),
        ("TextPart", "frente"), ("ImagePart", None),
        ("TextPart", "verso"), ("ImagePart", None),
    ]


def test_images_mistura_rotulada_e_simples():
    a = Image.from_bytes(b"a", "image/png")
    comp = _llm().complete("X", images=[("rot", a), Image.from_bytes(b"b", "image/png")])
    parts = comp.raw
    assert isinstance(parts[1], TextPart) and parts[1].text == "rot"
    assert isinstance(parts[2], ImagePart)
    assert isinstance(parts[3], ImagePart)   # imagem sem rótulo entra direto
