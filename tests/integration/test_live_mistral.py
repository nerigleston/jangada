"""OCR / Document AI real (Mistral). Único provider com OCR hoje.

Por padrão usa um PDF público minúsculo (1 página) — sem precisar de arquivo
local. Sobrescreva com `LIVE_OCR_URL=<url>` ou `LIVE_OCR_FILE=/caminho/doc.pdf`
(ou uma imagem) para testar com o seu documento.
"""
from __future__ import annotations

import os

import pytest

from jangada_ai import OCRResult

from ._live import live_ocr

pytestmark = pytest.mark.integration

# PDF público de 1 página (barato). Troque por LIVE_OCR_URL se quiser.
_DEFAULT_PDF = "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf"


def _source():
    return os.environ.get("LIVE_OCR_FILE") or os.environ.get("LIVE_OCR_URL") or _DEFAULT_PDF


def test_ocr_extrai_markdown():
    ocr = live_ocr("mistral")
    res = ocr.ocr(_source())
    assert isinstance(res, OCRResult)
    assert res.provider == "mistral"
    assert res.pages, "esperava ao menos uma página"
    assert res.text.strip(), "esperava markdown não-vazio"
    # `text` é o markdown de todas as páginas concatenado
    assert res.text == "\n\n".join(p.markdown for p in res.pages)
    assert res.usage and res.usage.get("pages")


def test_ocr_include_images_e_indices():
    ocr = live_ocr("mistral")
    res = ocr.ocr(_source(), include_images=True)
    # índices de página em ordem, começando do 0
    assert [p.index for p in res.pages] == list(range(len(res.pages)))


async def test_aocr():
    ocr = live_ocr("mistral")
    res = await ocr.aocr(_source())
    assert res.pages and res.text.strip()
