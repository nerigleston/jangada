"""Testes da camada de ingestão de documentos (jangada/files.py)."""
from __future__ import annotations

import pytest

from jangada_ai import Document, DocumentError
from jangada_ai.files import to_part
from jangada_ai.message import ImagePart, TextPart

from .conftest import CSV_BYTES


# ----------------- extração de texto por formato -----------------

def test_csv_vira_textpart_markdown():
    part = to_part(Document(CSV_BYTES, name="pessoas.csv"))
    assert isinstance(part, TextPart)
    assert "pessoas.csv" in part.text
    assert "| nome | idade |" in part.text
    assert "| Ana | 30 |" in part.text


def test_csv_detecta_delimitador_ponto_e_virgula():
    part = to_part(Document(b"a;b\n1;2\n", name="x.csv"))
    assert "| a | b |" in part.text
    assert "| 1 | 2 |" in part.text


def test_xlsx_percorre_todas_as_abas(xlsx_bytes):
    part = to_part(Document(xlsx_bytes, name="rel.xlsx"))
    assert isinstance(part, TextPart)
    assert "## Aba: Vendas" in part.text
    assert "## Aba: Estoque" in part.text
    assert "| caneta | 10 |" in part.text
    assert "| caneta | 3 |" in part.text


def test_xlsx_max_rows_trunca(xlsx_bytes):
    part = to_part(Document(xlsx_bytes, name="rel.xlsx", max_rows=0))
    assert "truncado" in part.text


def test_docx_extrai_paragrafos(docx_bytes):
    part = to_part(Document(docx_bytes, name="doc.docx"))
    assert isinstance(part, TextPart)
    assert "Olá mundo" in part.text
    assert "Segunda linha" in part.text


def test_txt_lido_direto():
    part = to_part(Document(b"conteudo simples", name="nota.txt"))
    assert isinstance(part, TextPart)
    assert "conteudo simples" in part.text


# ----------------- vision vs. texto -----------------

def test_imagem_em_auto_vira_imagepart():
    part = to_part(Document(b"PNGfake", name="foto.png", mime_type="image/png"))
    assert isinstance(part, ImagePart)


def test_mode_vision_forca_imagepart_de_bytes():
    part = to_part(Document(b"bytes", name="qualquer.bin", mode="vision", mime_type="image/jpeg"))
    assert isinstance(part, ImagePart)
    assert part.mime_type == "image/jpeg"


def test_parts_ja_normalizados_passam_direto():
    tp = TextPart("já é texto")
    assert to_part(tp) is tp


def test_tupla_path_mode_normaliza(tmp_path):
    f = tmp_path / "d.csv"
    f.write_bytes(CSV_BYTES)
    part = to_part((str(f), "text"))
    assert isinstance(part, TextPart)
    assert "Ana" in part.text


# ----------------- erros claros -----------------

def test_pdf_sem_texto_sugere_vision(pdf_bytes):
    with pytest.raises(DocumentError, match="escaneado"):
        to_part(Document(pdf_bytes, name="scan.pdf"))


def test_formato_nao_suportado_levanta():
    with pytest.raises(DocumentError, match="não suportado"):
        to_part(Document(b"dados", name="arquivo.xyz"))


def test_pdf_real_com_texto_extrai():
    pytest.importorskip("reportlab")
    import io

    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    c.drawString(100, 700, "Texto extraivel do PDF")
    c.save()
    part = to_part(Document(buf.getvalue(), name="real.pdf"))
    assert "Texto extraivel do PDF" in part.text
