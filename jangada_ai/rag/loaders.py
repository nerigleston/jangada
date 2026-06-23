"""Carregamento de texto de documentos (reusa a extração de `files.py`)."""
from __future__ import annotations

import re

from ..files import Document, to_part

_HEADER = re.compile(r"^--- arquivo: .*? ---\n")


def load_text(source, *, name: str | None = None) -> str:
    """Extrai o texto de um documento (pdf/docx/csv/xlsx/txt...) como string.

    `source` é caminho, bytes ou um `Document`. Para texto cru, use
    `RAG.add_texts` em vez deste loader.
    """
    doc = source if isinstance(source, Document) else Document(source, mode="text", name=name)
    part = to_part(doc)
    texto = getattr(part, "text", "")
    return _HEADER.sub("", texto, count=1).strip()
