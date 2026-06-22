"""Ingestão de documentos: extrai TEXTO de docx/pdf/csv/xlsx (e txt/md/json).

Filosofia: por padrão NÃO usa vision. A maioria desses formatos já carrega o
texto embutido — extrair localmente é mais barato (texto custa muito menos que
tokens de imagem) e funciona em qualquer modelo, inclusive os sem vision.

Vision só é necessária para conteúdo realmente visual (PDF escaneado sem camada
de texto, formulários, assinaturas). Nesses casos use `Image`/`ImagePart` ou um
PDF nativo do provider — aqui, um PDF sem texto extraível levanta erro claro
sugerindo o caminho de vision, em vez de devolver um bloco vazio em silêncio.

Cada SDK pesado (pypdf, python-docx, openpyxl) é import preguiçoso e opcional
(extra `jangada[files]`): `import jangada_ai` continua funcionando sem eles.
"""
from __future__ import annotations

import csv as _csv
import io
import pathlib
from dataclasses import dataclass
from typing import Any, Literal, Union

from .message import ImagePart, TextPart

Mode = Literal["auto", "text", "vision"]

# extensões tratadas como imagem (vão para vision/ImagePart, não extração)
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
# extensões de texto puro (lidas direto, sem dependência externa)
_PLAIN_EXTS = {".txt", ".md", ".markdown", ".json", ".log", ".tsv"}


class DocumentError(ValueError):
    """Falha ao extrair texto de um documento (formato, dependência ou conteúdo)."""


def _need(module: str, extra_hint: str) -> Any:
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - depende do ambiente
        raise DocumentError(
            f"Para ler este arquivo instale a dependência: pip install {extra_hint} "
            f"(ou: pip install 'jangada[files]')."
        ) from exc


# ---------------- extractors por formato (cada um devolve texto) ----------------

def _from_csv(data: bytes, *, delimiter: str | None = None, max_rows: int | None = None) -> str:
    text = data.decode("utf-8-sig", errors="replace")
    sample = text[:4096]
    if delimiter is None:
        try:
            delimiter = _csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except _csv.Error:
            delimiter = ","
    rows = list(_csv.reader(io.StringIO(text), delimiter=delimiter))
    return _rows_to_markdown(rows, max_rows=max_rows)


def _from_xlsx(data: bytes, *, max_rows: int | None = None) -> str:
    openpyxl = _need("openpyxl", "openpyxl")
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    blocos: list[str] = []
    for ws in wb.worksheets:  # percorre TODAS as abas
        rows = [
            ["" if c is None else str(c) for c in row]
            for row in ws.iter_rows(values_only=True)
        ]
        # remove linhas totalmente vazias do fim
        while rows and not any(cell.strip() for cell in rows[-1]):
            rows.pop()
        if not rows:
            continue
        blocos.append(f"## Aba: {ws.title}\n\n{_rows_to_markdown(rows, max_rows=max_rows)}")
    wb.close()
    if not blocos:
        raise DocumentError("Planilha sem dados em nenhuma aba.")
    return "\n\n".join(blocos)


def _from_docx(data: bytes) -> str:
    docx = _need("docx", "python-docx")
    doc = docx.Document(io.BytesIO(data))
    linhas: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        linhas.append("")
        for row in table.rows:
            linhas.append(" | ".join(cell.text.strip() for cell in row.cells))
    texto = "\n".join(linhas).strip()
    if not texto:
        raise DocumentError("Documento .docx sem texto extraível.")
    return texto


def _from_pdf(data: bytes) -> str:
    pypdf = _need("pypdf", "pypdf")
    reader = pypdf.PdfReader(io.BytesIO(data))
    partes: list[str] = []
    for i, page in enumerate(reader.pages, 1):
        txt = (page.extract_text() or "").strip()
        if txt:
            partes.append(f"[página {i}]\n{txt}")
    texto = "\n\n".join(partes).strip()
    if not texto:
        raise DocumentError(
            "PDF sem camada de texto (provavelmente escaneado). Use vision: "
            "passe o arquivo com mode='vision' ou converta as páginas em imagens."
        )
    return texto


def _rows_to_markdown(rows: list[list[str]], *, max_rows: int | None = None) -> str:
    rows = [r for r in rows if any(str(c).strip() for c in r)]
    if not rows:
        return "(vazio)"
    truncado = False
    if max_rows is not None and len(rows) > max_rows + 1:
        rows = rows[: max_rows + 1]
        truncado = True
    largura = max(len(r) for r in rows)
    norm = [list(r) + [""] * (largura - len(r)) for r in rows]
    head, *body = norm
    linhas = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * largura) + " |"]
    linhas += ["| " + " | ".join(c.replace("\n", " ") for c in r) + " |" for r in body]
    if truncado:
        linhas.append(f"\n_(truncado em {max_rows} linhas)_")
    return "\n".join(linhas)


_TEXT_EXTRACTORS = {
    ".csv": _from_csv,
    ".tsv": lambda d, **k: _from_csv(d, delimiter="\t", **k),
    ".xlsx": _from_xlsx,
    ".xlsm": _from_xlsx,
    ".docx": _from_docx,
    ".pdf": _from_pdf,
}


# ---------------- API pública ----------------

@dataclass
class Document:
    """Um arquivo a anexar à mensagem. `mode` controla a estratégia:

    - "auto" (padrão): extrai texto se o formato carregar texto; imagens viram vision.
    - "text": força extração de texto (erro se o formato não tiver texto).
    - "vision": força o caminho de imagem (só para formatos de imagem/PDF visual).
    """

    source: Union[str, pathlib.Path, bytes]
    mode: Mode = "auto"
    name: str | None = None
    mime_type: str | None = None
    max_rows: int | None = None

    @property
    def ext(self) -> str:
        if self.name:
            return pathlib.Path(self.name).suffix.lower()
        if isinstance(self.source, (str, pathlib.Path)):
            return pathlib.Path(self.source).suffix.lower()
        return ""

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        if isinstance(self.source, (str, pathlib.Path)):
            return pathlib.Path(self.source).name
        return "documento"

    def _bytes(self) -> bytes:
        if isinstance(self.source, bytes):
            return self.source
        return pathlib.Path(self.source).read_bytes()


def _coerce(item: Any) -> Document:
    """Normaliza o que o usuário passou em `files=` para um Document."""
    if isinstance(item, Document):
        return item
    if isinstance(item, (TextPart, ImagePart)):  # já normalizado, deixa passar
        return item  # type: ignore[return-value]
    if isinstance(item, tuple):  # (path, mode)
        path, mode = item
        return Document(source=path, mode=mode)
    return Document(source=item)


def to_part(item: Any) -> Union[TextPart, ImagePart]:
    """Converte um arquivo (path/bytes/tuple/Document) em TextPart ou ImagePart.

    É aqui que se decide vision vs. texto. O resto da lib só vê os tipos
    normalizados — nenhum formato de documento vaza para os adapters.
    """
    if isinstance(item, (TextPart, ImagePart)):
        return item
    doc = _coerce(item)
    ext = doc.ext

    if doc.mode == "vision" or (doc.mode == "auto" and ext in _IMAGE_EXTS):
        from .message import Image

        if isinstance(doc.source, bytes):
            return Image.from_bytes(doc.source, doc.mime_type or "image/png")
        return Image.from_path(doc.source)  # type: ignore[arg-type]

    # caminho de texto
    if ext in _PLAIN_EXTS:
        corpo = doc._bytes().decode("utf-8", errors="replace").strip()
    elif ext in _TEXT_EXTRACTORS:
        extractor = _TEXT_EXTRACTORS[ext]
        kwargs = {"max_rows": doc.max_rows} if ext in {".csv", ".tsv", ".xlsx", ".xlsm"} else {}
        corpo = extractor(doc._bytes(), **kwargs)
    else:
        raise DocumentError(
            f"Formato não suportado para extração de texto: {ext or '(sem extensão)'}. "
            f"Suportados: {', '.join(sorted(_TEXT_EXTRACTORS) + sorted(_PLAIN_EXTS))}."
        )
    return TextPart(f"--- arquivo: {doc.label} ---\n{corpo}")
