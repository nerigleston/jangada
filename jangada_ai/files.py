"""Ingestão de documentos: extrai TEXTO de docx/pdf/csv/xlsx (e txt/md/json).

Filosofia: por padrão NÃO usa vision. A maioria desses formatos já carrega o
texto embutido — extrair localmente é mais barato (texto custa muito menos que
tokens de imagem) e funciona em qualquer modelo, inclusive os sem vision.

Vision só é necessária para conteúdo realmente visual (PDF escaneado sem camada
de texto, formulários, assinaturas). Nesses casos passe o arquivo com
`mode="vision"`: imagens vão direto e PDFs têm as páginas **renderizadas em PNG**
(precisa de `pypdfium2` ou `pymupdf` instalado — ver `to_parts`). Um PDF sem texto
extraível em `mode="auto"` levanta erro claro, em vez de devolver bloco vazio.

Cada SDK pesado (pypdf, python-docx, openpyxl, renderizadores de PDF) é import
preguiçoso e opcional (extra `jangada-ai[files]`): `import jangada_ai` continua
funcionando sem eles.
"""
from __future__ import annotations

import csv as _csv
import io
import itertools
import pathlib
import zipfile
from dataclasses import dataclass
from typing import Any, Iterable, Literal, Union

from .message import ImagePart, TextPart

Mode = Literal["auto", "text", "vision"]

# extensões tratadas como imagem (vão para vision/ImagePart, não extração)
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
# extensões de texto puro (lidas direto, sem dependência externa)
_PLAIN_EXTS = {".txt", ".md", ".markdown", ".json", ".log"}

_EXT_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
}

# Páginas renderizadas por padrão num PDF em mode="vision" (custo de tokens de
# imagem cresce rápido); ajuste com Document(max_pages=...).
DEFAULT_MAX_PDF_PAGES = 20
_PDF_RENDER_SCALE = 2.0  # ~144 dpi: legível para OCR sem imagem gigante


class DocumentError(ValueError):
    """Falha ao extrair texto de um documento (formato, dependência ou conteúdo)."""


def _need(module: str, extra_hint: str) -> Any:
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - depende do ambiente
        raise DocumentError(
            f'Para ler este arquivo instale: pip install "jangada-ai[files]" '
            f"(traz a dependência {extra_hint})."
        ) from exc


# ---------------- detecção de conteúdo e texto ----------------

def _sniff(data: bytes) -> str:
    """Extensão deduzida pelo conteúdo (magic bytes), ou "" se desconhecido."""
    head = data[:16]
    if head.startswith(b"%PDF"):
        return ".pdf"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if head.startswith(b"BM"):
        return ".bmp"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                nomes = set(z.namelist())
        except zipfile.BadZipFile:
            return ""
        if "word/document.xml" in nomes:
            return ".docx"
        if "xl/workbook.xml" in nomes:
            return ".xlsx"
    return ""


def _decode(data: bytes) -> str:
    """Decodifica texto sem `�` silencioso: UTF-8 (com/sem BOM) → cp1252 → latin-1.

    CSV/TXT exportados no Brasil (Excel/ERP) costumam vir em cp1252/latin-1; tratar
    como UTF-8 com `errors="replace"` estragaria todo acento sem aviso.
    """
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")  # nunca falha (1 byte = 1 caractere)


# ---------------- extractors por formato (cada um devolve texto) ----------------

def _from_csv(data: bytes, *, delimiter: str | None = None, max_rows: int | None = None) -> str:
    text = _decode(data)
    if delimiter is None:
        try:
            delimiter = _csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
        except _csv.Error:
            delimiter = ","
    # streaming: não materializa o arquivo inteiro em linhas quando há max_rows
    reader = _csv.reader(io.StringIO(text), delimiter=delimiter)
    return _rows_to_markdown(reader, max_rows=max_rows)


def _from_tsv(data: bytes, *, max_rows: int | None = None) -> str:
    return _from_csv(data, delimiter="\t", max_rows=max_rows)


def _cell(value: Any, formula: Any = None) -> str:
    if value is not None:
        return str(value)
    if formula is not None:
        f = str(formula)
        if f.startswith("="):
            # célula de fórmula sem valor em cache (arquivo gerado por lib/script e
            # nunca aberto no Excel): mostra a fórmula em vez de sumir em silêncio.
            return f"[fórmula sem valor calculado: {f}]"
    return ""


def _from_xlsx(data: bytes, *, max_rows: int | None = None) -> str:
    openpyxl = _need("openpyxl", "openpyxl")
    try:
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        wb_f = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=False)
    except Exception as exc:
        raise DocumentError(f"Planilha inválida ou corrompida: {type(exc).__name__}: {exc}") from exc
    blocos: list[str] = []
    try:
        for ws, ws_f in zip(wb.worksheets, wb_f.worksheets):  # percorre TODAS as abas
            rows = []
            for row, row_f in itertools.zip_longest(
                ws.iter_rows(values_only=True), ws_f.iter_rows(values_only=True), fillvalue=()
            ):
                row, row_f = tuple(row or ()), tuple(row_f or ())
                n = max(len(row), len(row_f))
                rows.append([
                    _cell(row[i] if i < len(row) else None, row_f[i] if i < len(row_f) else None)
                    for i in range(n)
                ])
            # remove linhas totalmente vazias do fim
            while rows and not any(cell.strip() for cell in rows[-1]):
                rows.pop()
            if not rows:
                continue
            blocos.append(f"## Aba: {ws.title}\n\n{_rows_to_markdown(rows, max_rows=max_rows)}")
    finally:
        wb.close()
        wb_f.close()
    if not blocos:
        raise DocumentError("Planilha sem dados em nenhuma aba.")
    return "\n\n".join(blocos)


def _from_docx(data: bytes) -> str:
    docx = _need("docx", "python-docx")
    try:
        doc = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError(f"Documento .docx inválido ou corrompido: {type(exc).__name__}: {exc}") from exc
    linhas: list[str] = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        linhas.append("")
        for row in table.rows:
            linhas.append(" | ".join(_md_cell(cell.text.strip()) for cell in row.cells))
    texto = "\n".join(linhas).strip()
    if not texto:
        raise DocumentError("Documento .docx sem texto extraível.")
    return texto


def _pdf_reader(data: bytes) -> Any:
    pypdf = _need("pypdf", "pypdf")
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError(f"PDF inválido ou corrompido: {type(exc).__name__}: {exc}") from exc
    if getattr(reader, "is_encrypted", False):
        try:
            ok = reader.decrypt("")  # muitos PDFs só têm senha de "dono" (vazia p/ ler)
        except Exception as exc:  # ex.: AES sem `cryptography` instalado
            raise DocumentError(
                "PDF criptografado e não foi possível abri-lo "
                f"({type(exc).__name__}: {exc}). Se ele não tem senha de leitura, "
                'instale "cryptography" (pip install cryptography); se tem, '
                "remova a senha antes de enviar."
            ) from exc
        if not ok:
            raise DocumentError(
                "PDF protegido por senha de leitura: remova a senha antes de enviar."
            )
    return reader


def _from_pdf(data: bytes) -> str:
    reader = _pdf_reader(data)
    partes: list[str] = []
    try:
        for i, page in enumerate(reader.pages, 1):
            txt = (page.extract_text() or "").strip()
            if txt:
                partes.append(f"[página {i}]\n{txt}")
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"Falha ao ler o PDF: {type(exc).__name__}: {exc}") from exc
    texto = "\n\n".join(partes).strip()
    if not texto:
        raise DocumentError(
            "PDF sem camada de texto (provavelmente escaneado). Use vision: passe o "
            "arquivo com mode='vision' (as páginas são renderizadas em imagem; requer "
            'pip install pypdfium2 — ou pymupdf) e um modelo com vision.'
        )
    return texto


def _render_pdf(data: bytes, *, max_pages: int | None = None) -> list[ImagePart]:
    """Renderiza as páginas de um PDF em PNG (vision). Usa `pypdfium2` (+Pillow) ou
    `pymupdf`, o que estiver instalado. Nunca devolve ImagePart com MIME de PDF."""
    limite = DEFAULT_MAX_PDF_PAGES if max_pages is None else max(1, int(max_pages))
    try:
        import pypdfium2 as pdfium  # type: ignore[import-not-found]
    except ImportError:
        pdfium = None
    if pdfium is not None:
        try:
            pdf = pdfium.PdfDocument(data)
            try:
                partes = []
                for i in range(min(len(pdf), limite)):
                    img = pdf[i].render(scale=_PDF_RENDER_SCALE).to_pil()
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    partes.append(ImagePart(data=buf.getvalue(), mime_type="image/png"))
                return partes
            finally:
                pdf.close()
        except Exception as exc:
            raise DocumentError(f"Falha ao renderizar o PDF: {type(exc).__name__}: {exc}") from exc
    try:
        import fitz  # type: ignore[import-not-found]  # pymupdf
    except ImportError:
        fitz = None
    if fitz is not None:
        try:
            with fitz.open(stream=data, filetype="pdf") as pdf:
                mat = fitz.Matrix(_PDF_RENDER_SCALE, _PDF_RENDER_SCALE)
                return [
                    ImagePart(data=pdf[i].get_pixmap(matrix=mat).tobytes("png"), mime_type="image/png")
                    for i in range(min(pdf.page_count, limite))
                ]
        except Exception as exc:
            raise DocumentError(f"Falha ao renderizar o PDF: {type(exc).__name__}: {exc}") from exc
    raise DocumentError(
        "Para mandar um PDF por vision a jangada renderiza as páginas em imagem, e "
        "isso requer um renderizador: pip install pypdfium2 (ou pymupdf). "
        "Alternativa: converta as páginas em PNG/JPEG e passe como imagens."
    )


def _md_cell(value: Any) -> str:
    """Escapa o conteúdo de uma célula para tabela markdown (| e quebras de linha)."""
    s = str(value)
    return s.replace("\\", "\\\\").replace("|", "\\|").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")


def _rows_to_markdown(rows: Iterable[list[Any]], *, max_rows: int | None = None) -> str:
    # consome o iterável sob demanda: com max_rows, para de ler após o limite
    nao_vazias = (r for r in rows if any(str(c).strip() for c in r))
    limite = None if max_rows is None else max_rows + 1  # +1 = cabeçalho
    if limite is None:
        lidas = list(nao_vazias)
        truncado = False
    else:
        lidas = list(itertools.islice(nao_vazias, limite + 1))
        truncado = len(lidas) > limite
        lidas = lidas[:limite]
    if not lidas:
        return "(vazio)"
    largura = max(len(r) for r in lidas)
    norm = [[_md_cell(c) for c in r] + [""] * (largura - len(r)) for r in lidas]
    head, *body = norm
    linhas = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * largura) + " |"]
    linhas += ["| " + " | ".join(r) + " |" for r in body]
    if truncado:
        linhas.append(f"\n_(truncado em {max_rows} linhas)_")
    return "\n".join(linhas)


_TEXT_EXTRACTORS = {
    ".csv": _from_csv,
    ".tsv": _from_tsv,
    ".xlsx": _from_xlsx,
    ".xlsm": _from_xlsx,
    ".docx": _from_docx,
    ".pdf": _from_pdf,
}
_TABULAR = {".csv", ".tsv", ".xlsx", ".xlsm"}


# ---------------- API pública ----------------

@dataclass
class Document:
    """Um arquivo a anexar à mensagem. `mode` controla a estratégia:

    - "auto" (padrão): extrai texto se o formato carregar texto; imagens viram vision.
    - "text": força extração de texto (erro se o formato não tiver texto).
    - "vision": força o caminho de imagem (imagens; PDF tem as páginas renderizadas
      em PNG, até `max_pages`).

    Sem `name`/extensão (bytes crus), o formato é deduzido pelo conteúdo (PDF, PNG,
    JPEG, GIF, WEBP, BMP, DOCX, XLSX).
    """

    source: Union[str, pathlib.Path, bytes]
    mode: Mode = "auto"
    name: str | None = None
    mime_type: str | None = None
    max_rows: int | None = None
    max_pages: int | None = None

    @property
    def ext(self) -> str:
        if self.name:
            ext = pathlib.Path(self.name).suffix.lower()
        elif isinstance(self.source, (str, pathlib.Path)):
            ext = pathlib.Path(self.source).suffix.lower()
        else:
            ext = ""
        if not ext and isinstance(self.source, bytes):
            ext = _sniff(self.source)
        return ext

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


def _vision_parts(doc: Document, ext: str) -> list[ImagePart]:
    mime = (doc.mime_type or "").lower()
    if ext == ".pdf" or mime == "application/pdf":
        return _render_pdf(doc._bytes(), max_pages=doc.max_pages)
    if mime.startswith("image/"):
        return [ImagePart(data=doc._bytes(), mime_type=doc.mime_type)]  # type: ignore[arg-type]
    if ext in _EXT_MIME:
        return [ImagePart(data=doc._bytes(), mime_type=_EXT_MIME[ext])]
    data = doc._bytes()
    detectado = _sniff(data)
    if detectado == ".pdf":
        return _render_pdf(data, max_pages=doc.max_pages)
    if detectado in _EXT_MIME:
        return [ImagePart(data=data, mime_type=_EXT_MIME[detectado])]
    if mime:
        raise DocumentError(f"mode='vision' não suporta o tipo {mime!r} ({doc.label}).")
    # compat: bytes sem nome/mime e conteúdo não reconhecido — mantém o default antigo
    return [ImagePart(data=data, mime_type="image/png")]


def to_parts(item: Any) -> list[Union[TextPart, ImagePart]]:
    """Como `to_part`, mas devolve uma LISTA — necessário para PDF em
    `mode="vision"`, que vira uma imagem por página."""
    if isinstance(item, (TextPart, ImagePart)):
        return [item]
    doc = _coerce(item)
    ext = doc.ext
    if doc.mode == "vision" or (doc.mode == "auto" and ext in _IMAGE_EXTS):
        return list(_vision_parts(doc, ext))
    return [_text_part(doc, ext)]


def _text_part(doc: Document, ext: str) -> TextPart:
    if ext in _PLAIN_EXTS:
        corpo = _decode(doc._bytes()).strip()
    elif ext in _TEXT_EXTRACTORS:
        extractor = _TEXT_EXTRACTORS[ext]
        kwargs = {"max_rows": doc.max_rows} if ext in _TABULAR else {}
        corpo = extractor(doc._bytes(), **kwargs)
    else:
        raise DocumentError(
            f"Formato não suportado para extração de texto: {ext or '(sem extensão)'}. "
            f"Suportados: {', '.join(sorted(_TEXT_EXTRACTORS) + sorted(_PLAIN_EXTS))}."
        )
    return TextPart(f"--- arquivo: {doc.label} ---\n{corpo}")


def to_part(item: Any) -> Union[TextPart, ImagePart]:
    """Converte um arquivo (path/bytes/tuple/Document) em TextPart ou ImagePart.

    É aqui que se decide vision vs. texto. O resto da lib só vê os tipos
    normalizados — nenhum formato de documento vaza para os adapters. Um PDF de
    várias páginas em `mode="vision"` vira várias imagens: use `to_parts`.
    """
    parts = to_parts(item)
    if len(parts) != 1:
        raise DocumentError(
            f"{len(parts)} partes geradas (PDF com várias páginas em mode='vision'); "
            "use files.to_parts() para receber a lista."
        )
    return parts[0]
