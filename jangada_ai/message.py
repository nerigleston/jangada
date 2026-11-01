"""Tipos normalizados: mensagens (texto + imagem), resposta e helper de imagem."""
from __future__ import annotations

import base64
import mimetypes
import pathlib
from dataclasses import dataclass, field
from typing import Any, Literal, Union

Role = Literal["system", "user", "assistant", "tool"]

# Formatos que o `mimetypes` de alguns Pythons/SOs não conhece (cairiam em image/png).
_IMAGE_MIMES = {
    ".webp": "image/webp", ".heic": "image/heic", ".heif": "image/heif",
    ".avif": "image/avif", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png", ".gif": "image/gif",
}


@dataclass
class TextPart:
    text: str
    type: str = "text"


@dataclass
class ImagePart:
    """Imagem em bytes. Funciona igual em todos os providers."""
    data: bytes
    mime_type: str
    type: str = "image"

    @property
    def b64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_uri(self) -> str:
        return f"data:{self.mime_type};base64,{self.b64}"


class Image:
    """Fábrica de ImagePart a partir de caminho, bytes ou base64."""

    @staticmethod
    def from_path(path: str | pathlib.Path) -> ImagePart:
        p = pathlib.Path(path)
        mime = _IMAGE_MIMES.get(p.suffix.lower()) or mimetypes.guess_type(str(p))[0] or "image/png"
        return ImagePart(data=p.read_bytes(), mime_type=mime)

    @staticmethod
    def from_bytes(data: bytes, mime_type: str) -> ImagePart:
        return ImagePart(data=data, mime_type=mime_type)

    @staticmethod
    def from_base64(b64: str, mime_type: str) -> ImagePart:
        return ImagePart(data=base64.b64decode(b64), mime_type=mime_type)


@dataclass
class AudioPart:
    """Áudio em bytes para transcrição. `name` ajuda os SDKs a inferir o formato.

    `duration` (segundos) é opcional: se você já souber a duração (ex.: extraiu
    com ffmpeg), informe-a para o custo por minuto da transcrição sair mesmo sem
    `response_format="verbose_json"`.
    """
    data: bytes
    mime_type: str
    name: str = "audio"
    duration: float | None = None
    type: str = "audio"


class Audio:
    """Fábrica de AudioPart a partir de caminho, bytes ou base64."""

    @staticmethod
    def from_path(path: str | pathlib.Path, *, duration: float | None = None) -> AudioPart:
        p = pathlib.Path(path)
        mime = mimetypes.guess_type(str(p))[0] or "audio/mpeg"
        return AudioPart(data=p.read_bytes(), mime_type=mime, name=p.name, duration=duration)

    @staticmethod
    def from_bytes(
        data: bytes, mime_type: str, name: str = "audio", *, duration: float | None = None
    ) -> AudioPart:
        return AudioPart(data=data, mime_type=mime_type, name=name, duration=duration)

    @staticmethod
    def from_base64(
        b64: str, mime_type: str, name: str = "audio", *, duration: float | None = None
    ) -> AudioPart:
        return AudioPart(
            data=base64.b64decode(b64), mime_type=mime_type, name=name, duration=duration
        )


@dataclass
class ToolCallPart:
    """Pedido do modelo para chamar uma ferramenta (vai numa mensagem do assistant).

    `metadata` é um saco opaco de dados específicos do provider que a lib **não
    interpreta, só preserva** no ida-e-volta do histórico (ex.: o
    `thought_signature` que o Gemini 3.x anexa a cada function call e exige de
    volta, sem alteração, na rodada seguinte). Cada adapter decide as chaves.
    """
    id: str
    name: str
    args: dict[str, Any]
    type: str = "tool_call"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResultPart:
    """Resultado da execução de uma ferramenta (vai numa mensagem role='tool')."""
    tool_call_id: str
    content: str
    is_error: bool = False
    type: str = "tool_result"


Content = Union[str, list[Union[TextPart, ImagePart, ToolCallPart, ToolResultPart]]]


@dataclass
class Message:
    """Mensagem normalizada. `metadata` é um saco OPACO de dados do provider que
    precisam voltar intactos no histórico (ex.: blocos de tools nativas da
    Anthropic com `encrypted_content`, parts `tool_call`/`executable_code` do
    Gemini, output items da Responses API). A lib só preserva; quem lê e escreve
    as chaves é o adapter. `Completion.assistant_message()` preenche sozinho."""
    role: Role
    content: Content
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def tool_results(*results: ToolResultPart) -> "Message":
        """Mensagem role='tool' com um ou mais resultados de ferramenta."""
        return Message("tool", list(results))


@dataclass
class ToolCall:
    """Chamada de ferramenta retornada pelo modelo (em `Completion.tool_calls`).

    `metadata` carrega dados opacos do provider que precisam sobreviver ao
    histórico multi-turno (ex.: `thought_signature` do Gemini 3.x). A lib só
    preserva — quem lê/escreve as chaves é o adapter."""
    id: str
    name: str
    args: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def result(self, content: Any, *, is_error: bool = False) -> ToolResultPart:
        """Cria o ToolResultPart correspondente para reenviar ao modelo."""
        texto = content if isinstance(content, str) else _json_dumps(content)
        return ToolResultPart(tool_call_id=self.id, content=texto, is_error=is_error)


def _json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False, default=str)


@dataclass
class Citation:
    """Fonte citada por uma tool nativa (busca/leitura de URL/arquivo). `start`/
    `end` são offsets no `Completion.text` quando o provider informa; `source` é
    o tipo de origem (`"web"`, `"maps"`, `"file"`, ...)."""
    url: str | None
    title: str | None = None
    cited_text: str | None = None
    start: int | None = None
    end: int | None = None
    source: str | None = None


@dataclass
class ServerToolCall:
    """Uma execução de tool NATIVA feita pelo provider (busca, código, leitura de
    URL...). Informativo — a lib não executa nada. `type` é o tipo nativo
    (`"web_search"`, `"code_execution"`, `"google_search"`...); `input`/`output`
    trazem o que o provider expôs (query, código, stdout, resultados)."""
    type: str
    input: Any = None
    output: Any = None
    id: str | None = None

    @property
    def name(self) -> str:  # compat com traces que leem `call.name`
        return self.type


class EmbeddingResult(list[list[float]]):
    """Vetores com metadados opcionais, mantendo compatibilidade com ``list``."""

    def __init__(self, vectors, *, usage: dict | None = None, raw: Any = None) -> None:
        super().__init__(vectors)
        self.usage = usage
        self.raw = raw


@dataclass
class Completion:
    """Resposta normalizada. `parsed` traz a instância Pydantic em structured
    output; `usage` traz tokens; `cost` traz o custo estimado em USD;
    `tool_calls` traz as ferramentas que o modelo pediu para chamar;
    `finish_reason` é normalizado (`"length"` = cortado por max_tokens)."""
    text: str
    model: str
    provider: str
    raw: Any = None
    usage: dict | None = None
    parsed: Any = None
    cost: float | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    cached: bool = False  # True quando veio do cache do LLM (cost=0.0: não foi pago de novo)
    # tools nativas (server-side): fontes citadas e execuções feitas pelo provider
    citations: list[Citation] = field(default_factory=list)
    server_tool_calls: list[ServerToolCall] = field(default_factory=list)
    # dados opacos do provider que precisam voltar no histórico (ver Message.metadata)
    metadata: dict[str, Any] = field(default_factory=dict)

    def assistant_message(self) -> Message:
        """Reconstrói a mensagem do assistant (texto + tool calls) para o histórico.

        Carrega `metadata` (blocos nativos: tools server-side, encrypted_content,
        thought signatures...) para o adapter reenviar tudo intacto no próximo turno."""
        parts: list[Any] = []
        if self.text:
            parts.append(TextPart(self.text))
        for tc in self.tool_calls:
            parts.append(ToolCallPart(id=tc.id, name=tc.name, args=tc.args, metadata=tc.metadata))
        return Message("assistant", parts if parts else self.text, metadata=dict(self.metadata))

    def __str__(self) -> str:  # pragma: no cover
        return self.text


@dataclass
class OCRImage:
    """Imagem extraída de uma página pelo OCR (com bounding box, se houver)."""
    id: str
    top_left_x: int | None = None
    top_left_y: int | None = None
    bottom_right_x: int | None = None
    bottom_right_y: int | None = None
    base64: str | None = None  # preenchido só com include_images=True


@dataclass
class OCRPage:
    """Uma página do resultado de OCR: markdown + imagens + dimensões."""
    index: int
    markdown: str
    images: list[OCRImage] = field(default_factory=list)
    dimensions: dict | None = None  # {"dpi", "height", "width"}


@dataclass
class OCRResult:
    """Resultado normalizado de OCR (Document AI). `text` é o markdown de TODAS as
    páginas concatenado; `pages` traz cada página com imagens/dimensões; `raw` é a
    resposta nativa do SDK; `usage` traz a contagem de páginas processadas."""
    text: str
    pages: list[OCRPage]
    model: str
    provider: str
    raw: Any = None
    usage: dict | None = None  # {"pages": N}

    def __str__(self) -> str:  # pragma: no cover
        return self.text


@dataclass
class StreamEvent:
    """Evento de `stream_complete`/`astream_complete`.

    - ``type="text"``: pedaço de texto da resposta (``text``), na ordem em que chega.
    - ``type="done"``: fim; ``completion`` traz a resposta completa — texto,
      ``tool_calls``, ``usage``, ``cost`` e ``finish_reason`` — igual à de ``complete``.
    """

    type: str
    text: str = ""
    completion: "Completion | None" = None
