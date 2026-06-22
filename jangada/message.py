"""Tipos normalizados: mensagens (texto + imagem), resposta e helper de imagem."""
from __future__ import annotations

import base64
import mimetypes
import pathlib
from dataclasses import dataclass
from typing import Any, Literal, Union

Role = Literal["system", "user", "assistant"]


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
        mime = mimetypes.guess_type(str(p))[0] or "image/png"
        return ImagePart(data=p.read_bytes(), mime_type=mime)

    @staticmethod
    def from_bytes(data: bytes, mime_type: str) -> ImagePart:
        return ImagePart(data=data, mime_type=mime_type)

    @staticmethod
    def from_base64(b64: str, mime_type: str) -> ImagePart:
        return ImagePart(data=base64.b64decode(b64), mime_type=mime_type)


Content = Union[str, list[Union[TextPart, ImagePart]]]


@dataclass
class Message:
    role: Role
    content: Content


@dataclass
class Completion:
    """Resposta normalizada. `parsed` traz a instância Pydantic em structured
    output; `usage` traz tokens; `cost` traz o custo estimado em USD."""
    text: str
    model: str
    provider: str
    raw: Any = None
    usage: dict | None = None
    parsed: Any = None
    cost: float | None = None

    def __str__(self) -> str:  # pragma: no cover
        return self.text
