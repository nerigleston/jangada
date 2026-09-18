"""Detecção de objetos via LLM (provider-agnóstica).

É vision + structured output: pede ao modelo as caixas delimitadoras em JSON e
converte para pixels absolutos. A convenção segue a do Gemini — `box_2d` é
`[ymin, xmin, ymax, xmax]` normalizado em 0–1000 — instruída via prompt e
validada com Pydantic, então funciona em qualquer provider com visão
(Gemini, OpenAI, Anthropic, ...). A qualidade varia por modelo; o Gemini é o
mais preciso por ter sido treinado nesse formato.

As dimensões da imagem são lidas direto dos bytes (PNG/JPEG/GIF/BMP/WEBP), sem
dependência externa. Para outros formatos, passe `image_size=(w, h)`.
"""
from __future__ import annotations

import json
import pathlib
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from .message import Completion, Image, ImagePart

if TYPE_CHECKING:
    from .client import LLM

_PROMPT = (
    "Detecte {alvo} na imagem. Responda em JSON: uma lista de objetos, cada um "
    "com `label` (nome do objeto) e `box_2d` no formato [ymin, xmin, ymax, xmax] "
    "normalizado de 0 a 1000 em relação às dimensões da imagem. {limite}"
    "Não inclua texto fora do JSON."
)


class _Box(BaseModel):
    label: str
    box_2d: list[int] = Field(..., min_length=4, max_length=4)


class _DetectionList(BaseModel):
    """Wrapper de objeto (root) — alguns providers exigem objeto, não array."""
    objects: list[_Box]


@dataclass
class Detection:
    """Um objeto detectado.

    - `label`: nome do objeto.
    - `box`: caixa em PIXELS absolutos, `[x1, y1, x2, y2]` (canto sup. esq. e inf. dir.).
    - `box_2d`: caixa crua do modelo, `[ymin, xmin, ymax, xmax]` normalizada 0–1000.
    """
    label: str
    box: list[int]
    box_2d: list[int]


@dataclass
class DetectionResult:
    """Resultado completo da detecção: as caixas **e** o `Completion` da chamada.

    `detect_objects` devolve só `list[Detection]` (atalho); use as variantes
    `detect_objects_full`/`adetect_objects_full` quando precisar do custo/uso para
    fechar o acumulador por job — `result.cost`, `result.usage` ou
    `result.completion`."""
    detections: list[Detection]
    completion: Completion

    @property
    def cost(self) -> float | None:
        return self.completion.cost

    @property
    def usage(self) -> dict | None:
        return self.completion.usage


# ---------------- leitura de dimensões sem dependência ----------------

def image_size(data: bytes) -> tuple[int, int]:
    """(largura, altura) a partir dos bytes. Suporta PNG, JPEG, GIF, BMP, WEBP.

    Sempre levanta `ValueError` (nunca `struct.error`/`IndexError` crus) em bytes
    truncados/corrompidos ou formato sem leitor (HEIC/AVIF/TIFF)."""
    try:
        w, h = _image_size(data)
    except (struct.error, IndexError) as e:
        raise ValueError(
            "Imagem truncada ou corrompida: não foi possível ler as dimensões "
            f"({type(e).__name__}). Passe image_size=(largura, altura)."
        ) from e
    if w <= 0 or h <= 0:
        raise ValueError(
            f"Dimensões inválidas lidas da imagem ({w}x{h}). "
            "Passe image_size=(largura, altura)."
        )
    return w, h


def _formato_sem_leitor(data: bytes) -> str | None:
    if data[4:8] == b"ftyp":
        marca = data[8:12]
        if marca in (b"avif", b"avis"):
            return "AVIF"
        return "HEIC/HEIF"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF"
    return None


def _image_size(data: bytes) -> tuple[int, int]:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return w, h
    if data[:3] == b"GIF":
        w, h = struct.unpack("<HH", data[6:10])
        return w, h
    if data[:2] == b"BM":
        w, h = struct.unpack("<ii", data[18:26])
        return w, abs(h)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _webp_size(data)
    if data[:2] == b"\xff\xd8":  # JPEG
        return _jpeg_size(data)
    fmt = _formato_sem_leitor(data)
    if fmt:
        raise ValueError(
            f"Formato {fmt} não tem leitor de dimensões embutido. Converta para "
            "PNG/JPEG/WEBP ou passe image_size=(largura, altura)."
        )
    raise ValueError(
        "Não foi possível ler as dimensões da imagem (formato não reconhecido). "
        "Passe image_size=(largura, altura)."
    )


def _jpeg_size(data: bytes) -> tuple[int, int]:
    i = 2
    n = len(data)
    while i < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        # SOF0..SOF15 (exceto 0xC4/0xC8/0xCC) carregam as dimensões
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
        i += 2 + seg_len
    raise ValueError("JPEG inválido: dimensões não encontradas.")


def _webp_size(data: bytes) -> tuple[int, int]:
    fmt = data[12:16]
    if fmt == b"VP8 ":
        w = struct.unpack("<H", data[26:28])[0] & 0x3FFF
        h = struct.unpack("<H", data[28:30])[0] & 0x3FFF
        return w, h
    if fmt == b"VP8L":
        b = data[21:25]
        bits = int.from_bytes(b, "little")
        w = (bits & 0x3FFF) + 1
        h = ((bits >> 14) & 0x3FFF) + 1
        return w, h
    if fmt == b"VP8X":
        w = int.from_bytes(data[24:27], "little") + 1
        h = int.from_bytes(data[27:30], "little") + 1
        return w, h
    raise ValueError("WEBP inválido: dimensões não encontradas.")


# ---------------- helpers internos ----------------

def _as_part(image: str | pathlib.Path | ImagePart) -> ImagePart:
    if isinstance(image, ImagePart):
        return image
    return Image.from_path(image)


def _build_prompt(
    prompt: str | None,
    target: str | None,
    max_objects: int | None,
    instructions: str | None,
) -> str:
    base = prompt
    if base is None:
        limite = f"No máximo {max_objects} objetos. " if max_objects else ""
        base = _PROMPT.format(alvo=target or "todos os objetos proeminentes", limite=limite)
    if instructions:
        base = f"{base}\n\n{instructions}"
    return base


def _parse_detections(comp: Any) -> _DetectionList:
    """Extrai as caixas de forma tolerante: usa o structured output quando vem
    válido, senão parseia o texto cru aceitando chaves alternativas (`objetos`,
    `items`, lista no topo) e descarta boxes que não tenham 4 números — modelos
    mais fracos às vezes localizam a chave ou devolvem box incompleto."""
    parsed = getattr(comp, "parsed", None)
    if parsed is not None and getattr(parsed, "objects", None):
        return parsed
    try:
        data = json.loads(comp.text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return _DetectionList(objects=[])
    if isinstance(data, dict):
        itens = (data.get("objects") or data.get("objetos") or data.get("items")
                 or data.get("detections") or [])
    elif isinstance(data, list):
        itens = data
    else:
        itens = []
    boxes: list[_Box] = []
    for it in itens:
        if not isinstance(it, dict):
            continue
        box = it.get("box_2d") or it.get("box") or it.get("bbox")
        label = it.get("label") or it.get("name") or it.get("nome") or ""
        if isinstance(box, (list, tuple)) and len(box) == 4:
            try:
                boxes.append(_Box(label=str(label), box_2d=[int(x) for x in box]))
            except (TypeError, ValueError):
                continue
    return _DetectionList(objects=boxes)


def _convert(result: _DetectionList, width: int, height: int) -> list[Detection]:
    out: list[Detection] = []
    for o in result.objects:
        ymin, xmin, ymax, xmax = o.box_2d
        x1 = int(min(xmin, xmax) / 1000 * width)
        y1 = int(min(ymin, ymax) / 1000 * height)
        x2 = int(max(xmin, xmax) / 1000 * width)
        y2 = int(max(ymin, ymax) / 1000 * height)
        # clamp aos limites da imagem
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        out.append(Detection(label=o.label, box=[x1, y1, x2, y2], box_2d=o.box_2d))
    return out


# ---------------- API pública ----------------

def detect_objects(
    llm: "LLM",
    image: str | pathlib.Path | ImagePart,
    *,
    prompt: str | None = None,
    target: str | None = None,
    max_objects: int | None = None,
    instructions: str | None = None,
    image_size: tuple[int, int] | None = None,
    params: dict[str, Any] | None = None,
) -> list[Detection]:
    """Detecta objetos em uma imagem e devolve caixas em pixels absolutos.

    - `target`: restringe o que procurar (ex.: "todos os gatos").
    - `instructions`: texto extra **acrescentado** ao prompt padrão (ex.: regras
      de rotulagem, contexto da cena, o que ignorar).
    - `prompt`: sobrescreve a instrução inteira (o formato de saída ainda é
      garantido pelo schema). Pode combinar com `instructions`.

    Use um modelo com visão. Para também obter custo/uso da chamada, use
    :func:`detect_objects_full`.
    """
    return detect_objects_full(
        llm, image, prompt=prompt, target=target, max_objects=max_objects,
        instructions=instructions, image_size=image_size, params=params,
    ).detections


def detect_objects_full(
    llm: "LLM",
    image: str | pathlib.Path | ImagePart,
    *,
    prompt: str | None = None,
    target: str | None = None,
    max_objects: int | None = None,
    instructions: str | None = None,
    image_size: tuple[int, int] | None = None,
    params: dict[str, Any] | None = None,
) -> DetectionResult:
    """Como :func:`detect_objects`, mas devolve um :class:`DetectionResult` com as
    caixas **e** o `Completion` (custo/uso) — para fechar o acumulador por job."""
    part = _as_part(image)
    text = _build_prompt(prompt, target, max_objects, instructions)
    # dimensões ANTES da chamada paga: imagem ilegível falha sem gastar tokens
    w, h = _validated_size(image_size, part)
    comp = llm.parse(text, _DetectionList, images=[part], params=params)
    return DetectionResult(_convert(_parse_detections(comp), w, h), comp)


async def adetect_objects(
    llm: "LLM",
    image: str | pathlib.Path | ImagePart,
    *,
    prompt: str | None = None,
    target: str | None = None,
    max_objects: int | None = None,
    instructions: str | None = None,
    image_size: tuple[int, int] | None = None,
    params: dict[str, Any] | None = None,
) -> list[Detection]:
    """Versão async de :func:`detect_objects`."""
    res = await adetect_objects_full(
        llm, image, prompt=prompt, target=target, max_objects=max_objects,
        instructions=instructions, image_size=image_size, params=params,
    )
    return res.detections


async def adetect_objects_full(
    llm: "LLM",
    image: str | pathlib.Path | ImagePart,
    *,
    prompt: str | None = None,
    target: str | None = None,
    max_objects: int | None = None,
    instructions: str | None = None,
    image_size: tuple[int, int] | None = None,
    params: dict[str, Any] | None = None,
) -> DetectionResult:
    """Versão async de :func:`detect_objects_full`."""
    part = _as_part(image)
    text = _build_prompt(prompt, target, max_objects, instructions)
    w, h = _validated_size(image_size, part)  # antes da chamada paga
    comp = await llm.aparse(text, _DetectionList, images=[part], params=params)
    return DetectionResult(_convert(_parse_detections(comp), w, h), comp)


def _validated_size(size: tuple[int, int] | None, part: ImagePart) -> tuple[int, int]:
    if size is None:
        return image_size_of(part)
    try:
        w, h = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError) as e:
        raise ValueError(f"image_size deve ser (largura, altura); recebido: {size!r}") from e
    if w <= 0 or h <= 0:
        raise ValueError(f"image_size deve ter valores positivos; recebido: {size!r}")
    return w, h


def image_size_of(part: ImagePart) -> tuple[int, int]:
    """Dimensões de um ImagePart a partir dos bytes."""
    return image_size(part.data)
