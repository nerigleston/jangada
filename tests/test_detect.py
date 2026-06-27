"""Testes da detecção de objetos (jangada/detect.py)."""
from __future__ import annotations

import struct

import pytest

from jangada_ai import LLM, Detection, detect_objects
from jangada_ai.detect import _build_prompt, _convert, _DetectionList, image_size


def test_instructions_acrescenta_ao_prompt_padrao():
    out = _build_prompt(None, target="gatos", max_objects=None, instructions="Ignore reflexos.")
    assert "gatos" in out                 # mantém o prompt padrão
    assert "Ignore reflexos." in out      # acrescenta o extra


def test_prompt_sobrescreve_mas_instructions_soma():
    out = _build_prompt("Só carros.", target=None, max_objects=None, instructions="Em fila.")
    assert out.startswith("Só carros.")
    assert "Em fila." in out
from jangada_ai.message import Completion, Image
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register


def _png(width: int, height: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", width, height)


# ----------------- leitura de dimensões -----------------

def test_image_size_png():
    assert image_size(_png(800, 600)) == (800, 600)


def test_image_size_gif():
    data = b"GIF89a" + struct.pack("<HH", 320, 240)
    assert image_size(data) == (320, 240)


def test_parse_tolerante_a_chave_localizada_e_box_invalido():
    from jangada_ai.detect import _parse_detections
    from jangada_ai.message import Completion
    # modelo devolveu chave "objetos" (PT) e um box com 3 números (deve descartar)
    comp = Completion(
        text='{"objetos": [{"label": "gato", "box_2d": [10, 20, 30, 40]}, '
             '{"label": "ruim", "box_2d": [1, 2, 3]}]}',
        model="m", provider="gemini", parsed=None,
    )
    res = _parse_detections(comp)
    assert len(res.objects) == 1
    assert res.objects[0].label == "gato"


def test_image_size_formato_desconhecido():
    with pytest.raises(ValueError, match="dimensões"):
        image_size(b"\x00\x01\x02\x03qualquer")


# ----------------- conversão 0-1000 -> pixels -----------------

def test_convert_normaliza_para_pixels():
    res = _DetectionList(objects=[{"label": "gato", "box_2d": [0, 0, 500, 1000]}])
    dets = _convert(res, width=1000, height=400)
    assert dets[0].label == "gato"
    assert dets[0].box == [0, 0, 1000, 200]  # x1,y1,x2,y2 absolutos


def test_convert_corrige_ordem_invertida_e_clamp():
    res = _DetectionList(objects=[{"label": "x", "box_2d": [600, 800, 100, 200]}])
    dets = _convert(res, width=100, height=100)
    x1, y1, x2, y2 = dets[0].box
    assert x1 <= x2 and y1 <= y2  # ordem corrigida
    assert 0 <= x1 and x2 <= 100  # clamp


# ----------------- integração com LLM (provider fake) -----------------

class _DetectProvider(Provider):
    name = "fakedetect"

    def _build_client(self): return None
    def _build_async_client(self): return None

    def parse(self, messages, schema, **o):
        parsed = schema.model_validate(
            {"objects": [{"label": "cadeira", "box_2d": [100, 100, 300, 400]}]}
        )
        return Completion(
            text="{}", model=self.model, provider=self.name, parsed=parsed,
            usage={"input_tokens": 100, "output_tokens": 20}, cost=0.0012,
        )

    def complete(self, *a, **k): ...
    async def acomplete(self, *a, **k): ...
    async def aparse(self, messages, schema, **o): return self.parse(messages, schema, **o)
    def stream(self, *a, **k): yield ""
    async def astream(self, *a, **k): yield ""


def test_detect_objects_end_to_end():
    register("fakedetect", lambda: _DetectProvider)
    llm = LLM("fakedetect", "m")
    img = Image.from_bytes(_png(1000, 1000), "image/png")
    dets = detect_objects(llm, img)
    assert len(dets) == 1
    assert isinstance(dets[0], Detection)
    assert dets[0].label == "cadeira"
    assert dets[0].box == [100, 100, 400, 300]  # box_2d[ymin,xmin,ymax,xmax]->[x1,y1,x2,y2]


def test_detect_objects_image_size_explicito():
    register("fakedetect", lambda: _DetectProvider)
    llm = LLM("fakedetect", "m")
    # imagem em formato não-detectável, mas passamos image_size
    img = Image.from_bytes(b"raw-bytes-sem-header", "image/tiff")
    dets = detect_objects(llm, img, image_size=(500, 500))
    assert dets[0].box == [50, 50, 200, 150]


def test_detect_objects_full_traz_completion_e_custo():
    from jangada_ai import DetectionResult, detect_objects_full
    register("fakedetect", lambda: _DetectProvider)
    # modelo precificado -> o client calcula cost no _finalize a partir do usage
    llm = LLM("fakedetect", "gpt-4o-mini")
    img = Image.from_bytes(_png(1000, 1000), "image/png")
    res = detect_objects_full(llm, img)
    assert isinstance(res, DetectionResult)
    assert [d.label for d in res.detections] == ["cadeira"]
    assert res.completion.provider == "fakedetect"
    assert res.usage == {"input_tokens": 100, "output_tokens": 20}
    assert res.cost == res.completion.cost          # atalho p/ o custo da chamada
    assert res.cost == (100 * 0.15 + 20 * 0.60) / 1_000_000
    # o atalho clássico devolve só as caixas
    assert detect_objects(llm, img) == res.detections


@pytest.mark.asyncio
async def test_adetect_objects_full():
    from jangada_ai import adetect_objects_full
    register("fakedetect", lambda: _DetectProvider)
    llm = LLM("fakedetect", "gpt-4o-mini")
    img = Image.from_bytes(_png(1000, 1000), "image/png")
    res = await adetect_objects_full(llm, img)
    assert res.detections[0].label == "cadeira"
    assert res.cost == res.completion.cost and res.cost is not None
