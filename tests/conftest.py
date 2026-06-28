"""Fixtures e provider fake reutilizável (padrão descrito no CLAUDE.md)."""
from __future__ import annotations

import io

import pytest

from jangada_ai.message import Completion, Message
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register


class FakeProvider(Provider):
    """Provider que não chama rede; ecoa as mensagens recebidas para inspeção."""

    name = "fake"

    def _build_client(self):
        return None

    def _build_async_client(self):
        return None

    def _echo(self, messages: list[Message]) -> Completion:
        user = messages[-1]
        return Completion(text="ok", model=self.model, provider=self.name, raw=user.content)

    def complete(self, messages, **o):
        return self._echo(messages)

    async def acomplete(self, messages, **o):
        return self._echo(messages)

    def parse(self, messages, schema, **o):
        return self._echo(messages)

    async def aparse(self, messages, schema, **o):
        return self._echo(messages)

    def stream(self, messages, **o):
        yield "ok"

    async def astream(self, messages, **o):
        yield "ok"


@pytest.fixture(autouse=True)
def _register_fake():
    register("fake", lambda: FakeProvider)
    yield


@pytest.fixture(autouse=True)
def _no_price_network(monkeypatch):
    """Neutraliza o auto-refresh de preços (compute_cost) para a suíte não tocar a
    rede. Testes que querem exercitar o refresh re-habilitam explicitamente."""
    from jangada_ai import pricing
    monkeypatch.setenv("JANGADA_NO_PRICE_REFRESH", "1")
    monkeypatch.setattr(pricing, "_auto_refresh_started", True, raising=False)
    yield


@pytest.fixture
def xlsx_bytes():
    import openpyxl

    wb = openpyxl.Workbook()
    wb.active.title = "Vendas"
    wb.active.append(["produto", "qtd"])
    wb.active.append(["caneta", 10])
    ws2 = wb.create_sheet("Estoque")
    ws2.append(["item", "saldo"])
    ws2.append(["caneta", 3])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


@pytest.fixture
def docx_bytes():
    import docx

    doc = docx.Document()
    doc.add_paragraph("Olá mundo")
    doc.add_paragraph("Segunda linha")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


@pytest.fixture
def pdf_bytes():
    from pypdf import PdfWriter

    # PDF com uma página em branco -> sem camada de texto (simula escaneado)
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


CSV_BYTES = b"nome,idade\nAna,30\nBea,25\n"
