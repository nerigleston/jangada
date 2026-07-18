"""Contrato base do provider: texto, streaming e structured output, sync e async."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import TruncatedError, UnsupportedError
from ..message import AudioPart, Completion, Message


class Provider(ABC):
    name: str = "base"
    env_key: str | None = None

    @staticmethod
    def _check_truncation(comp: Completion, provider: str) -> None:
        """Levanta `TruncatedError` quando a resposta foi cortada por `max_tokens`
        (`finish_reason == "length"`). Chamado em `parse`/`aparse` ANTES de validar
        o JSON — assim o usuário recebe um erro claro ("aumente max_tokens") em vez
        do `ValidationError` confuso do Pydantic sobre um JSON cortado no meio."""
        if comp.finish_reason == "length":
            out = (comp.usage or {}).get("output_tokens")
            onde = f" em {out} tokens de saída" if out else ""
            raise TruncatedError(
                f"resposta truncada{onde}: o modelo atingiu max_tokens antes de "
                "fechar o JSON. Aumente max_tokens (ex.: params={'max_tokens': 8192}).",
                provider=provider,
            )

    def __init__(self, model: str, api_key: str | None = None, **client_kwargs: Any) -> None:
        self.model = model
        self.api_key = api_key
        self.client_kwargs = client_kwargs
        self._client: Any = None
        self._aclient: Any = None

    # --- clientes nativos (lazy) ---
    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = self._build_client()
        return self._client

    @property
    def aclient(self) -> Any:
        if self._aclient is None:
            self._aclient = self._build_async_client()
        return self._aclient

    def _resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        import os

        return os.environ.get(self.env_key) if self.env_key else None

    @abstractmethod
    def _build_client(self) -> Any: ...

    @abstractmethod
    def _build_async_client(self) -> Any: ...

    # --- texto ---
    @abstractmethod
    def complete(self, messages: list[Message], **opts: Any) -> Completion: ...

    @abstractmethod
    async def acomplete(self, messages: list[Message], **opts: Any) -> Completion: ...

    # --- structured output (schema = classe Pydantic BaseModel) ---
    @abstractmethod
    def parse(self, messages: list[Message], schema: Any, **opts: Any) -> Completion: ...

    @abstractmethod
    async def aparse(self, messages: list[Message], schema: Any, **opts: Any) -> Completion: ...

    # --- streaming (texto incremental) ---
    @abstractmethod
    def stream(self, messages: list[Message], **opts: Any) -> Iterator[str]: ...

    @abstractmethod
    def astream(self, messages: list[Message], **opts: Any) -> AsyncIterator[str]: ...

    # --- transcrição de áudio (capacidade opcional; nem todo provider suporta) ---
    def transcribe(self, audio: AudioPart, **opts: Any) -> Completion:
        raise UnsupportedError(
            f"O provider '{self.name}' não suporta transcrição de áudio.",
            provider=self.name,
        )

    async def atranscribe(self, audio: AudioPart, **opts: Any) -> Completion:
        raise UnsupportedError(
            f"O provider '{self.name}' não suporta transcrição de áudio.",
            provider=self.name,
        )

    # --- embeddings (capacidade opcional; só OpenAI e Gemini suportam) ---
    def embed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts: Any,
    ) -> list[list[float]]:
        raise UnsupportedError(
            f"O provider '{self.name}' não gera embeddings.", provider=self.name,
        )

    async def aembed(
        self, texts: list[str], *, task: str | None = None,
        batch_size: int | None = None, **opts: Any,
    ) -> list[list[float]]:
        raise UnsupportedError(
            f"O provider '{self.name}' não gera embeddings.", provider=self.name,
        )

    # --- OCR / Document AI (capacidade opcional; só Mistral suporta hoje) ---
    def ocr(self, source: Any, **opts: Any) -> Any:
        raise UnsupportedError(
            f"O provider '{self.name}' não faz OCR.", provider=self.name,
        )

    async def aocr(self, source: Any, **opts: Any) -> Any:
        raise UnsupportedError(
            f"O provider '{self.name}' não faz OCR.", provider=self.name,
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{self.__class__.__name__} model={self.model!r}>"
