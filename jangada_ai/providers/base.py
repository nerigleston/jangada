"""Contrato base do provider: texto, streaming e structured output, sync e async."""
from __future__ import annotations

import asyncio
import inspect
import threading
import weakref
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import TruncatedError, UnsupportedError
from ..message import AudioPart, Completion, Message, StreamEvent


class Provider(ABC):
    name: str = "base"
    env_key: str | None = None

    # --- tools NATIVAS (server-side) — ver `native_tools.py` ---
    # Tipos canônicos que o adapter sabe traduzir (`web_search`, `code_execution`...).
    # Vazio = nenhum: `check_native_tools` levanta `UnsupportedError` claro, em vez
    # do adapter tropeçar num `NativeTool` que não conhece.
    native_tool_kinds: frozenset[str] = frozenset()
    # Aceita `native_tool(<este provider>, spec)` (payload nativo repassado cru)?
    native_tool_passthrough: bool = False
    # Nomes extras aceitos em `native_tool(provider=...)` além de `self.name`.
    native_tool_aliases: tuple[str, ...] = ()
    # `parse()` aceita tools nativas junto (a API permite structured output + built-in)?
    native_tools_with_parse: bool = False

    def _native_names(self) -> set[str]:
        return {self.name, *self.native_tool_aliases}

    def check_native_tools(self, tools: Any, *, method: str = "complete") -> None:
        """Valida as tools NATIVAS de uma chamada antes de ir ao SDK: tipo canônico
        não suportado, `native_tool()` de outro provider, ou `parse()` com tools
        nativas onde a API não permite → `UnsupportedError` com dica."""
        from ..native_tools import NativeTool

        natives = [t for t in (tools or []) if isinstance(t, NativeTool)]
        if not natives:
            return
        if method in ("parse", "aparse") and not self.native_tools_with_parse:
            raise UnsupportedError(
                f"{self.name} não aceita tools nativas junto com structured output "
                "(parse). Use complete(tools=[...]) e depois parse() sobre o texto.",
                provider=self.name)
        for t in natives:
            if t.kind == "native":
                if t.provider in self._native_names() and self.native_tool_passthrough:
                    continue
                if t.provider in self._native_names():
                    raise UnsupportedError(
                        f"'{self.name}' não aceita payload nativo de tool "
                        "(native_tool): a API não tem tools server-side.",
                        provider=self.name)
                raise UnsupportedError(
                    f"native_tool({t.provider!r}, ...) não se aplica ao provider "
                    f"'{self.name}' (o payload nativo só vale no provider indicado).",
                    provider=self.name)
            if t.kind not in self.native_tool_kinds:
                suportadas = ", ".join(sorted(self.native_tool_kinds)) or "nenhuma"
                raise UnsupportedError(
                    f"tool nativa '{t.kind}' não é suportada por '{self.name}' "
                    f"(suportadas aqui: {suportadas}). Use native_tool({self.name!r}, "
                    "<payload nativo>) se o SDK tiver algo equivalente.",
                    provider=self.name)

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
        # nome do modelo base para casar as regras de `profiles` quando `model`
        # não é o nome real (ex.: deployment da Azure). Não vai para o SDK.
        self.profile_model: str | None = client_kwargs.pop("profile_model", None)
        self.client_kwargs = client_kwargs
        self._client: Any = None
        self._aclient: Any = None
        self._client_lock = threading.Lock()

    def _lock(self) -> Any:
        # subclasses/fakes que não chamam super().__init__ ainda funcionam
        lock = self.__dict__.get("_client_lock")
        if lock is None:
            lock = self.__dict__.setdefault("_client_lock", threading.Lock())
        return lock

    # --- clientes nativos (lazy; double-checked lock p/ uso entre threads) ---
    @property
    def client(self) -> Any:
        if self._client is None:
            with self._lock():
                if self._client is None:
                    self._client = self._build_client()
                    self.__dict__["_client_owned"] = True
        return self._client

    @property
    def aclient(self) -> Any:
        self._check_loop()
        if self._aclient is None:
            # RLock não é preciso: _build_async_client pode ler self.client (Bedrock),
            # então construímos fora do lock e só publicamos sob ele.
            built = self._build_async_client()
            with self._lock():
                if self._aclient is None:
                    self._aclient = built
                    self.__dict__["_aclient_owned"] = True
        return self._aclient

    # --- clientes async x event loop ---
    def _check_loop(self) -> None:
        """Os clientes async dos SDKs (httpx/aiohttp) ficam presos ao event loop da
        1ª requisição. Se o loop mudou e o anterior já fechou (dois `asyncio.run`
        seguidos, ou `Graph.run`/`Agent.run` chamados de novo com o mesmo `LLM`),
        os clientes criados pela lib são refeitos no loop atual. Sem isso a 2ª
        chamada falhava com `RuntimeError: Event loop is closed`."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        ref = self.__dict__.get("_aclient_loop")
        if ref is not None:
            old = ref()
            if old is loop:
                return
            if old is not None and not old.is_closed():
                return  # outro loop ainda vivo (ex.: outra thread): não mexe
            self._drop_loop_clients()
        self.__dict__["_aclient_loop"] = weakref.ref(loop)

    def _drop_loop_clients(self) -> None:
        """Descarta os clientes async que a lib criou (refeitos no próximo uso).
        Cliente injetado pelo usuário ou por teste fica como está."""
        if self.__dict__.get("_aclient_owned"):
            self._aclient = None
            self.__dict__["_aclient_owned"] = False
        if self.__dict__.get("_aresp_client") is not None:
            self.__dict__["_aresp_client"] = None

    # --- ciclo de vida: fecha os clientes nativos (idempotente) ---
    def _owned_clients(self) -> list[Any]:
        """Clientes nativos que este provider mantém (subclasses com clientes
        extras — ex.: cliente da Responses API — podem estender)."""
        vistos: list[Any] = []
        for c in (self.__dict__.get("_client"), self.__dict__.get("_aclient")):
            if c is not None and all(c is not v for v in vistos):
                vistos.append(c)
        return vistos

    def _reset_clients(self) -> None:
        self._client = None
        self._aclient = None

    def close(self) -> None:
        """Fecha os clientes nativos sync (se tiverem `close()`). Clientes async
        só são fechados por `aclose()`; aqui eles são apenas descartados."""
        clients = self._owned_clients()
        self._reset_clients()
        for c in clients:
            fn = getattr(c, "close", None)
            if not callable(fn) or inspect.iscoroutinefunction(fn):
                continue
            try:
                res = fn()
                if inspect.isawaitable(res):  # close() async disfarçado: descarta
                    getattr(res, "close", lambda: None)()
            except Exception:  # fechar é best-effort
                pass

    async def aclose(self) -> None:
        """Fecha os clientes nativos sync e async (`aclose()`/`close()`)."""
        clients = self._owned_clients()
        self._reset_clients()
        for c in clients:
            fn = getattr(c, "aclose", None) or getattr(c, "close", None)
            if not callable(fn):
                continue
            try:
                res = fn()
                if inspect.isawaitable(res):
                    await res
            except Exception:  # fechar é best-effort
                pass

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

    # --- streaming com a resposta completa no fim (texto + tools + usage) ---
    # Padrão: chamada normal, entregue como um único pedaço de texto + "done".
    # Providers que conseguem montar a Completion final a partir do stream (com
    # tool calls e usage) sobrescrevem — os demais nunca perdem custo nem tools.
    def stream_events(self, messages: list[Message], **opts: Any) -> Iterator[StreamEvent]:
        comp = self.complete(messages, **opts)
        if comp.text:
            yield StreamEvent("text", text=comp.text)
        yield StreamEvent("done", completion=comp)

    async def astream_events(self, messages: list[Message], **opts: Any) -> AsyncIterator[StreamEvent]:
        comp = await self.acomplete(messages, **opts)
        if comp.text:
            yield StreamEvent("text", text=comp.text)
        yield StreamEvent("done", completion=comp)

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
