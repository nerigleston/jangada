"""Cliente unificado: params, retry+backoff, fallback, async, structured, vision, custo e debug."""
from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

from .debug import Debugger
from .errors import DEFAULT_FAILOVER, TRANSIENT, LLMError
from .message import Audio, AudioPart, Completion, Image, ImagePart, Message, TextPart
from .pricing import compute_cost
from .providers.registry import get_provider
from .template import Template

COMMON_PARAMS = ("temperature", "max_tokens", "top_p", "top_k", "stop", "seed")


def _as_audio(audio) -> AudioPart:
    """Normaliza caminho/AudioPart para AudioPart (bytes precisam vir via Audio)."""
    if isinstance(audio, AudioPart):
        return audio
    return Audio.from_path(audio)


def _tool_extra(tools, tool_choice) -> dict[str, Any]:
    """Monta os kwargs de ferramentas para o provider (só quando há tools)."""
    from .tools import normalize_tools

    norm = normalize_tools(tools)
    if not norm:
        return {}
    extra: dict[str, Any] = {"tools": norm}
    if tool_choice is not None:
        extra["tool_choice"] = tool_choice
    return extra


class LLM:
    """Ponto de entrada único. Veja o README para detalhes de cada recurso."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str | None = None,
        *,
        system: str | None = None,
        template_strict: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = 1024,
        top_p: float | None = None,
        top_k: int | None = None,
        stop: list[str] | str | None = None,
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
        fallbacks: list["LLM"] | None = None,
        retry_on: tuple[type[LLMError], ...] | None = None,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        backoff_max: float = 8.0,
        jitter: bool = True,
        backoff_on: tuple[type[LLMError], ...] | None = None,
        debug: bool = False,
        name: str | None = None,
        **client_kwargs: Any,
    ) -> None:
        self.provider_name = provider
        self.model = model
        self.system = system
        self.template_strict = template_strict
        self.name = name or model
        params: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "top_k": top_k,
            "stop": stop,
            "seed": seed,
            **(extra or {}),
        }
        self.params = {k: v for k, v in params.items() if v is not None}
        self.fallbacks: list[LLM] = list(fallbacks or [])
        self.retry_on: tuple[type[LLMError], ...] = tuple(retry_on) if retry_on else DEFAULT_FAILOVER
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.jitter = jitter
        self.backoff_on: tuple[type[LLMError], ...] = tuple(backoff_on) if backoff_on else TRANSIENT
        self.debug = Debugger(debug, self.name)
        self.provider = get_provider(provider)(model=model, api_key=api_key, **client_kwargs)

    # ----- mensagens / params -----
    def _render(self, text: str | None, variables: dict[str, Any]) -> str | None:
        if text is None:
            return None
        return Template(text, strict=self.template_strict).render(**variables) if variables else text

    def _messages(self, prompt, system, history, images, variables, files=None) -> list[Message]:
        sys = self._render(system if system is not None else self.system, variables)
        messages: list[Message] = []
        if sys:
            messages.append(Message("system", sys))
        if history:
            messages.extend(history)
        parts: list[Any] = []
        if files:
            from .files import to_part
            parts.extend(to_part(f) for f in files)
        if images:
            for img in images:
                parts.append(img if isinstance(img, ImagePart) else Image.from_path(img))
        # prompt=None (sem files/images) => continua só do histórico (loops de tools/agente)
        if prompt is None and not parts:
            return messages
        rendered = self._render(prompt, variables) or ""
        if parts:
            messages.append(Message("user", [TextPart(rendered), *parts]))
        else:
            messages.append(Message("user", rendered))
        return messages

    def _call_params(self, overrides: dict[str, Any] | None) -> dict[str, Any]:
        merged = dict(self.params)
        if overrides:
            merged.update({k: v for k, v in overrides.items() if v is not None})
        return merged

    def _backoff(self, attempt: int) -> float:
        delay = min(self.backoff_base * (2 ** attempt), self.backoff_max)
        if self.jitter:
            delay *= 0.5 + random.random()  # 0.5x..1.5x
        return delay

    def _candidates(self) -> list["LLM"]:
        return [self, *self.fallbacks]

    @staticmethod
    def _finalize(comp: Completion) -> Completion:
        comp.cost = compute_cost(comp.model, comp.usage)
        return comp

    # ----- runners (retry+backoff por candidato, depois fallback) -----
    def _run(self, method: str, messages, params, **extra) -> Completion:
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    comp = getattr(cand.provider, method)(messages, **{**call_params, **extra})
                    self._finalize(comp)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    return comp
                except LLMError as e:
                    err = e
                    if isinstance(e, cand.backoff_on) and attempt < cand.max_retries:
                        delay = cand._backoff(attempt)
                        self.debug.retry(e, attempt + 1, delay)
                        time.sleep(delay)
                        continue
                    break
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise last  # type: ignore[misc]

    async def _arun(self, method: str, messages, params, **extra) -> Completion:
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    comp = await getattr(cand.provider, method)(messages, **{**call_params, **extra})
                    self._finalize(comp)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    return comp
                except LLMError as e:
                    err = e
                    if isinstance(e, cand.backoff_on) and attempt < cand.max_retries:
                        delay = cand._backoff(attempt)
                        self.debug.retry(e, attempt + 1, delay)
                        await asyncio.sleep(delay)
                        continue
                    break
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise last  # type: ignore[misc]

    # ----- transcrição de áudio (retry+backoff por candidato, depois fallback) -----
    def _run_audio(self, method: str, audio, opts: dict) -> Completion:
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            self.debug.start(cand.provider_name, cand.model, [f"<audio: {audio.name}>"], opts)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    comp = getattr(cand.provider, method)(audio, **opts)
                    self._finalize(comp)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    return comp
                except LLMError as e:
                    err = e
                    if isinstance(e, cand.backoff_on) and attempt < cand.max_retries:
                        delay = cand._backoff(attempt)
                        self.debug.retry(e, attempt + 1, delay)
                        time.sleep(delay)
                        continue
                    break
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise last  # type: ignore[misc]

    async def _arun_audio(self, method: str, audio, opts: dict) -> Completion:
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            self.debug.start(cand.provider_name, cand.model, [f"<audio: {audio.name}>"], opts)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    comp = await getattr(cand.provider, method)(audio, **opts)
                    self._finalize(comp)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    return comp
                except LLMError as e:
                    err = e
                    if isinstance(e, cand.backoff_on) and attempt < cand.max_retries:
                        delay = cand._backoff(attempt)
                        self.debug.retry(e, attempt + 1, delay)
                        await asyncio.sleep(delay)
                        continue
                    break
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise last  # type: ignore[misc]

    def transcribe(self, audio, **opts) -> Completion:
        """Transcreve áudio para texto. `audio` é caminho, bytes (via Audio) ou AudioPart.

        Suportado em OpenAI e Groq (endpoint dedicado) e Gemini (multimodal).
        O Anthropic não suporta áudio na API — levanta `UnsupportedError`.
        Opções extras (`language`, `prompt`, `response_format`, ...) vão direto
        ao provider quando ele as aceita.
        """
        return self._run_audio("transcribe", _as_audio(audio), opts)

    async def atranscribe(self, audio, **opts) -> Completion:
        """Versão async de :meth:`transcribe`."""
        return await self._arun_audio("atranscribe", _as_audio(audio), opts)

    # ----- embeddings -----
    def embed(self, texts, *, task: str | None = None, **opts):
        """Gera embeddings. `texts` pode ser uma string (retorna um vetor) ou uma
        lista (retorna a lista de vetores). `task`: "document" ao indexar,
        "query" ao buscar (usado pelo Gemini; ignorado pela OpenAI).

        Suportado em OpenAI e Gemini. Anthropic/Groq levantam `UnsupportedError`.
        """
        single = isinstance(texts, str)
        vetores = self.provider.embed([texts] if single else list(texts), task=task, **opts)
        return vetores[0] if single else vetores

    async def aembed(self, texts, *, task: str | None = None, **opts):
        """Versão async de :meth:`embed`."""
        single = isinstance(texts, str)
        vetores = await self.provider.aembed([texts] if single else list(texts), task=task, **opts)
        return vetores[0] if single else vetores

    # ----- texto -----
    def complete(self, prompt, *, system=None, history=None, images=None, files=None,
                 tools=None, tool_choice=None, mcp_servers=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        extra = _tool_extra(tools, tool_choice)
        if mcp_servers:
            extra["mcp_servers"] = list(mcp_servers)
        return self._run("complete", messages, params, **extra)

    async def acomplete(self, prompt, *, system=None, history=None, images=None, files=None,
                        tools=None, tool_choice=None, mcp_servers=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        extra = _tool_extra(tools, tool_choice)
        if mcp_servers:
            extra["mcp_servers"] = list(mcp_servers)
        return await self._arun("acomplete", messages, params, **extra)

    # ----- structured -----
    def parse(self, prompt, schema, *, system=None, history=None, images=None, files=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        return self._run("parse", messages, params, schema=schema)

    async def aparse(self, prompt, schema, *, system=None, history=None, images=None, files=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        return await self._arun("aparse", messages, params, schema=schema)

    # ----- streaming (retry+fallback antes do 1º token) -----
    def stream(self, prompt, *, system=None, history=None, images=None, files=None, params=None, **variables) -> Iterator[str]:
        messages = self._messages(prompt, system, history, images, variables, files)
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                try:
                    gen = cand.provider.stream(messages, **call_params)
                    first = next(gen)
                except StopIteration:
                    return iter(())
                except LLMError as e:
                    err = e
                    if isinstance(e, cand.backoff_on) and attempt < cand.max_retries:
                        delay = cand._backoff(attempt)
                        self.debug.retry(e, attempt + 1, delay)
                        time.sleep(delay)
                        continue
                    break
                else:
                    def chained(first=first, gen=gen):
                        yield first
                        yield from gen
                        self.debug.note("stream concluído")
                    return chained()
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise last  # type: ignore[misc]

    async def astream(self, prompt, *, system=None, history=None, images=None, files=None, params=None, **variables) -> AsyncIterator[str]:
        messages = self._messages(prompt, system, history, images, variables, files)
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            produced = False
            for attempt in range(cand.max_retries + 1):
                agen = cand.provider.astream(messages, **call_params)
                try:
                    first = await agen.__anext__()
                except StopAsyncIteration:
                    return
                except LLMError as e:
                    err = e
                    if isinstance(e, cand.backoff_on) and attempt < cand.max_retries:
                        delay = cand._backoff(attempt)
                        self.debug.retry(e, attempt + 1, delay)
                        await asyncio.sleep(delay)
                        continue
                    break
                else:
                    produced = True
                    yield first
                    async for token in agen:
                        yield token
                    self.debug.note("stream concluído")
                    return
            if produced:
                return
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise last  # type: ignore[misc]

    # ----- helpers -----
    def with_fallback(self, *llms: "LLM") -> "LLM":
        clone = LLM.__new__(LLM)
        clone.__dict__ = dict(self.__dict__)
        clone.fallbacks = [*self.fallbacks, *llms]
        return clone

    def with_params(self, **overrides: Any) -> "LLM":
        clone = LLM.__new__(LLM)
        clone.__dict__ = dict(self.__dict__)
        clone.params = {**self.params, **{k: v for k, v in overrides.items() if v is not None}}
        return clone

    def __call__(self, prompt: str, **kwargs: Any) -> str:
        return self.complete(prompt, **kwargs).text

    def __repr__(self) -> str:  # pragma: no cover
        fb = f", fallbacks={len(self.fallbacks)}" if self.fallbacks else ""
        return f"LLM({self.provider_name!r}, {self.model!r}{fb})"
