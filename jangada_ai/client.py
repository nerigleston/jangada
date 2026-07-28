"""Cliente unificado: params, retry+backoff, fallback, async, structured, vision, custo e debug."""
from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

from pydantic import ValidationError as _PydValidationError

from .cache import cache_method, is_cacheable
from .debug import Debugger
from .errors import DEFAULT_FAILOVER, TRANSIENT, GuardrailError, LLMError, classify
from .message import Audio, AudioPart, Completion, Image, ImagePart, Message, TextPart
from .observability import auto_report, detect_capabilities
from .pricing import compute_cost
from .providers.registry import get_provider
from .template import Template

COMMON_PARAMS = ("temperature", "max_tokens", "top_p", "top_k", "stop", "seed")
DEFAULT_MAX_TOKENS = 8192


def _as_audio(audio) -> AudioPart:
    """Normaliza caminho/AudioPart para AudioPart (bytes precisam vir via Audio)."""
    if isinstance(audio, AudioPart):
        return audio
    return Audio.from_path(audio)


_INPUT_MAX = 20_000  # corta conteúdos enormes (docs extraídos) antes de enviar
_TOOL_PART_MAX = 2_000  # teto por args/resultado de ferramenta (dado pode ser grande)


def _compact(obj: Any, limit: int = _TOOL_PART_MAX) -> str:
    """Serializa args/resultado de ferramenta em texto curto p/ a observabilidade."""
    if not isinstance(obj, str):
        try:
            import json

            obj = json.dumps(obj, ensure_ascii=False, default=str)
        except Exception:
            obj = str(obj)
    return obj if len(obj) <= limit else obj[:limit] + "…"


def _summarize_input(messages) -> list[dict[str, str]] | None:
    """Serializa as mensagens enviadas ao modelo para registrar como `input` na
    observabilidade — lista de {role, content} em texto. Defensivo: nunca quebra."""
    try:
        out: list[dict[str, str]] = []
        for m in messages:
            content = getattr(m, "content", None)
            if isinstance(content, str):
                text = content
            else:
                parts = []
                for p in content or []:
                    kind = getattr(p, "type", None)
                    if kind == "text":
                        parts.append(getattr(p, "text", ""))
                    elif kind == "image":
                        parts.append("[imagem]")
                    elif kind == "tool_call":
                        name = getattr(p, "name", "")
                        args = getattr(p, "args", None)
                        parts.append(
                            f"[tool_call {name} {_compact(args)}]" if args else f"[tool_call {name}]"
                        )
                    elif kind == "tool_result":
                        err = " erro" if getattr(p, "is_error", False) else ""
                        res = getattr(p, "content", "")
                        parts.append(f"[tool_result{err}] {_compact(res)}" if res != "" else f"[tool_result{err}]")
                text = "\n".join(parts)
            if len(text) > _INPUT_MAX:
                text = text[:_INPUT_MAX] + "…(truncado)"
            out.append({"role": getattr(m, "role", "user"), "content": text})
        return out or None
    except Exception:
        return None


def _summarize_embedding_input(texts: list[str]) -> list[str]:
    """Limita o conteúdo de embeddings enviado à observabilidade."""
    remaining = _INPUT_MAX
    out: list[str] = []
    for text in texts:
        text = str(text)
        if remaining <= 0:
            out.append("…(truncado)")
            break
        if len(text) > remaining:
            out.append(text[:remaining] + "…(truncado)")
            break
        out.append(text)
        remaining -= len(text)
    return out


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
        max_tokens: int | None = DEFAULT_MAX_TOKENS,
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
        guardrails: list | None = None,
        cache: Any = None,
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
        self.guardrails = list(guardrails or [])
        self.cache = cache  # Cache opcional (exact/semântico) — consultado em _run/_arun
        self._guarding = False  # reentrância: o judge não dispara guardrails de novo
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
                # (rótulo, imagem): intercala TextPart(rótulo) + imagem, p/ rotular
                # cada recorte sem precisar montar Message à mão.
                if isinstance(img, tuple):
                    label, item = img
                    if label:
                        parts.append(TextPart(label if isinstance(label, str) else str(label)))
                    parts.append(item if isinstance(item, ImagePart) else Image.from_path(item))
                else:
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

    # ----- guardrails (input antes do modelo; output depois da resposta) -----
    def _refusal(self, message: str, reason: str) -> Completion:
        """Completion de recusa (curto-circuito do guardrail) — sem custo/usage."""
        self.debug.note(f"guardrail bloqueou: {reason}")
        return Completion(text=message, model=self.model, provider=self.provider_name,
                          raw={"guardrail": reason}, usage=None)

    def _guard_input(self, messages) -> Completion | None:
        if not self.guardrails or self._guarding:
            return None
        self._guarding = True
        try:
            for g in self.guardrails:
                r = g.check_input(messages, self)
                if not r.ok:
                    if g.raise_on_block:
                        raise GuardrailError(r.reason or "entrada barrada", provider=self.provider_name)
                    return self._refusal(g.message, r.reason)
        finally:
            self._guarding = False
        return None

    def _guard_output(self, comp: Completion) -> Completion:
        if not self.guardrails or self._guarding:
            return comp
        self._guarding = True
        try:
            for g in self.guardrails:
                r = g.check_output(comp, self)
                if not r.ok:
                    if g.raise_on_block:
                        raise GuardrailError(r.reason or "saída barrada", provider=self.provider_name)
                    return self._refusal(g.message, r.reason)
        finally:
            self._guarding = False
        return comp

    async def _aguard_input(self, messages) -> Completion | None:
        if not self.guardrails or self._guarding:
            return None
        self._guarding = True
        try:
            for g in self.guardrails:
                r = await g.acheck_input(messages, self)
                if not r.ok:
                    if g.raise_on_block:
                        raise GuardrailError(r.reason or "entrada barrada", provider=self.provider_name)
                    return self._refusal(g.message, r.reason)
        finally:
            self._guarding = False
        return None

    async def _aguard_output(self, comp: Completion) -> Completion:
        if not self.guardrails or self._guarding:
            return comp
        self._guarding = True
        try:
            for g in self.guardrails:
                r = await g.acheck_output(comp, self)
                if not r.ok:
                    if g.raise_on_block:
                        raise GuardrailError(r.reason or "saída barrada", provider=self.provider_name)
                    return self._refusal(g.message, r.reason)
        finally:
            self._guarding = False
        return comp

    # ----- runners (retry+backoff por candidato, depois fallback) -----
    @staticmethod
    def _ensure_parsed(method: str, comp: Completion, extra: dict) -> Completion:
        """Garante `comp.parsed` no `parse()`: alguns SDKs deixam `parsed=None`
        mesmo com JSON válido em `.text` — então valida o texto pelo schema.
        Se o JSON não casar, levanta `ValidationError` (vira failover no _run)."""
        if cache_method(method) != "parse":
            return comp
        schema = extra.get("schema")
        if schema is not None and getattr(comp, "parsed", None) is None:
            text = getattr(comp, "text", None)
            if text:
                comp.parsed = schema.model_validate_json(text)
        return comp

    def _run(self, method: str, messages, params, *, caps=None, **extra) -> Completion:
        refusal = self._guard_input(messages)
        if refusal is not None:
            return refusal
        scope = None
        if self.cache is not None and is_cacheable(method, extra):
            scope = (self.provider_name, self.model, self._call_params(params))
            hit = self.cache.get(cache_method(method), messages, scope)
            if hit is not None:
                self.debug.note("cache hit")
                return hit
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
                    comp = self._ensure_parsed(method, comp, extra)
                    self._finalize(comp)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    guarded = self._guard_output(comp)
                    if scope is not None and i == 0 and guarded is comp:
                        self.cache.set(cache_method(method), messages, scope, guarded)
                    if not getattr(self, "_guarding", False):
                        auto_report(
                            guarded,
                            latency_ms=int((time.perf_counter() - t0) * 1000),
                            capabilities=caps,
                            name=method,
                            input=_summarize_input(messages),
                        )
                    return guarded
                except (LLMError, _PydValidationError) as e:
                    # JSON fora do schema -> OutputValidationError (entra no failover)
                    e = e if isinstance(e, LLMError) else classify(e, cand.provider_name)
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

    async def _arun(self, method: str, messages, params, *, caps=None, **extra) -> Completion:
        refusal = await self._aguard_input(messages)
        if refusal is not None:
            return refusal
        scope = None
        if self.cache is not None and is_cacheable(method, extra):
            scope = (self.provider_name, self.model, self._call_params(params))
            hit = await self.cache.aget(cache_method(method), messages, scope)
            if hit is not None:
                self.debug.note("cache hit")
                return hit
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
                    comp = self._ensure_parsed(method, comp, extra)
                    self._finalize(comp)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    guarded = await self._aguard_output(comp)
                    if scope is not None and i == 0 and guarded is comp:
                        await self.cache.aset(cache_method(method), messages, scope, guarded)
                    if not getattr(self, "_guarding", False):
                        auto_report(
                            guarded,
                            latency_ms=int((time.perf_counter() - t0) * 1000),
                            capabilities=caps,
                            name=method,
                            input=_summarize_input(messages),
                        )
                    return guarded
                except (LLMError, _PydValidationError) as e:
                    e = e if isinstance(e, LLMError) else classify(e, cand.provider_name)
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
    def embed(self, texts, *, task: str | None = None, batch_size: int = 100, **opts):
        """Gera embeddings. `texts` pode ser uma string (retorna um vetor) ou uma
        lista (retorna a lista de vetores). `task`: "document" ao indexar,
        "query" ao buscar (usado pelo Gemini; ignorado pela OpenAI).

        `batch_size` (1..100): quantos textos por requisição. Só o **Gemini** usa
        — a API dele aceita no máximo 100 por `BatchEmbedContents`, então listas
        maiores são fatiadas nesse tamanho (padrão 100). OpenAI/Azure/OpenRouter
        ignoram (não têm esse limite). Valores fora de 1..100 levantam `ValueError`.

        Suportado em OpenAI e Gemini. Anthropic/Groq levantam `UnsupportedError`.
        """
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        t0 = time.perf_counter()
        vetores = self.provider.embed(items, task=task, batch_size=batch_size, **opts)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        usage = getattr(vetores, "usage", None)
        dimensions = len(vetores[0]) if vetores else 0
        auto_report(
            Completion(
                text=f"{len(vetores)} embedding(s), {dimensions} dimensions",
                model=self.model, provider=self.provider_name,
                raw=getattr(vetores, "raw", None), usage=usage,
                cost=compute_cost(self.model, usage),
            ),
            latency_ms=latency_ms, capabilities=["embeddings"], name="embed",
            input=_summarize_embedding_input(items),
            output=[list(vector) for vector in vetores],
        )
        return vetores[0] if single else vetores

    async def aembed(self, texts, *, task: str | None = None, batch_size: int = 100, **opts):
        """Versão async de :meth:`embed`."""
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        t0 = time.perf_counter()
        vetores = await self.provider.aembed(items, task=task, batch_size=batch_size, **opts)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        usage = getattr(vetores, "usage", None)
        dimensions = len(vetores[0]) if vetores else 0
        auto_report(
            Completion(
                text=f"{len(vetores)} embedding(s), {dimensions} dimensions",
                model=self.model, provider=self.provider_name,
                raw=getattr(vetores, "raw", None), usage=usage,
                cost=compute_cost(self.model, usage),
            ),
            latency_ms=latency_ms, capabilities=["embeddings"], name="aembed",
            input=_summarize_embedding_input(items),
            output=[list(vector) for vector in vetores],
        )
        return vetores[0] if single else vetores

    # ----- OCR / Document AI -----
    def ocr(self, source, *, pages=None, include_images: bool = False, **opts):
        """Extrai texto (markdown), imagens e bounding boxes de um documento.

        `source` pode ser uma URL, caminho de arquivo, bytes, um `ImagePart` ou um
        dict no formato `document` da API. `pages` limita as páginas (lista de
        índices, base 0); `include_images=True` retorna o base64 das imagens.
        Retorna um `OCRResult` (`.text` = markdown de todas as páginas; `.pages`).

        Suportado só na Mistral (`mistral-ocr-latest`). Outros providers levantam
        `UnsupportedError`.
        """
        return self.provider.ocr(source, pages=pages, include_images=include_images, **opts)

    async def aocr(self, source, *, pages=None, include_images: bool = False, **opts):
        """Versão async de :meth:`ocr`."""
        return await self.provider.aocr(
            source, pages=pages, include_images=include_images, **opts)

    # ----- texto -----
    def complete(self, prompt, *, system=None, history=None, images=None, files=None,
                 tools=None, tool_choice=None, mcp_servers=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        extra = _tool_extra(tools, tool_choice)
        if mcp_servers:
            extra["mcp_servers"] = list(mcp_servers)
        caps = detect_capabilities(
            method="complete", images=images, files=files, tools=tools,
            mcp_servers=mcp_servers, guardrails=self.guardrails,
        )
        return self._run("complete", messages, params, caps=caps, **extra)

    async def acomplete(self, prompt, *, system=None, history=None, images=None, files=None,
                        tools=None, tool_choice=None, mcp_servers=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        extra = _tool_extra(tools, tool_choice)
        if mcp_servers:
            extra["mcp_servers"] = list(mcp_servers)
        caps = detect_capabilities(
            method="acomplete", images=images, files=files, tools=tools,
            mcp_servers=mcp_servers, guardrails=self.guardrails,
        )
        return await self._arun("acomplete", messages, params, caps=caps, **extra)

    # ----- structured -----
    def parse(self, prompt, schema, *, system=None, history=None, images=None, files=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        caps = detect_capabilities(method="parse", images=images, files=files, guardrails=self.guardrails)
        return self._run("parse", messages, params, caps=caps, schema=schema)

    async def aparse(self, prompt, schema, *, system=None, history=None, images=None, files=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        caps = detect_capabilities(method="aparse", images=images, files=files, guardrails=self.guardrails)
        return await self._arun("aparse", messages, params, caps=caps, schema=schema)

    # ----- streaming (retry+fallback antes do 1º token) -----
    def stream(self, prompt, *, system=None, history=None, images=None, files=None, params=None, **variables) -> Iterator[str]:
        messages = self._messages(prompt, system, history, images, variables, files)
        refusal = self._guard_input(messages)  # guard de output não se aplica a stream
        if refusal is not None:
            return iter((refusal.text,))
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
        refusal = await self._aguard_input(messages)  # guard de output não se aplica a stream
        if refusal is not None:
            yield refusal.text
            return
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
