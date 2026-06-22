"""Providers que falam o dialeto ``chat.completions`` da OpenAI (OpenAI e Groq).

Diferenças tratadas por flag:
- OpenAI tem o helper ``chat.completions.parse(response_format=Modelo)``.
- Groq não tem ``.parse``; usa ``response_format={"type":"json_schema",...}``.
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import classify
from ..message import AudioPart, Completion, ImagePart, Message, TextPart
from ..profiles import apply_profile
from .base import Provider


class _OpenAICompatible(Provider):
    sdk_module = "openai"
    sync_class = "OpenAI"
    async_class = "AsyncOpenAI"
    install_hint = "pip install openai"
    supports_parse_helper = True  # OpenAI sim; Groq não

    # --- construção dos clientes ---
    def _import(self, class_name: str) -> Any:
        try:
            module = __import__(self.sdk_module, fromlist=[class_name])
            return getattr(module, class_name)
        except ImportError as exc:  # pragma: no cover
            raise ImportError(f"Instale o SDK: {self.install_hint}") from exc

    def _build_client(self) -> Any:
        return self._import(self.sync_class)(api_key=self._resolve_api_key(), **self.client_kwargs)

    def _build_async_client(self) -> Any:
        return self._import(self.async_class)(api_key=self._resolve_api_key(), **self.client_kwargs)

    # --- tradução de mensagens (com vision) ---
    def _msg(self, m: Message) -> dict[str, Any]:
        if isinstance(m.content, str):
            return {"role": m.role, "content": m.content}
        parts: list[dict[str, Any]] = []
        for p in m.content:
            if isinstance(p, TextPart):
                parts.append({"type": "text", "text": p.text})
            elif isinstance(p, ImagePart):
                parts.append({"type": "image_url", "image_url": {"url": p.data_uri}})
        return {"role": m.role, "content": parts}

    # canonical -> nativo. top_k não existe no chat.completions da OpenAI/Groq.
    def _translate(self, params) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k == "top_k":
                continue
            out[k] = v
        return out

    def _kwargs(self, messages, params) -> dict[str, Any]:
        native = self._translate(params)
        native, _ = apply_profile(self.name, self.model, native)
        return {
            "model": self.model,
            "messages": [self._msg(m) for m in messages],
            **native,
        }

    def _completion(self, resp, parsed=None) -> Completion:
        msg = resp.choices[0].message
        usage = None
        if getattr(resp, "usage", None):
            usage = {
                "input_tokens": resp.usage.prompt_tokens,
                "output_tokens": resp.usage.completion_tokens,
            }
        return Completion(
            text=msg.content or "",
            model=self.model,
            provider=self.name,
            raw=resp,
            usage=usage,
            parsed=parsed,
        )

    def _json_schema_format(self, schema) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": schema.model_json_schema(),
            },
        }

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        kw = self._kwargs(messages, params)
        try:
            resp = self.client.chat.completions.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    async def acomplete(self, messages, **params) -> Completion:
        kw = self._kwargs(messages, params)
        try:
            resp = await self.aclient.chat.completions.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    # --- structured ---
    def parse(self, messages, schema, **params) -> Completion:
        kw = self._kwargs(messages, params)
        try:
            if self.supports_parse_helper:
                kw["response_format"] = schema
                resp = self.client.chat.completions.parse(**kw)
                return self._completion(resp, parsed=resp.choices[0].message.parsed)
            kw["response_format"] = self._json_schema_format(schema)
            resp = self.client.chat.completions.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        comp = self._completion(resp)
        comp.parsed = schema.model_validate_json(comp.text)
        return comp

    async def aparse(self, messages, schema, **params) -> Completion:
        kw = self._kwargs(messages, params)
        try:
            if self.supports_parse_helper:
                kw["response_format"] = schema
                resp = await self.aclient.chat.completions.parse(**kw)
                return self._completion(resp, parsed=resp.choices[0].message.parsed)
            kw["response_format"] = self._json_schema_format(schema)
            resp = await self.aclient.chat.completions.create(**kw)
        except Exception as e:
            raise classify(e, self.name) from e
        comp = self._completion(resp)
        comp.parsed = schema.model_validate_json(comp.text)
        return comp

    # --- streaming ---
    def stream(self, messages, **params) -> Iterator[str]:
        kw = self._kwargs(messages, params)
        kw["stream"] = True
        try:
            for chunk in self.client.chat.completions.create(**kw):
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            raise classify(e, self.name) from e

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        kw = self._kwargs(messages, params)
        kw["stream"] = True
        try:
            stream = await self.aclient.chat.completions.create(**kw)
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            raise classify(e, self.name) from e

    # --- transcrição de áudio (endpoint dedicado audio.transcriptions) ---
    def _audio_completion(self, resp) -> Completion:
        usage = None
        u = getattr(resp, "usage", None)
        if u is not None:  # gpt-4o-transcribe traz usage; whisper-1 não
            usage = {
                "input_tokens": getattr(u, "input_tokens", None) or getattr(u, "prompt_tokens", None),
                "output_tokens": getattr(u, "output_tokens", None) or getattr(u, "completion_tokens", None),
            }
        text = resp if isinstance(resp, str) else getattr(resp, "text", "") or ""
        return Completion(text=text, model=self.model, provider=self.name, raw=resp, usage=usage)

    def transcribe(self, audio: AudioPart, **opts) -> Completion:
        try:
            resp = self.client.audio.transcriptions.create(
                model=self.model,
                file=(audio.name, audio.data, audio.mime_type),
                **opts,
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._audio_completion(resp)

    async def atranscribe(self, audio: AudioPart, **opts) -> Completion:
        try:
            resp = await self.aclient.audio.transcriptions.create(
                model=self.model,
                file=(audio.name, audio.data, audio.mime_type),
                **opts,
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._audio_completion(resp)


class OpenAIProvider(_OpenAICompatible):
    name = "openai"
    env_key = "OPENAI_API_KEY"
    sdk_module = "openai"
    sync_class = "OpenAI"
    async_class = "AsyncOpenAI"
    install_hint = "pip install openai"
    supports_parse_helper = True


class GroqProvider(_OpenAICompatible):
    name = "groq"
    env_key = "GROQ_API_KEY"
    sdk_module = "groq"
    sync_class = "Groq"
    async_class = "AsyncGroq"
    install_hint = "pip install groq"
    supports_parse_helper = False
