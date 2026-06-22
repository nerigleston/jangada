"""Provider Gemini (google-genai): texto, vision, streaming e structured via response_schema.

Async usa ``client.aio`` (espelha todos os métodos síncronos).
"""
from __future__ import annotations

import os
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import classify
from ..message import AudioPart, Completion, ImagePart, Message, TextPart
from ..profiles import apply_profile
from .base import Provider


class GeminiProvider(Provider):
    name = "gemini"
    env_key = "GEMINI_API_KEY"

    def _resolve_api_key(self) -> str | None:
        return super()._resolve_api_key() or os.environ.get("GOOGLE_API_KEY")

    def _build_client(self) -> Any:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Instale o SDK: pip install google-genai") from exc
        return genai.Client(api_key=self._resolve_api_key(), **self.client_kwargs)

    # google-genai tem um único Client; o async fica em client.aio
    def _build_async_client(self) -> Any:
        return self.client.aio

    @property
    def aclient(self) -> Any:
        return self.client.aio

    # --- tradução de mensagens (com vision) ---
    def _contents(self, messages):
        from google.genai import types

        contents = []
        for m in messages:
            if m.role == "system":
                continue
            role = "model" if m.role == "assistant" else "user"
            parts = []
            if isinstance(m.content, str):
                parts.append(types.Part(text=m.content))
            else:
                for p in m.content:
                    if isinstance(p, TextPart):
                        parts.append(types.Part(text=p.text))
                    elif isinstance(p, ImagePart):
                        parts.append(types.Part.from_bytes(data=p.data, mime_type=p.mime_type))
            contents.append(types.Content(role=role, parts=parts))
        return contents

    def _translate(self, params) -> dict[str, Any]:
        # canonical -> chaves do GenerateContentConfig
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None:
                continue
            if k == "max_tokens":
                out["max_output_tokens"] = v
            elif k == "stop":
                # GenerateContentConfig exige lista; o canônico aceita str|list
                out["stop_sequences"] = [v] if isinstance(v, str) else v
            else:
                out[k] = v  # temperature, top_p, top_k, seed passam direto
        return out

    def _config(self, messages, params, schema=None):
        from google.genai import types

        system = "\n\n".join(
            m.content for m in messages if m.role == "system" and isinstance(m.content, str)
        ) or None
        cfg = self._translate(params)
        if system:
            cfg["system_instruction"] = system
        if schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_schema"] = schema
        cfg, _ = apply_profile(self.name, self.model, cfg)
        return types.GenerateContentConfig(**cfg)

    def _completion(self, resp, parsed=None) -> Completion:
        usage = None
        meta = getattr(resp, "usage_metadata", None)
        if meta:
            usage = {
                "input_tokens": getattr(meta, "prompt_token_count", None),
                "output_tokens": getattr(meta, "candidates_token_count", None),
            }
        return Completion(
            text=resp.text or "", model=self.model, provider=self.name, raw=resp, usage=usage, parsed=parsed
        )

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params),
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    async def acomplete(self, messages, **params) -> Completion:
        try:
            resp = await self.aclient.models.generate_content(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params),
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    # --- structured ---
    def parse(self, messages, schema, **params) -> Completion:
        try:
            resp = self.client.models.generate_content(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params, schema=schema),
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp, parsed=resp.parsed)

    async def aparse(self, messages, schema, **params) -> Completion:
        try:
            resp = await self.aclient.models.generate_content(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params, schema=schema),
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp, parsed=resp.parsed)

    # --- streaming ---
    def stream(self, messages, **params) -> Iterator[str]:
        try:
            for chunk in self.client.models.generate_content_stream(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params),
            ):
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            raise classify(e, self.name) from e

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        try:
            stream = await self.aclient.models.generate_content_stream(
                model=self.model,
                contents=self._contents(messages),
                config=self._config(messages, params),
            )
            async for chunk in stream:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            raise classify(e, self.name) from e

    # --- transcrição de áudio (multimodal: áudio inline + instrução) ---
    def _audio_contents(self, audio: AudioPart, prompt: str):
        from google.genai import types

        return [
            types.Part.from_bytes(data=audio.data, mime_type=audio.mime_type),
            types.Part(text=prompt),
        ]

    def transcribe(self, audio: AudioPart, *, prompt: str | None = None, **opts) -> Completion:
        instrucao = prompt or "Transcreva o áudio em texto, sem comentários adicionais."
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=self._audio_contents(audio, instrucao)
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    async def atranscribe(self, audio: AudioPart, *, prompt: str | None = None, **opts) -> Completion:
        instrucao = prompt or "Transcreva o áudio em texto, sem comentários adicionais."
        try:
            resp = await self.aclient.models.generate_content(
                model=self.model, contents=self._audio_contents(audio, instrucao)
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)
