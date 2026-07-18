"""Provider Mistral (SDK oficial ``mistralai``): texto, vision, streaming,
structured output (helper ``chat.parse``), function calling e embeddings.

O ``mistralai`` tem um único cliente ``Mistral`` que expõe tanto os métodos
síncronos (``chat.complete``/``chat.stream``/``embeddings.create``) quanto os
assíncronos (``chat.complete_async``/``chat.stream_async``) — por isso o cliente
async reusa a mesma instância (espelha a abordagem do Gemini com ``client.aio``).

A API de mensagens segue o dialeto da OpenAI (``role``/``content``, ``tool_calls``
com ``function.arguments`` em JSON-string), mas usamos o SDK nativo em vez do
``openai`` apontado para o ``base_url`` da Mistral.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import pathlib
from collections.abc import AsyncIterator, Iterator
from typing import Any

from ..errors import UnsupportedError, classify
from ..message import (
    AudioPart,
    Completion,
    EmbeddingResult,
    ImagePart,
    Message,
    OCRImage,
    OCRPage,
    OCRResult,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
)
from ..profiles import apply_profile
from .base import Provider


class MistralProvider(Provider):
    name = "mistral"
    env_key = "MISTRAL_API_KEY"

    # --- construção do cliente (lazy, import dentro do método) ---
    @staticmethod
    def _mistral_class() -> Any:
        # mistralai>=2 expõe `from mistralai.client import Mistral`; a v1 (e o
        # re-export da v2) expõem `from mistralai import Mistral`. Tentamos o
        # caminho compatível com as duas versões primeiro.
        try:
            from mistralai import Mistral

            return Mistral
        except ImportError:
            try:
                from mistralai.client import Mistral  # mistralai>=2

                return Mistral
            except ImportError as exc:  # pragma: no cover
                raise ImportError('Instale: pip install "jangada-ai[mistral]"') from exc

    def _build_client(self) -> Any:
        return self._mistral_class()(api_key=self._resolve_api_key(), **self.client_kwargs)

    # O SDK da Mistral tem um único client com métodos sync e *_async — reusa.
    def _build_async_client(self) -> Any:
        return self.client

    @property
    def aclient(self) -> Any:
        return self.client

    # --- tradução de mensagens (com vision e tools) ---
    def _msgs(self, messages) -> list[dict[str, Any]]:
        """Traduz a lista de mensagens para o formato chat da Mistral (dialeto
        OpenAI): resultado de ferramenta vira N mensagens ``role='tool'``."""
        out: list[dict[str, Any]] = []
        for m in messages:
            if isinstance(m.content, str):
                out.append({"role": m.role, "content": m.content})
                continue
            # resultados de ferramenta -> uma msg role='tool' por tool_call_id
            if any(isinstance(p, ToolResultPart) for p in m.content):
                for p in m.content:
                    if isinstance(p, ToolResultPart):
                        out.append({"role": "tool", "tool_call_id": p.tool_call_id,
                                    "content": p.content})
                continue
            # assistant com tool calls (e texto opcional)
            tool_calls = [p for p in m.content if isinstance(p, ToolCallPart)]
            if tool_calls:
                texto = "".join(p.text for p in m.content if isinstance(p, TextPart))
                out.append({
                    "role": "assistant",
                    "content": texto or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function",
                         "function": {"name": tc.name,
                                      "arguments": json.dumps(tc.args, ensure_ascii=False)}}
                        for tc in tool_calls
                    ],
                })
                continue
            # conteúdo multimodal (texto + imagem). Mistral (Pixtral) usa
            # chunks {"type": "image_url", "image_url": "<data uri>"}.
            parts: list[dict[str, Any]] = []
            for p in m.content:
                if isinstance(p, TextPart):
                    parts.append({"type": "text", "text": p.text})
                elif isinstance(p, ImagePart):
                    parts.append({"type": "image_url", "image_url": p.data_uri})
            out.append({"role": m.role, "content": parts})
        return out

    def _format_tools(self, tools) -> list[dict[str, Any]]:
        return [
            {"type": "function",
             "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in tools
        ]

    # canonical -> nativo. Mistral não tem top_k; usa `random_seed` (não `seed`).
    def _translate(self, params) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in params.items():
            if v is None or k in ("top_k", "tools", "tool_choice", "mcp_servers"):
                continue
            if k == "seed":
                out["random_seed"] = v
            else:
                out[k] = v  # temperature, max_tokens, top_p, stop passam direto
        return out

    def _kwargs(self, messages, params) -> dict[str, Any]:
        native = self._translate(params)
        native, _ = apply_profile(self.name, self.model, native)
        kw: dict[str, Any] = {
            "model": self.model,
            "messages": self._msgs(messages),
            **native,
        }
        if params.get("tools"):
            kw["tools"] = self._format_tools(params["tools"])
            if params.get("tool_choice") is not None:
                tc = params["tool_choice"]
                kw["tool_choice"] = (
                    {"type": "function", "function": {"name": tc}}
                    if tc not in ("auto", "none", "any", "required") else tc
                )
        return kw

    def _guard_mcp(self, params) -> None:
        if params.get("mcp_servers"):
            raise UnsupportedError(
                "MCP server-side não é suportado no provider 'mistral'. Use os "
                "conectores nativos da Mistral diretamente, ou Anthropic/OpenAI/Groq "
                "para MCP remoto por URL.", provider=self.name)

    @staticmethod
    def _text_of(content: Any) -> str:
        """content pode ser str ou lista de chunks; extrai o texto."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            partes = []
            for c in content:
                t = getattr(c, "text", None)
                if t is None and isinstance(c, dict):
                    t = c.get("text")
                if t:
                    partes.append(t)
            return "".join(partes)
        return content or ""

    def _completion(self, resp, parsed=None) -> Completion:
        choice = resp.choices[0]
        msg = choice.message
        usage = None
        u = getattr(resp, "usage", None)
        if u is not None:
            usage = {
                "input_tokens": getattr(u, "prompt_tokens", None),
                "output_tokens": getattr(u, "completion_tokens", None),
            }
        tool_calls = []
        for tc in getattr(msg, "tool_calls", None) or []:
            raw_args = tc.function.arguments
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args or "{}")
                except (json.JSONDecodeError, TypeError):
                    args = {}
            else:
                args = raw_args or {}
            tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args))
        return Completion(
            text=self._text_of(getattr(msg, "content", "")),
            model=self.model,
            provider=self.name,
            raw=resp,
            usage=usage,
            parsed=parsed,
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None),  # "stop"/"length"/"tool_calls"
        )

    # --- texto ---
    def complete(self, messages, **params) -> Completion:
        self._guard_mcp(params)
        try:
            resp = self.client.chat.complete(**self._kwargs(messages, params))
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    async def acomplete(self, messages, **params) -> Completion:
        self._guard_mcp(params)
        try:
            resp = await self.aclient.chat.complete_async(**self._kwargs(messages, params))
        except Exception as e:
            raise classify(e, self.name) from e
        return self._completion(resp)

    # --- structured (helper nativo chat.parse, aceita Pydantic direto) ---
    def parse(self, messages, schema, **params) -> Completion:
        try:
            resp = self.client.chat.parse(response_format=schema, **self._kwargs(messages, params))
        except Exception as e:
            raise classify(e, self.name) from e
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        comp.parsed = resp.choices[0].message.parsed
        return comp

    async def aparse(self, messages, schema, **params) -> Completion:
        try:
            resp = await self.aclient.chat.parse_async(
                response_format=schema, **self._kwargs(messages, params))
        except Exception as e:
            raise classify(e, self.name) from e
        comp = self._completion(resp)
        self._check_truncation(comp, self.name)
        comp.parsed = resp.choices[0].message.parsed
        return comp

    # --- streaming (chat.stream -> eventos com .data.choices[0].delta.content) ---
    def stream(self, messages, **params) -> Iterator[str]:
        try:
            for event in self.client.chat.stream(**self._kwargs(messages, params)):
                delta = event.data.choices[0].delta.content
                if delta:
                    yield self._text_of(delta)
        except Exception as e:
            raise classify(e, self.name) from e

    async def astream(self, messages, **params) -> AsyncIterator[str]:
        try:
            stream = await self.aclient.chat.stream_async(**self._kwargs(messages, params))
            async for event in stream:
                delta = event.data.choices[0].delta.content
                if delta:
                    yield self._text_of(delta)
        except Exception as e:
            raise classify(e, self.name) from e

    # --- embeddings (mistral-embed; `task` é ignorado — sem task_type na Mistral) ---
    def embed(self, texts: list[str], *, task: str | None = None, batch_size: int | None = None, **opts) -> list[list[float]]:
        try:
            resp = self.client.embeddings.create(model=self.model, inputs=texts, **opts)
        except Exception as e:
            raise classify(e, self.name) from e
        u = getattr(resp, "usage", None)
        tokens = getattr(u, "prompt_tokens", None) or getattr(u, "total_tokens", None)
        usage = {"input_tokens": tokens} if tokens is not None else None
        return EmbeddingResult([d.embedding for d in resp.data], usage=usage, raw=resp)

    async def aembed(self, texts: list[str], *, task: str | None = None, batch_size: int | None = None, **opts) -> list[list[float]]:
        try:
            resp = await self.aclient.embeddings.create_async(
                model=self.model, inputs=texts, **opts)
        except Exception as e:
            raise classify(e, self.name) from e
        u = getattr(resp, "usage", None)
        tokens = getattr(u, "prompt_tokens", None) or getattr(u, "total_tokens", None)
        usage = {"input_tokens": tokens} if tokens is not None else None
        return EmbeddingResult([d.embedding for d in resp.data], usage=usage, raw=resp)

    # --- transcrição de áudio (Voxtral; endpoint audio.transcriptions) ---
    def _audio_completion(self, resp, audio: AudioPart) -> Completion:
        usage = None
        u = getattr(resp, "usage", None)
        secs = None
        if u is not None:
            secs = getattr(u, "audio_seconds", None) or getattr(u, "seconds", None)
        if secs is None:
            secs = audio.duration
        if secs is not None:
            usage = {"audio_seconds": float(secs)}
        text = resp if isinstance(resp, str) else getattr(resp, "text", "") or ""
        return Completion(text=text, model=self.model, provider=self.name, raw=resp, usage=usage)

    def transcribe(self, audio: AudioPart, **opts) -> Completion:
        try:
            resp = self.client.audio.transcriptions.complete(
                model=self.model,
                file={"file_name": audio.name, "content": audio.data},
                **opts,
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._audio_completion(resp, audio)

    async def atranscribe(self, audio: AudioPart, **opts) -> Completion:
        try:
            resp = await self.aclient.audio.transcriptions.complete_async(
                model=self.model,
                file={"file_name": audio.name, "content": audio.data},
                **opts,
            )
        except Exception as e:
            raise classify(e, self.name) from e
        return self._audio_completion(resp, audio)

    # --- OCR / Document AI (ocr.process) ---
    @staticmethod
    def _ocr_from_bytes(data: bytes, mime: str, name: str) -> dict[str, Any]:
        uri = f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
        if mime.startswith("image/"):
            return {"type": "image_url", "image_url": uri}
        return {"type": "document_url", "document_url": uri, "document_name": name}

    def _ocr_document(self, source: Any) -> dict[str, Any]:
        """Resolve a fonte do OCR num objeto ``document`` da API.

        Aceita: dict pronto (escape hatch), URL (http/https), caminho de arquivo,
        bytes (PDF por padrão), ou um ``ImagePart`` da jangada.
        """
        if isinstance(source, dict):
            return source
        if isinstance(source, ImagePart):
            return {"type": "image_url", "image_url": source.data_uri}
        if isinstance(source, bytes):
            return self._ocr_from_bytes(source, "application/pdf", "document")
        if isinstance(source, (str, pathlib.Path)):
            s = str(source)
            if s.startswith(("http://", "https://")):
                return {"type": "document_url", "document_url": s}
            p = pathlib.Path(s)
            mime = mimetypes.guess_type(s)[0] or "application/pdf"
            return self._ocr_from_bytes(p.read_bytes(), mime, p.name)
        raise UnsupportedError(
            "Fonte de OCR inválida: passe URL, caminho, bytes, ImagePart ou um dict "
            "no formato `document` da API.", provider=self.name)

    def _ocr_kwargs(self, source, pages, include_images, opts) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "model": self.model,
            "document": self._ocr_document(source),
            "include_image_base64": include_images,
            **opts,
        }
        if pages is not None:
            kw["pages"] = pages
        return kw

    def _ocr_result(self, resp) -> OCRResult:
        pages: list[OCRPage] = []
        for pg in getattr(resp, "pages", None) or []:
            imgs = [
                OCRImage(
                    id=getattr(im, "id", ""),
                    top_left_x=getattr(im, "top_left_x", None),
                    top_left_y=getattr(im, "top_left_y", None),
                    bottom_right_x=getattr(im, "bottom_right_x", None),
                    bottom_right_y=getattr(im, "bottom_right_y", None),
                    base64=getattr(im, "image_base64", None),
                )
                for im in (getattr(pg, "images", None) or [])
            ]
            dim = getattr(pg, "dimensions", None)
            dimensions = None
            if dim is not None:
                dimensions = {
                    "dpi": getattr(dim, "dpi", None),
                    "height": getattr(dim, "height", None),
                    "width": getattr(dim, "width", None),
                }
            pages.append(OCRPage(
                index=getattr(pg, "index", len(pages)),
                markdown=getattr(pg, "markdown", "") or "",
                images=imgs,
                dimensions=dimensions,
            ))
        usage = None
        ui = getattr(resp, "usage_info", None)
        n = getattr(ui, "pages_processed", None) if ui is not None else None
        if n is None:
            n = len(pages)
        if n:
            usage = {"pages": n}
        return OCRResult(
            text="\n\n".join(p.markdown for p in pages),
            pages=pages,
            model=self.model,
            provider=self.name,
            raw=resp,
            usage=usage,
        )

    def ocr(self, source, *, pages=None, include_images=False, **opts) -> OCRResult:
        try:
            resp = self.client.ocr.process(
                **self._ocr_kwargs(source, pages, include_images, opts))
        except Exception as e:
            raise classify(e, self.name) from e
        return self._ocr_result(resp)

    async def aocr(self, source, *, pages=None, include_images=False, **opts) -> OCRResult:
        try:
            resp = await self.aclient.ocr.process_async(
                **self._ocr_kwargs(source, pages, include_images, opts))
        except Exception as e:
            raise classify(e, self.name) from e
        return self._ocr_result(resp)
