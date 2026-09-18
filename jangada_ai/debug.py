"""Debug passo a passo da cadeia da IA, por agente.

Cada LLM tem seu próprio `Debugger` (ligado via debug=True). Quando ligado,
ele narra cada chamada: prompt enviado, provider/model, params efetivos,
resposta (com tempo e tokens), erros e tentativas de fallback. Em fluxos,
como cada passo é um LLM próprio, o debug sai naturalmente por agente.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any


def _preview(text: str, limit: int = 90) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Debugger:
    def __init__(
        self,
        enabled: bool = False,
        name: str | None = None,
        sink: Callable[[str], None] | None = None,
    ) -> None:
        self.enabled = enabled
        self.name = name or "llm"
        self.sink = sink or (lambda s: print(s, file=sys.stderr))

    def _emit(self, line: str) -> None:
        if self.enabled:
            self.sink(line)

    def start(self, provider: str, model: str, messages: list[Any], params: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self._emit(f"┌─ [{self.name}] {provider}/{model}")
        for m in messages:
            if isinstance(m, str):  # runners de áudio passam um rótulo ("<audio: x.mp3>")
                self._emit(f"│  {_preview(m)}")
                continue
            content = getattr(m, "content", None)
            content = content if isinstance(content, str) else "[texto + imagem]"
            self._emit(f"│  {getattr(m, 'role', '?')}: {_preview(content)}")
        if params:
            self._emit("│  params: " + ", ".join(f"{k}={v}" for k, v in params.items()))

    def end(self, completion: Any, elapsed_ms: float) -> None:
        if not self.enabled:
            return
        usage = completion.usage or {}
        meta = ""
        if usage:
            meta = f" · ↑{usage.get('input_tokens', '?')} ↓{usage.get('output_tokens', '?')} tok"
        if getattr(completion, "cost", None) is not None:
            meta += f" · ${completion.cost:.6f}"
        body = completion.parsed if completion.parsed is not None else completion.text
        self._emit(f"│  ← {elapsed_ms:.0f}ms{meta}: {_preview(str(body))}")
        self._emit("└─")

    def retry(self, err: Exception, attempt: int, delay: float) -> None:
        if not self.enabled:
            return
        self._emit(f"│  ↻ tentativa {attempt} após {delay:.1f}s ({type(err).__name__})")

    def error(self, err: Exception) -> None:
        if not self.enabled:
            return
        code = getattr(err, "status_code", None)
        self._emit(f"│  ✗ {type(err).__name__}" + (f" ({code})" if code else "") + f": {_preview(str(err))}")

    def fallback(self, to_provider: str, to_model: str) -> None:
        if not self.enabled:
            return
        self._emit(f"│  ↪ fallback → {to_provider}/{to_model}")

    def note(self, text: str) -> None:
        self._emit(f"│  · {text}")
