"""Cliente de observabilidade: envia traces (lotes) de chamadas para a plataforma.

Uso típico — uma request que faz N chamadas vira UM lote (trace) com N
observations, enviado num único POST ao final do `with`:

    import os
    from jangada_ai import LLM
    from jangada_ai.observability import Observability

    obs = Observability(api_key=os.environ["LOBS_API_KEY"])  # endpoint padrão: https://api.jangada.dev.br
    llm = LLM("openai", "gpt-4o-mini")

    with obs.trace(name="resumo+tradução") as t:
        r1 = llm.complete("Resuma: ...")
        t.log(r1)
        r2 = llm.complete("Traduza: ...")
        t.log(r2)
    # flush automático -> POST /v1/ingest com as 2 observations

A API key do projeto vem do .env do projeto do cliente (item 4). Falhas de rede
não derrubam a aplicação por padrão (`raise_on_error=False`).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import TracebackType
from typing import Any

from .message import Completion


@dataclass
class _Observation:
    provider: str | None = None
    model: str | None = None
    name: str | None = None
    input: Any = None
    output: Any = None
    promptTokens: int | None = None
    completionTokens: int | None = None
    costUsd: float | None = None
    latencyMs: int | None = None
    status: str = "OK"
    error: str | None = None
    startedAt: str | None = None  # ISO 8601 (UTC) — quando a chamada começou
    tools: list[dict[str, Any]] | None = None  # tool calls que o modelo pediu (se houver)


class Trace:
    """Acumula observations de uma request e envia tudo de uma vez no flush."""

    def __init__(
        self,
        client: "Observability",
        *,
        id: str | None = None,
        name: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._client = client
        self.id = id or str(uuid.uuid4())
        self.name = name
        self.user_id = user_id
        self.session_id = session_id
        self.metadata = metadata
        self._observations: list[_Observation] = []
        self._t0 = time.perf_counter()
        self.started_at = datetime.now(timezone.utc)  # início real do lote (abertura)

    def log(
        self,
        completion: Completion | None = None,
        *,
        name: str | None = None,
        input: Any = None,
        output: Any = None,
        latency_ms: int | None = None,
        provider: str | None = None,
        model: str | None = None,
        error: str | None = None,
        tool_results: dict[str, Any] | None = None,
    ) -> None:
        """Registra uma chamada no lote. Extrai provider/model/usage/cost do Completion.

        `log()` é chamado DEPOIS da operação, então o início é derivado de
        `latency_ms` (agora − duração); sem latência, usa o instante atual.

        `tool_results` (opcional): resultado já EXECUTADO de cada tool, para
        registrar junto da tool call. A jangada não executa a tool — quem roda
        é a sua aplicação; passe aqui o retorno, indexado pelo `id` (ou `name`)
        da tool call. Ex.: `tool_results={"somar_pesos": 158.02}`.
        """
        usage = (completion.usage or {}) if completion else {}
        agora = datetime.now(timezone.utc)
        inicio = agora - timedelta(milliseconds=latency_ms) if latency_ms else agora
        # tool calls retornadas pelo modelo, se houver (id/name/args [+ result])
        tool_calls = completion.tool_calls if completion else None
        if tool_calls:
            results = tool_results or {}
            tools: list[dict[str, Any]] | None = []
            for tc in tool_calls:
                entry: dict[str, Any] = {"id": tc.id, "name": tc.name, "args": tc.args}
                # resultado executado pela aplicação (casa por id, senão por name)
                if tc.id in results:
                    entry["result"] = results[tc.id]
                elif tc.name in results:
                    entry["result"] = results[tc.name]
                tools.append(entry)
        else:
            tools = None
        obs = _Observation(
            provider=provider or (completion.provider if completion else None),
            model=model or (completion.model if completion else None),
            name=name,
            input=input,
            output=output if output is not None else (completion.text if completion else None),
            promptTokens=usage.get("input_tokens"),
            completionTokens=usage.get("output_tokens"),
            costUsd=completion.cost if completion else None,
            latencyMs=latency_ms,
            status="ERROR" if error else "OK",
            error=error,
            startedAt=inicio.isoformat(),
            tools=tools,
        )
        self._observations.append(obs)

    def _payload(self) -> dict[str, Any]:
        trace: dict[str, Any] = {"id": self.id, "startedAt": self.started_at.isoformat()}
        if self.name:
            trace["name"] = self.name
        if self.user_id:
            trace["userId"] = self.user_id
        if self.session_id:
            trace["sessionId"] = self.session_id
        if self.metadata:
            trace["metadata"] = self.metadata
        observations = [
            {k: v for k, v in vars(o).items() if v is not None or k == "status"}
            for o in self._observations
        ]
        return {"trace": trace, "observations": observations}

    def flush(self) -> None:
        if not self._observations and not self.name:
            return
        self._client._send(self._payload())
        self._observations.clear()

    def __enter__(self) -> "Trace":
        return self

    def __exit__(self, exc_type, exc: BaseException | None, tb: TracebackType | None) -> None:
        # registra o erro da request, se houver, como uma observation
        if exc is not None:
            self.log(error=f"{type(exc).__name__}: {exc}")
        self.flush()


class Observability:
    """Cliente da plataforma de observabilidade (uma instância por processo)."""

    def __init__(
        self,
        api_key: str,
        endpoint: str = "https://api.jangada.dev.br",
        *,
        timeout: float = 5.0,
        raise_on_error: bool = False,
    ) -> None:
        self.api_key = api_key
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        self.raise_on_error = raise_on_error

    def trace(self, **kwargs: Any) -> Trace:
        """Abre um lote. Use como context manager para flush automático."""
        return Trace(self, **kwargs)

    def _send(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.endpoint}/v1/ingest",
            data=data,
            headers={"content-type": "application/json", "x-api-key": self.api_key},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp.read()
        except (urllib.error.URLError, TimeoutError) as e:  # pragma: no cover - rede
            if self.raise_on_error:
                raise
            # silencioso por padrão: observabilidade não pode derrubar a app
            import sys
            print(f"[jangada_ai.observability] falha ao enviar trace: {e}", file=sys.stderr)
