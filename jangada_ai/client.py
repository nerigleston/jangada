"""Cliente unificado: params, retry+backoff, fallback, async, structured, vision, custo e debug."""
from __future__ import annotations

import asyncio
import contextvars
import itertools
import logging
import queue
import random
import threading
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

from pydantic import ValidationError as _PydValidationError

from .cache import cache_method, is_cacheable, schema_key
from .debug import Debugger
from .errors import DEFAULT_FAILOVER, TRANSIENT, APITimeoutError, BudgetExceededError, CircuitOpenError, GuardrailError, LLMError, UnsupportedError, classify
from .message import Audio, AudioPart, Completion, Image, ImagePart, Message, StreamEvent, TextPart
from . import observability as _obs
from .observability import auto_report, auto_report_error, detect_capabilities
from .pricing import compute_cost
from .providers.registry import get_provider
from .template import Template

_log = logging.getLogger("jangada_ai.client")

# Reentrância dos guardrails (o judge pode ser o próprio LLM): quais LLMs estão
# "dentro de um guard" NESTE contexto de execução. ContextVar — e não um atributo
# da instância — porque cada task do asyncio e cada thread tem o seu contexto:
# uma chamada concorrente no mesmo LLM não enxerga a flag da outra (senão pularia
# todos os guardrails e o auto_report enquanto a primeira aguarda o judge).
_GUARDING: contextvars.ContextVar[frozenset[int]] = contextvars.ContextVar(
    "jangada_guarding", default=frozenset()
)
_guard_keys = itertools.count(1)

# Sentinela de `with_params`: `llm.with_params(temperature=REMOVE)` tira o param.
REMOVE: Any = type("_Remove", (), {"__repr__": lambda self: "REMOVE"})()

COMMON_PARAMS = ("temperature", "max_tokens", "top_p", "top_k", "stop", "seed")
DEFAULT_MAX_TOKENS = 8192


def _as_audio(audio) -> AudioPart:
    """Normaliza caminho/AudioPart para AudioPart (bytes precisam vir via Audio)."""
    if isinstance(audio, AudioPart):
        return audio
    return Audio.from_path(audio)


def _first_timeout_error(cand: "LLM", timeout: float) -> APITimeoutError:
    return APITimeoutError(
        f"O primeiro pedaço do stream não chegou em {timeout:g}s (first_token_timeout) "
        f"em {cand.provider_name}/{cand.model}.",
        provider=cand.provider_name,
    )


def _next_within(gen: Iterator[Any], timeout: float | None, cand: "LLM") -> Any:
    """`next(gen)` com prazo. Sem prazo, chama direto. Com prazo, espera numa thread
    daemon (copiando o contexto): se estourar, levanta `APITimeoutError` e o gerador
    fica abandonado (a thread termina quando o SDK desistir da conexão)."""
    if not timeout:
        return next(gen)
    out: dict[str, Any] = {}
    done = threading.Event()
    ctx = contextvars.copy_context()

    def run() -> None:
        try:
            out["value"] = ctx.run(next, gen)
        except BaseException as e:  # noqa: BLE001 - repassado para a thread de quem chamou
            out["error"] = e
        finally:
            done.set()

    threading.Thread(target=run, name="jangada-first-token", daemon=True).start()
    if not done.wait(timeout):
        raise _first_timeout_error(cand, timeout)
    if "error" in out:
        raise out["error"]
    return out["value"]


def _chunk_timeout_error(cand: "LLM", timeout: float) -> APITimeoutError:
    err = APITimeoutError(
        f"O stream parou: nenhum pedaço novo em {timeout:g}s (chunk_timeout) "
        f"em {cand.provider_name}/{cand.model}.",
        provider=cand.provider_name,
    )
    err.chunk_stall = True  # type: ignore[attr-defined] - distingue do timeout do SDK
    return err


_FIM = object()  # sentinela do fim do gerador em `_iter_within`


def _iter_within(gen: Iterator[Any], timeout: float | None, cand: "LLM") -> Iterator[Any]:
    """Itera o resto de `gen` com prazo entre pedaços. Sem prazo, devolve `gen`.
    Com prazo, uma thread daemon (com o contexto copiado) puxa os pedaços para uma
    fila; se nenhum chega em `timeout`, levanta `APITimeoutError`. Quem parar de
    consumir (ou o estouro) sinaliza a thread, que fecha o gerador no próximo pedaço."""
    if not timeout:
        return gen
    fila: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
    parar = threading.Event()
    ctx = contextvars.copy_context()

    def puxa() -> None:
        try:
            for item in gen:
                if parar.is_set():
                    break
                fila.put(("item", item))
            else:
                fila.put(("fim", _FIM))
        except BaseException as e:  # noqa: BLE001 - repassado para a thread de quem chama
            fila.put(("erro", e))
        finally:
            if parar.is_set():
                try:
                    gen.close()
                except Exception:  # noqa: BLE001 - fechar é best-effort
                    pass

    threading.Thread(target=lambda: ctx.run(puxa), name="jangada-chunk", daemon=True).start()

    def consome() -> Iterator[Any]:
        try:
            while True:
                try:
                    tipo, valor = fila.get(timeout=timeout)
                except queue.Empty:
                    raise _chunk_timeout_error(cand, timeout) from None
                if tipo == "fim":
                    return
                if tipo == "erro":
                    raise valor
                yield valor
        finally:
            parar.set()

    return consome()


async def _anext_within(agen: AsyncIterator[Any], timeout: float | None, cand: "LLM") -> Any:
    """`await agen.__anext__()` com prazo; ao estourar cancela a espera (o que
    fecha o stream do provider) e levanta `APITimeoutError`."""
    if not timeout:
        return await agen.__anext__()
    try:
        return await asyncio.wait_for(agen.__anext__(), timeout)
    except asyncio.TimeoutError:
        raise _first_timeout_error(cand, timeout) from None


async def _aiter_within(agen: AsyncIterator[Any], timeout: float | None, cand: "LLM") -> AsyncIterator[Any]:
    """Itera o resto de `agen` com prazo entre pedaços; ao estourar cancela a espera
    (o que fecha o stream do provider) e levanta `APITimeoutError`."""
    while True:
        try:
            if timeout:
                item = await asyncio.wait_for(agen.__anext__(), timeout)
            else:
                item = await agen.__anext__()
        except StopAsyncIteration:
            return
        except asyncio.TimeoutError:
            raise _chunk_timeout_error(cand, timeout) from None  # type: ignore[arg-type]
        yield item


_INPUT_MAX = 20_000  # corta conteúdos enormes (docs extraídos) antes de enviar
_EMBED_OUTPUT_MAX = 8_192  # teto de floats de embedding enviados à observabilidade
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


def _tool_extra(tools, tool_choice, parallel_tool_calls=None) -> dict[str, Any]:
    """Monta os kwargs de ferramentas para o provider (só quando há tools).

    `parallel_tool_calls=False` pede ao modelo no máximo uma tool call por
    resposta; `None` (padrão) deixa o default do provider. Sem tools, é ignorado.
    """
    from .tools import normalize_tools

    norm = normalize_tools(tools)
    if not norm:
        return {}
    extra: dict[str, Any] = {"tools": norm}
    if tool_choice is not None:
        extra["tool_choice"] = tool_choice
    if parallel_tool_calls is not None:
        extra["parallel_tool_calls"] = bool(parallel_tool_calls)
    return extra


def _check_native(provider: Any, method: str, extra: dict) -> None:
    """Tools nativas: valida no provider do candidato (antes do SDK). Adapters
    sem `check_native_tools` (fakes/terceiros) só passam se não houver nativas."""
    tools = extra.get("tools")
    if not tools:
        return
    check = getattr(provider, "check_native_tools", None)
    if check is not None:
        check(tools, method=method)
        return
    from .native_tools import NativeTool

    if any(isinstance(t, NativeTool) for t in tools):
        raise UnsupportedError(
            f"provider {getattr(provider, 'name', provider)!r} não suporta tools nativas",
            provider=getattr(provider, "name", None))


def _parse_tools(tools) -> dict[str, Any]:
    """`parse(tools=...)`: só tools NATIVAS (busca/código/URL) — function tools no
    structured output não têm como ser executadas pelo parse."""
    if not tools:
        return {}
    from .native_tools import NativeTool
    from .tools import normalize_tools

    norm = normalize_tools(tools) or []
    if any(not isinstance(t, NativeTool) for t in norm):
        raise TypeError(
            "parse(tools=...) aceita só tools nativas (web_search(), code_execution()...). "
            "Para function tools use complete()/run_agent e faça o parse depois.")
    return {"tools": norm}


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
        circuit_breaker: Any = None,
        budget: Any = None,
        first_token_timeout: float | None = None,
        chunk_timeout: float | None = None,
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
        if not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries deve ser um inteiro >= 0 (recebi {max_retries!r}).")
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
        # CircuitBreaker opcional: pula por um tempo o candidato que falhou seguidas vezes.
        # True = CircuitBreaker() com os padrões. Vale para os fallbacks sem breaker próprio.
        if circuit_breaker is True:
            from .circuit import CircuitBreaker
            circuit_breaker = CircuitBreaker()
        self.circuit_breaker = circuit_breaker or None
        # Budget opcional: teto de gasto (US$) por janela/chave. Um número vira
        # Budget(max_cost=n) sem janela. Checado antes de cada chamada.
        if budget is not None and not hasattr(budget, "check"):
            from .budget import Budget
            budget = Budget(budget)
        self.budget = budget
        # Prazo (s) para o 1º pedaço dos métodos de stream. Estourou: APITimeoutError,
        # que segue a política de retry/fallback. O do candidato vence o deste LLM.
        if first_token_timeout is not None and not first_token_timeout > 0:
            raise ValueError(f"first_token_timeout deve ser > 0 em segundos (recebi {first_token_timeout!r}).")
        self.first_token_timeout = first_token_timeout
        # Prazo (s) entre pedaços do stream, depois do 1º. Estourou: APITimeoutError
        # para quem consome (sem retry/fallback: o texto já saiu). Conta no breaker.
        if chunk_timeout is not None and not chunk_timeout > 0:
            raise ValueError(f"chunk_timeout deve ser > 0 em segundos (recebi {chunk_timeout!r}).")
        self.chunk_timeout = chunk_timeout
        self._guard_key = next(_guard_keys)  # identidade no ContextVar de reentrância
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
            from .files import to_parts
            # to_parts: PDF em mode="vision" vira uma imagem por página
            parts.extend(p for f in files for p in to_parts(f))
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

    def _ftt(self, cand: "LLM") -> float | None:
        """first_token_timeout do candidato; sem um próprio, vale o deste LLM."""
        return getattr(cand, "first_token_timeout", None) or self.first_token_timeout

    def _ct(self, cand: "LLM") -> float | None:
        """chunk_timeout do candidato; sem um próprio, vale o deste LLM."""
        return getattr(cand, "chunk_timeout", None) or getattr(self, "chunk_timeout", None)

    def _chunk_stall(self, cand: "LLM", err: LLMError) -> None:
        """Pedaço que não veio no meio do stream: registra no debug e no breaker."""
        if getattr(err, "chunk_stall", False):
            self.debug.error(err)
            self._cb_fail(cand, err)

    # ----- circuit breaker (por candidato; o do candidato vence o deste LLM) -----
    def _cb_for(self, cand: "LLM"):
        return getattr(cand, "circuit_breaker", None) or getattr(self, "circuit_breaker", None)

    def _cb_skip(self, cand: "LLM") -> bool:
        cb = self._cb_for(cand)
        if cb is None:
            return False
        key = cb.key_for(cand)
        if cb.allow(key):
            return False
        self.debug.note(f"circuito aberto para {key}: pulando ({cb.retry_in(key):.1f}s até testar de novo)")
        return True

    def _cb_ok(self, cand: "LLM") -> None:
        cb = self._cb_for(cand)
        if cb is not None:
            cb.record_success(cb.key_for(cand))

    def _cb_fail(self, cand: "LLM", err: BaseException | None) -> None:
        cb = self._cb_for(cand)
        if cb is not None and err is not None:
            cb.record_failure(cb.key_for(cand), err)

    def _last_or_open(self, last: LLMError | None, cands: list["LLM"]) -> LLMError:
        """Erro final do runner: o último erro real ou, se todos os candidatos foram
        pulados pelo circuit breaker, um `CircuitOpenError`."""
        if last is not None:
            return last
        keys = []
        for c in cands:
            cb = self._cb_for(c)
            if cb is not None:
                key = cb.key_for(c)
                keys.append(f"{key} (testa de novo em {cb.retry_in(key):.1f}s)")
        return CircuitOpenError(
            "Circuit breaker aberto para todos os candidatos: " + ", ".join(keys)
            + ". Nenhuma chamada foi feita ao provider.",
            provider=self.provider_name,
        )

    # ----- budget (teto de gasto do LLM chamado; o dos fallbacks não é consultado) -----
    def _budget_check(self) -> str | None:
        """Levanta BudgetExceededError se o teto já foi atingido. Devolve a chave
        do budget resolvida UMA vez por chamada (a mesma usada para somar)."""
        b = getattr(self, "budget", None)
        if b is None:
            return None
        key = b.current_key()
        try:
            b.check(key, provider=self.provider_name)
        except BudgetExceededError as e:
            self.debug.note(str(e))
            raise
        return key

    def _budget_add(self, comp: Completion | None, key: str | None) -> None:
        b = getattr(self, "budget", None)
        if b is not None and comp is not None:
            b.add(getattr(comp, "cost", None), key)

    @staticmethod
    def _finalize(comp: Completion) -> Completion:
        # provider desambigua regras por provider (ex.: taxa por chamada de server tool)
        comp.cost = compute_cost(comp.model, comp.usage, provider=getattr(comp, "provider", None))
        return comp

    # ----- guardrails (input antes do modelo; output depois da resposta) -----
    @property
    def _guarding(self) -> bool:
        """True se ESTE contexto (task/thread) está dentro de um guard deste LLM."""
        return self._guard_key in _GUARDING.get()

    def _guard_enter(self) -> contextvars.Token:
        return _GUARDING.set(_GUARDING.get() | {self._guard_key})

    def _refusal(self, message: str, reason: str, paid: Completion | None = None) -> Completion:
        """Completion de recusa (curto-circuito do guardrail). No guard de input não
        há custo; no de OUTPUT a chamada já foi paga — a recusa herda `usage`/`cost`
        de `paid` para o gasto não sumir da conta (nem da observabilidade)."""
        self.debug.note(f"guardrail bloqueou: {reason}")
        return Completion(text=message, model=self.model, provider=self.provider_name,
                          raw={"guardrail": reason},
                          usage=paid.usage if paid is not None else None,
                          cost=paid.cost if paid is not None else None)

    def _guard_input(self, messages) -> Completion | None:
        if not self.guardrails or self._guarding:
            return None
        token = self._guard_enter()
        try:
            for g in self.guardrails:
                r = g.check_input(messages, self)
                if not r.ok:
                    if g.raise_on_block:
                        raise GuardrailError(r.reason or "entrada barrada", provider=self.provider_name)
                    return self._refusal(g.message, r.reason)
                if r.messages is not None:  # guard que reescreve (ex.: PIIGuard redact)
                    messages[:] = r.messages
        finally:
            _GUARDING.reset(token)
        return None

    def _guard_output(self, comp: Completion) -> Completion:
        if not self.guardrails or self._guarding:
            return comp
        token = self._guard_enter()
        try:
            for g in self.guardrails:
                r = g.check_output(comp, self)
                if not r.ok:
                    if g.raise_on_block:
                        raise GuardrailError(r.reason or "saída barrada", provider=self.provider_name)
                    return self._refusal(g.message, r.reason, paid=comp)
                if r.completion is not None:
                    comp = r.completion
        finally:
            _GUARDING.reset(token)
        return comp

    async def _aguard_input(self, messages) -> Completion | None:
        if not self.guardrails or self._guarding:
            return None
        token = self._guard_enter()
        try:
            for g in self.guardrails:
                r = await g.acheck_input(messages, self)
                if not r.ok:
                    if g.raise_on_block:
                        raise GuardrailError(r.reason or "entrada barrada", provider=self.provider_name)
                    return self._refusal(g.message, r.reason)
                if r.messages is not None:  # guard que reescreve (ex.: PIIGuard redact)
                    messages[:] = r.messages
        finally:
            _GUARDING.reset(token)
        return None

    async def _aguard_output(self, comp: Completion) -> Completion:
        if not self.guardrails or self._guarding:
            return comp
        token = self._guard_enter()
        try:
            for g in self.guardrails:
                r = await g.acheck_output(comp, self)
                if not r.ok:
                    if g.raise_on_block:
                        raise GuardrailError(r.reason or "saída barrada", provider=self.provider_name)
                    return self._refusal(g.message, r.reason, paid=comp)
                if r.completion is not None:
                    comp = r.completion
        finally:
            _GUARDING.reset(token)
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

    def _cache_scope(self, method: str, params, extra: dict):
        """Escopo do cache (ou None se a chamada não é cacheável). O schema do
        `parse` entra na chave: schemas diferentes nunca compartilham resposta."""
        if self.cache is None or not is_cacheable(method, extra):
            return None
        call_params = self._call_params(params)
        sk = schema_key(extra.get("schema"))
        if sk is not None:
            call_params = {**call_params, "__schema__": sk}
        return (self.provider_name, self.model, call_params)

    def _cache_get(self, method: str, messages, scope) -> Completion | None:
        try:  # cache é otimização: falha nele (ex.: embedder com rate limit) = miss
            return self.cache.get(cache_method(method), messages, scope)
        except Exception as e:
            _log.debug("cache.get falhou (tratado como miss): %s", e)
            return None

    def _cache_set(self, method: str, messages, scope, comp: Completion) -> None:
        try:
            self.cache.set(cache_method(method), messages, scope, comp)
        except Exception as e:
            _log.debug("cache.set falhou (ignorado): %s", e)

    async def _acache_get(self, method: str, messages, scope) -> Completion | None:
        try:
            return await self.cache.aget(cache_method(method), messages, scope)
        except Exception as e:
            _log.debug("cache.aget falhou (tratado como miss): %s", e)
            return None

    async def _acache_set(self, method: str, messages, scope, comp: Completion) -> None:
        try:
            await self.cache.aset(cache_method(method), messages, scope, comp)
        except Exception as e:
            _log.debug("cache.aset falhou (ignorado): %s", e)

    def _report_error(self, err, method, messages, caps, t_start, started_at) -> None:
        """Reporta a falha final (retry+fallback esgotados) à observabilidade.
        Nunca levanta; ignora durante o judge de guardrail."""
        if self._guarding or err is None:
            return
        try:
            auto_report_error(
                err,
                provider=self.provider_name,
                model=self.model,
                latency_ms=int((time.perf_counter() - t_start) * 1000),
                capabilities=caps,
                name=method,
                input=_summarize_input(messages),
                started_at=started_at,
            )
        except Exception:  # pragma: no cover - observabilidade nunca derruba a chamada
            pass

    def _run(self, method: str, messages, params, *, caps=None, **extra) -> Completion:
        refusal = self._guard_input(messages)
        if refusal is not None:
            return refusal
        scope = self._cache_scope(method, params, extra)
        if scope is not None:
            hit = self._cache_get(method, messages, scope)
            if hit is not None:
                self.debug.note("cache hit")
                return hit
        bkey = self._budget_check()
        last: LLMError | None = None
        started_at = time.time()
        t_start = time.perf_counter()
        cands = self._candidates()
        for i, cand in enumerate(cands):
            if self._cb_skip(cand):
                continue
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    _check_native(cand.provider, method, extra)
                    comp = getattr(cand.provider, method)(messages, **{**call_params, **extra})
                    self._cb_ok(cand)
                    comp = self._ensure_parsed(method, comp, extra)
                    self._finalize(comp)
                    self._budget_add(comp, bkey)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    guarded = self._guard_output(comp)
                    if scope is not None and i == 0 and guarded is comp:
                        self._cache_set(method, messages, scope, guarded)
                    if not self._guarding:
                        auto_report(
                            guarded,
                            latency_ms=int((time.perf_counter() - t0) * 1000),
                            capabilities=caps,
                            name=method,
                            input=_summarize_input(messages),
                            started_at=started_at,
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
            self._cb_fail(cand, err)
            if not isinstance(err, self.retry_on):
                self._report_error(err, method, messages, caps, t_start, started_at)
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        last = self._last_or_open(last, cands)
        self._report_error(last, method, messages, caps, t_start, started_at)
        raise last

    async def _arun(self, method: str, messages, params, *, caps=None, **extra) -> Completion:
        refusal = await self._aguard_input(messages)
        if refusal is not None:
            return refusal
        scope = self._cache_scope(method, params, extra)
        if scope is not None:
            hit = await self._acache_get(method, messages, scope)
            if hit is not None:
                self.debug.note("cache hit")
                return hit
        bkey = self._budget_check()
        last: LLMError | None = None
        started_at = time.time()
        t_start = time.perf_counter()
        cands = self._candidates()
        for i, cand in enumerate(cands):
            if self._cb_skip(cand):
                continue
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    _check_native(cand.provider, method, extra)
                    comp = await getattr(cand.provider, method)(messages, **{**call_params, **extra})
                    self._cb_ok(cand)
                    comp = self._ensure_parsed(method, comp, extra)
                    self._finalize(comp)
                    self._budget_add(comp, bkey)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    guarded = await self._aguard_output(comp)
                    if scope is not None and i == 0 and guarded is comp:
                        await self._acache_set(method, messages, scope, guarded)
                    if not self._guarding:
                        auto_report(
                            guarded,
                            latency_ms=int((time.perf_counter() - t0) * 1000),
                            capabilities=caps,
                            name=method,
                            input=_summarize_input(messages),
                            started_at=started_at,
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
            self._cb_fail(cand, err)
            if not isinstance(err, self.retry_on):
                self._report_error(err, method, messages, caps, t_start, started_at)
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        last = self._last_or_open(last, cands)
        self._report_error(last, method, messages, caps, t_start, started_at)
        raise last

    # ----- transcrição de áudio (retry+backoff por candidato, depois fallback) -----
    @staticmethod
    def _report_audio(comp: Completion, method: str, audio, t0: float) -> None:
        auto_report(
            comp, latency_ms=int((time.perf_counter() - t0) * 1000),
            capabilities=["audio"], name=method,
            input=f"<audio: {getattr(audio, 'name', 'audio')}>",
        )

    def _run_audio(self, method: str, audio, opts: dict) -> Completion:
        bkey = self._budget_check()
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            if self._cb_skip(cand):
                continue
            self.debug.start(cand.provider_name, cand.model, [f"<audio: {audio.name}>"], opts)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    comp = getattr(cand.provider, method)(audio, **opts)
                    self._cb_ok(cand)
                    self._finalize(comp)
                    self._budget_add(comp, bkey)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    self._report_audio(comp, method, audio, t0)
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
            self._cb_fail(cand, err)
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise self._last_or_open(last, cands)

    async def _arun_audio(self, method: str, audio, opts: dict) -> Completion:
        bkey = self._budget_check()
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            if self._cb_skip(cand):
                continue
            self.debug.start(cand.provider_name, cand.model, [f"<audio: {audio.name}>"], opts)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    comp = await getattr(cand.provider, method)(audio, **opts)
                    self._cb_ok(cand)
                    self._finalize(comp)
                    self._budget_add(comp, bkey)
                    self.debug.end(comp, (time.perf_counter() - t0) * 1000)
                    self._report_audio(comp, method, audio, t0)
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
            self._cb_fail(cand, err)
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise self._last_or_open(last, cands)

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
    def _report_embed(self, vetores, items: list[str], name: str, t0: float) -> None:
        """Reporta o embed à observabilidade — só monta o payload se ela estiver
        ligada, e sem os vetores em lotes grandes (1000×3072 floats viravam um POST
        de dezenas de MB)."""
        if _obs.auto_observability() is None:
            return
        usage = getattr(vetores, "usage", None)
        dimensions = len(vetores[0]) if vetores else 0
        auto_report(
            Completion(
                text=f"{len(vetores)} embedding(s), {dimensions} dimensions",
                model=self.model, provider=self.provider_name,
                usage=usage, cost=compute_cost(self.model, usage, provider=self.provider_name),
            ),
            latency_ms=int((time.perf_counter() - t0) * 1000),
            capabilities=["embeddings"], name=name,
            input=_summarize_embedding_input(items),
            # vetores só quando o lote é pequeno (útil p/ depurar no painel); lote
            # grande vira resumo — senão o POST teria dezenas de MB.
            output=([list(v) for v in vetores] if len(vetores) * dimensions <= _EMBED_OUTPUT_MAX
                    else {"count": len(vetores), "dimensions": dimensions, "truncated": True}),
        )

    def embed(self, texts, *, task: str | None = None, batch_size: int = 100, **opts):
        """Gera embeddings. `texts` pode ser uma string (retorna um vetor) ou uma
        lista (retorna a lista de vetores). `task`: "document" ao indexar,
        "query" ao buscar (usado pelo Gemini; ignorado pela OpenAI).

        `batch_size` (1..100): quantos textos por requisição. Só o **Gemini** usa
        — a API dele aceita no máximo 100 por `BatchEmbedContents`, então listas
        maiores são fatiadas nesse tamanho (padrão 100). OpenAI/Azure/OpenRouter
        ignoram (não têm esse limite). Valores fora de 1..100 levantam `ValueError`.

        Erros transitórios (`backoff_on`) são repetidos até `max_retries` com
        backoff. **Não há fallback** para outro modelo: vetores de modelos
        diferentes não são comparáveis e corromperiam o índice em silêncio.
        Lista vazia devolve `[]` sem chamar o provider.

        Suportado em OpenAI e Gemini. Anthropic/Groq levantam `UnsupportedError`.
        """
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return []
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                vetores = self.provider.embed(items, task=task, batch_size=batch_size, **opts)
                break
            except LLMError as e:
                if isinstance(e, self.backoff_on) and attempt < self.max_retries:
                    delay = self._backoff(attempt)
                    self.debug.retry(e, attempt + 1, delay)
                    time.sleep(delay)
                    continue
                raise
        self._report_embed(vetores, items, "embed", t0)
        if single:
            if not vetores:
                raise classify(ValueError("o provider não devolveu nenhum embedding"), self.provider_name)
            return vetores[0]
        return vetores

    async def aembed(self, texts, *, task: str | None = None, batch_size: int = 100, **opts):
        """Versão async de :meth:`embed`."""
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        if not items:
            return []
        t0 = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                vetores = await self.provider.aembed(items, task=task, batch_size=batch_size, **opts)
                break
            except LLMError as e:
                if isinstance(e, self.backoff_on) and attempt < self.max_retries:
                    delay = self._backoff(attempt)
                    self.debug.retry(e, attempt + 1, delay)
                    await asyncio.sleep(delay)
                    continue
                raise
        self._report_embed(vetores, items, "aembed", t0)
        if single:
            if not vetores:
                raise classify(ValueError("o provider não devolveu nenhum embedding"), self.provider_name)
            return vetores[0]
        return vetores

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
                 tools=None, tool_choice=None, parallel_tool_calls=None, mcp_servers=None, params=None,
                 **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        extra = _tool_extra(tools, tool_choice, parallel_tool_calls)
        if mcp_servers:
            extra["mcp_servers"] = list(mcp_servers)
        caps = detect_capabilities(
            method="complete", images=images, files=files, tools=tools,
            mcp_servers=mcp_servers, guardrails=self.guardrails,
        )
        return self._run("complete", messages, params, caps=caps, **extra)

    async def acomplete(self, prompt, *, system=None, history=None, images=None, files=None,
                        tools=None, tool_choice=None, parallel_tool_calls=None, mcp_servers=None, params=None,
                        **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        extra = _tool_extra(tools, tool_choice, parallel_tool_calls)
        if mcp_servers:
            extra["mcp_servers"] = list(mcp_servers)
        caps = detect_capabilities(
            method="acomplete", images=images, files=files, tools=tools,
            mcp_servers=mcp_servers, guardrails=self.guardrails,
        )
        return await self._arun("acomplete", messages, params, caps=caps, **extra)

    # ----- structured -----
    def parse(self, prompt, schema, *, system=None, history=None, images=None, files=None,
              tools=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        caps = detect_capabilities(method="parse", images=images, files=files, guardrails=self.guardrails)
        return self._run("parse", messages, params, caps=caps, schema=schema, **_parse_tools(tools))

    async def aparse(self, prompt, schema, *, system=None, history=None, images=None, files=None,
                     tools=None, params=None, **variables) -> Completion:
        messages = self._messages(prompt, system, history, images, variables, files)
        caps = detect_capabilities(method="aparse", images=images, files=files, guardrails=self.guardrails)
        return await self._arun("aparse", messages, params, caps=caps, schema=schema, **_parse_tools(tools))

    # ----- streaming (retry+fallback antes do 1º token) -----
    def _report_stream(self, cand: "LLM", name: str, chunks: list[str], messages, caps, t0: float) -> None:
        """Observabilidade do stream: reporta ao final, com o texto acumulado. Os
        adapters não devolvem usage no streaming -> tokens/custo ficam vazios."""
        if self._guarding or _obs.auto_observability() is None:
            return
        auto_report(
            Completion(text="".join(chunks), model=cand.model, provider=cand.provider_name),
            latency_ms=int((time.perf_counter() - t0) * 1000),
            capabilities=[*caps, "streaming"], name=name, input=_summarize_input(messages),
        )

    def stream(self, prompt, *, system=None, history=None, images=None, files=None, params=None, **variables) -> Iterator[str]:
        messages = self._messages(prompt, system, history, images, variables, files)
        caps = detect_capabilities(method="stream", images=images, files=files, guardrails=self.guardrails)
        refusal = self._guard_input(messages)  # guard de output não se aplica a stream
        if refusal is not None:
            return iter((refusal.text,))
        self._budget_check()  # stream de texto não traz usage: barra, mas não soma
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            if self._cb_skip(cand):
                continue
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    gen = cand.provider.stream(messages, **call_params)
                    first = _next_within(gen, self._ftt(cand), cand)
                except StopIteration:
                    self._cb_ok(cand)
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
                    self._cb_ok(cand)
                    def chained(first=first, gen=gen, cand=cand, t0=t0):
                        chunks = [first]
                        yield first
                        try:
                            for token in _iter_within(gen, self._ct(cand), cand):
                                chunks.append(token)
                                yield token
                        except APITimeoutError as e:
                            self._chunk_stall(cand, e)
                            raise
                        self.debug.note("stream concluído")
                        self._report_stream(cand, "stream", chunks, messages, caps, t0)
                    return chained()
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            self._cb_fail(cand, err)
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise self._last_or_open(last, cands)

    async def astream(self, prompt, *, system=None, history=None, images=None, files=None, params=None, **variables) -> AsyncIterator[str]:
        messages = self._messages(prompt, system, history, images, variables, files)
        caps = detect_capabilities(method="astream", images=images, files=files, guardrails=self.guardrails)
        refusal = await self._aguard_input(messages)  # guard de output não se aplica a stream
        if refusal is not None:
            yield refusal.text
            return
        self._budget_check()  # stream de texto não traz usage: barra, mas não soma
        last: LLMError | None = None
        cands = self._candidates()
        for i, cand in enumerate(cands):
            if self._cb_skip(cand):
                continue
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            produced = False
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                agen = cand.provider.astream(messages, **call_params)
                try:
                    first = await _anext_within(agen, self._ftt(cand), cand)
                except StopAsyncIteration:
                    self._cb_ok(cand)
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
                    self._cb_ok(cand)
                    produced = True
                    chunks = [first]
                    yield first
                    try:
                        async for token in _aiter_within(agen, self._ct(cand), cand):
                            chunks.append(token)
                            yield token
                    except APITimeoutError as e:
                        self._chunk_stall(cand, e)
                        raise
                    self.debug.note("stream concluído")
                    self._report_stream(cand, "astream", chunks, messages, caps, t0)
                    return
            if produced:
                return
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            self._cb_fail(cand, err)
            if not isinstance(err, self.retry_on):
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        raise self._last_or_open(last, cands)

    # ----- streaming COM a resposta completa (texto + tools + usage + custo) -----
    # `stream`/`astream` entregam só texto. Para agentes com tools (o modelo pede
    # ferramentas no meio do texto) use estes: eventos "text" durante a geração e
    # um "done" com a Completion igual à de `complete` (tool_calls, usage, cost).
    # Retry/fallback antes do 1º evento, como no `stream`. Guard de saída não se
    # aplica (o texto já saiu); cache não é usado.
    def _stream_prepare(self, method, prompt, system, history, images, files, tools, tool_choice, mcp_servers,
                        variables, parallel_tool_calls=None):
        messages = self._messages(prompt, system, history, images, variables, files)
        extra = _tool_extra(tools, tool_choice, parallel_tool_calls)
        if mcp_servers:
            extra["mcp_servers"] = list(mcp_servers)
        caps = detect_capabilities(
            method=method, images=images, files=files, tools=tools,
            mcp_servers=mcp_servers, guardrails=self.guardrails,
        )
        return messages, extra, [*caps, "streaming"]

    def _stream_done(self, comp: Completion, messages, caps, t0: float, started_at: float) -> Completion:
        self._finalize(comp)
        self.debug.end(comp, (time.perf_counter() - t0) * 1000)
        if not self._guarding:
            auto_report(comp, latency_ms=int((time.perf_counter() - t0) * 1000), capabilities=caps,
                        name="stream_complete", input=_summarize_input(messages), started_at=started_at)
        return comp

    def stream_complete(self, prompt, *, system=None, history=None, images=None, files=None,
                        tools=None, tool_choice=None, parallel_tool_calls=None, mcp_servers=None,
                        params=None, **variables) -> Iterator[StreamEvent]:
        messages, extra, caps = self._stream_prepare(
            "stream_complete", prompt, system, history, images, files, tools, tool_choice, mcp_servers, variables,
            parallel_tool_calls)
        refusal = self._guard_input(messages)
        if refusal is not None:
            yield StreamEvent("text", text=refusal.text)
            yield StreamEvent("done", completion=refusal)
            return
        bkey = self._budget_check()
        last: LLMError | None = None
        started_at, t_start = time.time(), time.perf_counter()
        cands = self._candidates()
        for i, cand in enumerate(cands):
            if self._cb_skip(cand):
                continue
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    _check_native(cand.provider, "complete", extra)
                    gen = cand.provider.stream_events(messages, **{**call_params, **extra})
                    first = _next_within(gen, self._ftt(cand), cand)
                except StopIteration:
                    self._cb_ok(cand)
                    return
                except LLMError as e:
                    err = e
                    if isinstance(e, cand.backoff_on) and attempt < cand.max_retries:
                        delay = cand._backoff(attempt)
                        self.debug.retry(e, attempt + 1, delay)
                        time.sleep(delay)
                        continue
                    break
                self._cb_ok(cand)
                try:
                    for ev in itertools.chain([first], _iter_within(gen, self._ct(cand), cand)):
                        if ev.type == "done" and ev.completion is not None:
                            ev = StreamEvent("done", completion=cand._stream_done(ev.completion, messages, caps, t0, started_at))
                            self._budget_add(ev.completion, bkey)
                        yield ev
                except LLMError as e:  # depois do 1º evento não há retry: o texto já saiu
                    if isinstance(e, APITimeoutError):
                        self._chunk_stall(cand, e)
                    self._report_error(e, "stream_complete", messages, caps, t_start, started_at)
                    raise
                return
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            self._cb_fail(cand, err)
            if not isinstance(err, self.retry_on):
                self._report_error(err, "stream_complete", messages, caps, t_start, started_at)
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        last = self._last_or_open(last, cands)
        self._report_error(last, "stream_complete", messages, caps, t_start, started_at)
        raise last

    async def astream_complete(self, prompt, *, system=None, history=None, images=None, files=None,
                               tools=None, tool_choice=None, parallel_tool_calls=None, mcp_servers=None,
                               params=None, **variables) -> AsyncIterator[StreamEvent]:
        messages, extra, caps = self._stream_prepare(
            "astream_complete", prompt, system, history, images, files, tools, tool_choice, mcp_servers, variables,
            parallel_tool_calls)
        refusal = await self._aguard_input(messages)
        if refusal is not None:
            yield StreamEvent("text", text=refusal.text)
            yield StreamEvent("done", completion=refusal)
            return
        bkey = self._budget_check()
        last: LLMError | None = None
        started_at, t_start = time.time(), time.perf_counter()
        cands = self._candidates()
        for i, cand in enumerate(cands):
            if self._cb_skip(cand):
                continue
            call_params = cand._call_params(params)
            self.debug.start(cand.provider_name, cand.model, messages, call_params)
            err: LLMError | None = None
            for attempt in range(cand.max_retries + 1):
                t0 = time.perf_counter()
                try:
                    _check_native(cand.provider, "acomplete", extra)
                    agen = cand.provider.astream_events(messages, **{**call_params, **extra})
                    first = await _anext_within(agen, self._ftt(cand), cand)
                except StopAsyncIteration:
                    self._cb_ok(cand)
                    return
                except LLMError as e:
                    err = e
                    if isinstance(e, cand.backoff_on) and attempt < cand.max_retries:
                        delay = cand._backoff(attempt)
                        self.debug.retry(e, attempt + 1, delay)
                        await asyncio.sleep(delay)
                        continue
                    break
                self._cb_ok(cand)
                try:
                    ev = first
                    resto = _aiter_within(agen, self._ct(cand), cand)
                    while True:
                        if ev.type == "done" and ev.completion is not None:
                            ev = StreamEvent("done", completion=cand._stream_done(ev.completion, messages, caps, t0, started_at))
                            self._budget_add(ev.completion, bkey)
                        yield ev
                        try:
                            ev = await resto.__anext__()
                        except StopAsyncIteration:
                            break
                except LLMError as e:
                    if isinstance(e, APITimeoutError):
                        self._chunk_stall(cand, e)
                    self._report_error(e, "astream_complete", messages, caps, t_start, started_at)
                    raise
                return
            self.debug.error(err)  # type: ignore[arg-type]
            last = err
            self._cb_fail(cand, err)
            if not isinstance(err, self.retry_on):
                self._report_error(err, "astream_complete", messages, caps, t_start, started_at)
                raise err  # type: ignore[misc]
            if i + 1 < len(cands):
                self.debug.fallback(cands[i + 1].provider_name, cands[i + 1].model)
        last = self._last_or_open(last, cands)
        self._report_error(last, "astream_complete", messages, caps, t_start, started_at)
        raise last

    # ----- helpers -----
    def _clone(self) -> "LLM":
        """Cópia rasa com as LISTAS próprias (mexer em `fallbacks`/`guardrails` do
        clone não altera o original). Provider, cache e debug seguem compartilhados."""
        clone = LLM.__new__(LLM)
        clone.__dict__ = dict(self.__dict__)
        clone.params = dict(self.params)
        clone.fallbacks = list(self.fallbacks)
        clone.guardrails = list(self.guardrails)
        return clone

    def with_fallback(self, *llms: "LLM") -> "LLM":
        clone = self._clone()
        clone.fallbacks.extend(llms)
        return clone

    def with_params(self, **overrides: Any) -> "LLM":
        """Clone com params alterados. `None` é ignorado (retrocompatível); para
        REMOVER um param herdado use a sentinela: `with_params(temperature=REMOVE)`."""
        clone = self._clone()
        for k, v in overrides.items():
            if v is REMOVE:
                clone.params.pop(k, None)
            elif v is not None:
                clone.params[k] = v
        return clone

    # ----- ciclo de vida (fecha os clientes HTTP do provider e dos fallbacks) -----
    def close(self) -> None:
        """Fecha os clientes nativos (sync) deste LLM e dos fallbacks. Idempotente."""
        for cand in self._candidates():
            fn = getattr(cand.provider, "close", None)
            if callable(fn):
                try:
                    fn()
                except Exception as e:  # fechar nunca deve derrubar a app
                    _log.debug("close() de %s falhou: %s", cand.provider_name, e)

    async def aclose(self) -> None:
        """Fecha os clientes nativos (sync e async) deste LLM e dos fallbacks."""
        for cand in self._candidates():
            fn = getattr(cand.provider, "aclose", None) or getattr(cand.provider, "close", None)
            if not callable(fn):
                continue
            try:
                res = fn()
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                _log.debug("aclose() de %s falhou: %s", cand.provider_name, e)

    def __enter__(self) -> "LLM":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    async def __aenter__(self) -> "LLM":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    def __call__(self, prompt: str, **kwargs: Any) -> str:
        return self.complete(prompt, **kwargs).text

    def __repr__(self) -> str:  # pragma: no cover
        fb = f", fallbacks={len(self.fallbacks)}" if self.fallbacks else ""
        return f"LLM({self.provider_name!r}, {self.model!r}{fb})"
