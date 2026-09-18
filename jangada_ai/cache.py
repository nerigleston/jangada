"""Cache de respostas do `LLM` — exact e semântico (Tema: economia de tokens).

Plugado via `LLM(..., cache=...)`. O cliente consulta o cache **antes** de chamar
o provider e o popula **depois** de uma resposta bem-sucedida (só do candidato
primário; respostas de fallback não entram, para não poluir a chave). Camada de
composição em Python puro — só usa `Message`/`Completion` + (no semântico) o
módulo `rag/` para similaridade.

Dois modos:

- **`ExactCache`** — acerto só quando a requisição é idêntica (mesmo método,
  escopo `provider/model/params` e mensagens). Hash SHA-256, LRU com `max_size`
  e `ttl` opcionais. Sem custo de embedding.
- **`SemanticCache`** — acerto quando a pergunta é **suficientemente parecida**
  (similaridade de cosseno ≥ `threshold`) com uma anterior do **mesmo escopo**.
  Reusa `LLM.embed` + um `vector_store` do RAG. Após o acerto semântico aplica um
  **filtro exato de escopo** (provider/model/params/método) — alta precisão.
  **Calibre o `threshold` por modelo de embedding**: a escala de cosseno varia
  muito (ex.: paráfrases ficam ~0.6 no `text-embedding-3-small` da OpenAI, mas
  ~0.9 no `gemini-embedding-001`). O padrão 0.85 é um meio-termo — meça
  paráfrases vs. perguntas distintas no seu modelo e ajuste. Cache semântico sem
  avaliação de falso-positivos é um tiro no pé.

A `Completion` cacheada é mantida **em memória** (o vector store é usado só para a
busca por similaridade); por isso o cache é local ao processo.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from .message import Completion, Message

_log = logging.getLogger("jangada_ai.cache")

# escopo de uma chamada: o que precisa bater para reusar uma resposta.
Scope = tuple[str, str, dict]  # (provider, model, params)


def _json_default(o: Any) -> Any:
    if isinstance(o, (bytes, bytearray)):
        return hashlib.sha256(bytes(o)).hexdigest()
    d = getattr(o, "__dict__", None)
    if d is not None:
        return {"__t": type(o).__name__, **d}
    return str(o)


def _scope_repr(method: str, scope: Scope) -> str:
    provider, model, params = scope
    payload = {"method": method, "provider": provider, "model": model, "params": params}
    return json.dumps(payload, sort_keys=True, default=_json_default)


def _messages_repr(messages: list[Message]) -> str:
    return json.dumps(messages, sort_keys=True, default=_json_default)


def schema_key(schema: Any) -> str | None:
    """Identidade estável do schema do `parse()` para a chave do cache: nome
    qualificado + hash do JSON Schema. Sem isso, `parse(p, A)` e `parse(p, B)`
    colidiriam e o segundo receberia um `parsed` do tipo errado."""
    if schema is None:
        return None
    nome = f"{getattr(schema, '__module__', '')}.{getattr(schema, '__qualname__', repr(schema))}"
    try:
        corpo = json.dumps(schema.model_json_schema(), sort_keys=True, default=str)
    except Exception:
        corpo = ""
    return nome + ":" + hashlib.sha256(corpo.encode("utf-8")).hexdigest()[:16]


def hit_copy(comp: Completion) -> Completion:
    """Cópia devolvida num acerto de cache: objeto novo (mutar o resultado não
    contamina o cache), `cost=0.0` (a chamada não foi paga de novo — Flow/Graph/
    Agent não somam custo fantasma) e `cached=True`."""
    novo = copy.copy(comp)
    novo.tool_calls = list(comp.tool_calls)
    novo.usage = dict(comp.usage) if isinstance(comp.usage, dict) else comp.usage
    novo.cost = 0.0
    novo.cached = True
    return novo


def cache_method(method: str) -> str:
    """Normaliza o método para a chave: sync e async compartilham cache."""
    return method[1:] if method in ("acomplete", "aparse") else method


def is_cacheable(method: str, extra: dict) -> bool:
    """Só cacheia complete/parse sem tools/MCP (tool-calls têm efeito/variam)."""
    return (cache_method(method) in ("complete", "parse")
            and not extra.get("tools") and not extra.get("mcp_servers"))


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    partes = [t for p in content if (t := getattr(p, "text", None))]
    return "\n".join(partes)


def _query_text(messages: list[Message]) -> str:
    """Texto representativo para embedding semântico: a última fala do usuário."""
    for m in reversed(messages):
        if m.role == "user":
            return _content_text(m.content)
    return _content_text(messages[-1].content) if messages else ""


def _context_key(messages: list[Message]) -> str:
    """Hash de tudo que NÃO é o texto da última fala do usuário: system, histórico
    anterior e partes não-texto (imagens etc.) da própria última fala. Entra no
    escopo do cache semântico — "sim"/"continue" em conversas diferentes, ou o
    mesmo texto com outra imagem, não podem dar acerto."""
    idx = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user"), None)
    resto: list[Any] = [m for i, m in enumerate(messages) if i != idx]
    if idx is not None and not isinstance(messages[idx].content, str):
        resto.append([p for p in messages[idx].content if getattr(p, "type", None) != "text"])
    raw = json.dumps(resto, sort_keys=True, default=_json_default)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class Cache(ABC):
    """Interface de cache. `get`/`set` sync + `aget`/`aset` async (paridade)."""

    @abstractmethod
    def get(self, method: str, messages: list[Message], scope: Scope) -> Completion | None: ...

    @abstractmethod
    def set(self, method: str, messages: list[Message], scope: Scope, comp: Completion) -> None: ...

    async def aget(self, method: str, messages: list[Message], scope: Scope) -> Completion | None:
        return self.get(method, messages, scope)

    async def aset(self, method: str, messages: list[Message], scope: Scope, comp: Completion) -> None:
        self.set(method, messages, scope, comp)


@dataclass
class _Entry:
    comp: Completion
    expiry: float | None


class ExactCache(Cache):
    """Cache exato (LRU) por hash de método+escopo+mensagens. Sem embeddings."""

    def __init__(self, *, max_size: int = 512, ttl: float | None = None) -> None:
        self.max_size = max_size
        self.ttl = ttl
        self._data: OrderedDict[str, _Entry] = OrderedDict()
        self._lock = threading.Lock()

    def _key(self, method: str, messages: list[Message], scope: Scope) -> str:
        raw = _scope_repr(method, scope) + "\x00" + _messages_repr(messages)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, method: str, messages: list[Message], scope: Scope) -> Completion | None:
        key = self._key(method, messages, scope)
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            if entry.expiry and entry.expiry < time.time():
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)  # LRU: recém-usado vai pro fim
            return hit_copy(entry.comp)

    def set(self, method: str, messages: list[Message], scope: Scope, comp: Completion) -> None:
        key = self._key(method, messages, scope)
        with self._lock:
            self._data[key] = _Entry(comp=comp, expiry=(time.time() + self.ttl) if self.ttl else None)
            self._data.move_to_end(key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)  # descarta o menos recente


@dataclass
class _SemEntry:
    comp: Completion
    scope: str
    expiry: float | None


class SemanticCache(Cache):
    """Cache semântico: acerto por similaridade ≥ `threshold` no mesmo escopo.

    `embedder` é um `LLM` com modelo de embedding (usa `.embed`/`.aembed`).
    `store` é um `vector_store` do RAG (padrão: em memória). `threshold` é a
    similaridade de cosseno mínima (0..1) para considerar acerto.
    """

    def __init__(self, embedder: Any, store: Any = None, *, threshold: float = 0.85,
                 k: int = 5, ttl: float | None = None, max_size: int | None = None) -> None:
        self.embedder = embedder
        if store is None:
            from .rag import vector_store
            store = vector_store("memory")
        self.store = store
        self.threshold = threshold
        self.k = k
        self.ttl = ttl
        self.max_size = max_size
        self._entries: OrderedDict[str, _SemEntry] = OrderedDict()
        self._setup = False
        self._lock = threading.Lock()

    def _forget(self, cid: str) -> None:
        """Remove a entrada também do vector store (senão ele cresce sem limite e
        os `k` vizinhos viram entradas mortas, derrubando a taxa de acerto)."""
        self._entries.pop(cid, None)
        try:
            delete = getattr(self.store, "delete", None)
            if callable(delete):
                delete([cid])
            else:  # cada entrada é um "documento" próprio -> apaga todos os chunks dele
                self.store.delete_missing(cid, set())
        except Exception as e:  # store sem remoção (ex.: Mongo): fica só o filtro em memória
            _log.debug("SemanticCache: store não removeu %s (%s)", cid, e)

    # --- busca (comum a sync/async; recebe o embedding já calculado) ---
    def _match(self, method: str, scope: Scope, messages: list[Message], text: str,
               emb: list[float]) -> Completion | None:
        with self._lock:
            if not self._entries:
                return None
            results = self.store.search(embedding=emb, query=text, k=self.k, mode="vector")
            want = _scope_repr(method, scope) + "\x00" + _context_key(messages)
            now = time.time()
            for r in results:
                if r.score is None or r.score < self.threshold:
                    continue
                entry = self._entries.get(r.chunk.id)
                if entry is None or entry.scope != want:
                    continue
                if entry.expiry and entry.expiry < now:
                    self._forget(r.chunk.id)
                    continue
                self._entries.move_to_end(r.chunk.id)
                return hit_copy(entry.comp)
            return None

    def _store_entry(self, method: str, scope: Scope, messages: list[Message], text: str,
                     emb: list[float], comp: Completion) -> None:
        from .rag import Chunk
        with self._lock:
            if not self._setup:
                self.store.setup(len(emb))
                self._setup = True
            cid = uuid.uuid4().hex
            scope_key = _scope_repr(method, scope) + "\x00" + _context_key(messages)
            self.store.add([Chunk(content=text, embedding=emb, id=cid, document_id=cid,
                                  metadata={"scope": scope_key})])
            self._entries[cid] = _SemEntry(
                comp=comp, scope=scope_key,
                expiry=(time.time() + self.ttl) if self.ttl else None,
            )
            now = time.time()
            for morto in [k for k, e in self._entries.items() if e.expiry and e.expiry < now]:
                self._forget(morto)
            while self.max_size and len(self._entries) > self.max_size:
                self._forget(next(iter(self._entries)))  # descarta o mais antigo

    def get(self, method: str, messages: list[Message], scope: Scope) -> Completion | None:
        text = _query_text(messages)
        if not text:
            return None
        return self._match(method, scope, messages, text, self.embedder.embed(text))

    def set(self, method: str, messages: list[Message], scope: Scope, comp: Completion) -> None:
        text = _query_text(messages)
        if not text:
            return
        self._store_entry(method, scope, messages, text, self.embedder.embed(text), comp)

    async def aget(self, method: str, messages: list[Message], scope: Scope) -> Completion | None:
        text = _query_text(messages)
        if not text:
            return None
        return self._match(method, scope, messages, text, await self.embedder.aembed(text))

    async def aset(self, method: str, messages: list[Message], scope: Scope, comp: Completion) -> None:
        text = _query_text(messages)
        if not text:
            return
        self._store_entry(method, scope, messages, text, await self.embedder.aembed(text), comp)
