"""Servidor A2A (Agent2Agent) — transporte HTTP/JSON-RPC opcional.

Expõe um `Agent` da lib como um **servidor A2A** falando o binding JSON-RPC 2.0
do protocolo (https://a2a-protocol.org):

- **descoberta** do Agent Card em `GET /.well-known/agent-card.json` (spec ≥ 0.3;
  o caminho antigo `/.well-known/agent.json` segue servido) e catálogo de
  vários agentes em `GET /agents`;
- **`message/send`** (JSON-RPC, síncrono) → roda `agent.arun` e devolve um `Task`;
- **`message/stream`** (JSON-RPC, SSE) → roda `agent.astream` e emite eventos
  `task` + `status-update` (o último com `final: true`);
- **continuidade** por `contextId`: o histórico de cada conversa é mantido (em
  memória por padrão; injete um `store` dict-like para persistir).

Arquitetura: a **lógica do protocolo** (`A2AHandler`) é Python puro e testável
sem rede; o **wiring ASGI** (`build_a2a_app`) importa Starlette **preguiçosamente**
(extra `jangada-ai[a2a]`), preservando o invariante de que `import jangada_ai` não
exige nenhuma dependência pesada.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
import uuid
import weakref
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable

from .message import Message

_log = logging.getLogger("jangada_ai")

_TERMINAIS = {"completed", "canceled", "failed", "rejected"}
_ERRO_INTERNO = "erro interno ao processar a requisição"


class _InvalidParams(ValueError):
    """Params inválidos do JSON-RPC (-32602)."""


class _TaskNotCancelable(Exception):
    """Task em estado terminal (A2A TaskNotCancelableError, -32002)."""


def _rpc_error(rid: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message}}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _uuid(prefixo: str) -> str:
    return f"{prefixo}-{uuid.uuid4().hex}"


def _text_from_parts(parts: list[dict] | None) -> str:
    """Extrai o texto das `parts` de uma mensagem A2A (ignora não-texto)."""
    out: list[str] = []
    for p in parts or []:
        if isinstance(p, dict) and isinstance(p.get("text"), str):
            out.append(p["text"])
    return "\n".join(out)


def _msg(role: str, texto: str) -> dict[str, Any]:
    return {
        "kind": "message",
        "role": role,
        "messageId": _uuid("msg"),
        "parts": [{"kind": "text", "text": texto}],
    }


class A2AHandler:
    """Lógica do protocolo A2A para um agente (sem nenhuma dependência HTTP).

    Dois modos de prover o agente:

    - **fixo**: `A2AHandler(agent)` — serve sempre a mesma instância;
    - **dinâmico (multi-tenant)**: `A2AHandler(resolver=fn, name="...")` — `fn`
      recebe o **contexto da requisição** (`dict` com headers/auth extraídos pelo
      `build_a2a_app`) e devolve o `Agent` certo para aquele request. Útil quando
      o agente é montado por tenant (ex.: tools com closure no `tenant_id` do JWT).

    `store` mapeia chave → `list[Message]` (histórico fiel da conversa). Com
    `tenant_key` (uma função do contexto → identificador), o histórico é **isolado
    por tenant** (a chave vira `tenant\\x00contextId`), evitando vazar conversa
    entre tenants. O padrão é um dict em memória — passe o seu para persistir
    (a gravação é por **reatribuição** `store[key] = [...]`, então funciona com
    `shelve`/wrappers de Redis, que não enxergam mutação in-place).

    Limites (servidor de vida longa não pode crescer sem teto): `max_tasks`/
    `task_ttl` valem para o registro de tasks (`tasks/get|cancel`); `max_contexts`/
    `context_ttl` valem para o histórico **em memória padrão** — um `store` seu é
    responsabilidade sua (a lib não apaga dados de um store injetado). `None`
    desliga o limite.
    """

    def __init__(
        self,
        agent: Any = None,
        *,
        resolver: Callable[[Any], Any] | None = None,
        name: str | None = None,
        description: str | None = None,
        url: str | None = None,
        version: str = "1.0.0",
        store: dict | None = None,
        tenant_key: Callable[[Any], str] | None = None,
        max_tasks: int | None = 1000,
        task_ttl: float | None = 3600.0,
        max_contexts: int | None = 1000,
        context_ttl: float | None = 3600.0,
        security_schemes: dict[str, Any] | None = None,
        security: list[dict[str, list[str]]] | None = None,
    ) -> None:
        if (agent is None) == (resolver is None):
            raise ValueError("informe exatamente um de `agent` ou `resolver`")
        if resolver is not None and not name:
            raise ValueError("`name` é obrigatório quando se usa `resolver`")
        self.agent = agent
        self._resolver = resolver
        self.name = name or agent.role
        self.description = description
        self.url = url
        self.version = version
        # anunciados no Agent Card (spec ≥0.3): como o cliente deve se autenticar
        # (ex.: {"bearer": {"type": "http", "scheme": "bearer"}}). A validação do
        # token em si é da aplicação (`context_factory`/`resolver`).
        self.security_schemes = security_schemes
        self.security = security
        self._store_interno = store is None
        self._store: dict[str, list[Message]] = store if store is not None else {}
        # taskId -> (criado_em, tenant, Task) — LRU + TTL (para tasks/get|cancel)
        self._tasks: OrderedDict[str, tuple[float, str, dict[str, Any]]] = OrderedDict()
        self._ctx_visto: OrderedDict[str, float] = OrderedDict()  # só store interno
        self.max_tasks, self.task_ttl = max_tasks, task_ttl
        self.max_contexts, self.context_ttl = max_contexts, context_ttl
        self._tenant_key = tenant_key
        # um lock por conversa: duas mensagens simultâneas no mesmo contextId
        # não intercalam o histórico (Weak: some quando ninguém mais segura).
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    # --- resolução do agente por request ---
    def _agent(self, context: Any) -> Any:
        return self.agent if self._resolver is None else self._resolver(context)

    def _tenant(self, context: Any) -> str:
        return (
            self._tenant_key(context)
            if (self._tenant_key and context is not None)
            else ""
        )

    # --- descoberta ---
    def agent_card(self, context: Any = None) -> dict[str, Any]:
        # com resolver e sem contexto (descoberta), monta um card "estático" do
        # serviço (skills só ficam disponíveis quando há um agente para inspecionar).
        seguranca: dict[str, Any] = {}
        if self.security_schemes:
            seguranca["security_schemes"] = self.security_schemes
        if self.security:
            seguranca["security"] = self.security
        if self._resolver is not None and context is None:
            card = {
                "protocolVersion": "0.3.0",
                "name": self.name,
                "description": self.description or self.name,
                "version": self.version,
                "url": self.url,
                "preferredTransport": "JSONRPC",
                "capabilities": {"streaming": True, "pushNotifications": False},
                "defaultInputModes": ["text/plain"],
                "defaultOutputModes": ["text/plain"],
                "skills": [],
            }
            if self.security_schemes:
                card["securitySchemes"] = self.security_schemes
            if self.security:
                card["security"] = self.security
            return card
        # só passa os kwargs de segurança quando configurados: agentes duck-typed
        # (fora da lib) podem ter um `card()` que não os aceita.
        card = self._agent(context).card(url=self.url, version=self.version, **seguranca)
        card["name"] = self.name
        if self.description:
            card["description"] = self.description
        return card

    # --- histórico por contexto (isolado por tenant) ---
    def _key(self, tenant: str, ctx: str) -> str:
        return f"{tenant}\x00{ctx}"

    def _history(self, tenant: str, ctx: str) -> list[Message]:
        return list(self._store.get(self._key(tenant, ctx), []))

    def _remember(self, tenant: str, ctx: str, pergunta: str, resposta: str) -> None:
        key = self._key(tenant, ctx)
        h = list(self._store.get(key, []))
        h.append(Message("user", pergunta))
        h.append(Message("assistant", resposta))
        self._store[key] = h  # reatribui: stores persistentes só gravam assim
        if self._store_interno:
            agora = time.monotonic()
            self._ctx_visto[key] = agora
            self._ctx_visto.move_to_end(key)
            self._podar(self._ctx_visto, self.max_contexts, self.context_ttl, agora,
                        idade=lambda v: v, ao_remover=lambda k: self._store.pop(k, None))

    @staticmethod
    def _podar(od: OrderedDict, maximo: int | None, ttl: float | None, agora: float,
               *, idade: Callable[[Any], float], ao_remover: Callable[[str], Any] | None = None) -> None:
        mortos = [k for k, v in od.items() if ttl is not None and agora - idade(v) > ttl]
        if maximo is not None:
            excesso = len(od) - len(mortos) - maximo
            if excesso > 0:
                vivos = [k for k in od if k not in set(mortos)]
                mortos.extend(vivos[:excesso])
        for k in mortos:
            od.pop(k, None)
            if ao_remover:
                ao_remover(k)

    def _lock(self, tenant: str, ctx: str) -> asyncio.Lock:
        key = self._key(tenant, ctx)
        lock = self._locks.get(key)
        if lock is None:
            lock = self._locks[key] = asyncio.Lock()
        return lock

    def _guardar_task(self, tenant: str, task: dict[str, Any]) -> None:
        agora = time.monotonic()
        self._tasks[task["id"]] = (agora, tenant, task)
        self._tasks.move_to_end(task["id"])
        self._podar(self._tasks, self.max_tasks, self.task_ttl, agora, idade=lambda v: v[0])

    def _buscar_task(self, params: dict[str, Any], context: Any) -> dict[str, Any]:
        tid = params.get("id")
        item = self._tasks.get(tid) if isinstance(tid, str) else None
        expirou = (item is not None and self.task_ttl is not None
                   and time.monotonic() - item[0] > self.task_ttl)
        # task de OUTRO tenant responde igual a "não existe" (não vaza existência)
        if item is None or expirou or item[1] != self._tenant(context):
            if expirou:
                self._tasks.pop(tid, None)
            raise KeyError(f"task desconhecida: {tid}")
        return item[2]

    @staticmethod
    def _pergunta(params: dict[str, Any]) -> tuple[dict[str, Any], str]:
        msg = params.get("message") if isinstance(params, dict) else None
        if not isinstance(msg, dict):
            raise _InvalidParams("params.message é obrigatório")
        pergunta = _text_from_parts(msg.get("parts"))
        if not pergunta.strip():
            raise _InvalidParams("a mensagem não tem nenhuma part de texto")
        return msg, pergunta

    @staticmethod
    async def _arun(agent: Any, pergunta: str, history: list[Message]) -> Any:
        if hasattr(agent, "arun"):
            return await agent.arun(pergunta, history=history)
        # agente só-sync: numa thread, pra não travar o event loop do servidor
        return await asyncio.to_thread(agent.run, pergunta, history=history)

    def _task(
        self, task_id: str, ctx: str, state: str, texto: str, pergunta: str
    ) -> dict[str, Any]:
        return {
            "kind": "task",
            "id": task_id,
            "contextId": ctx,
            "status": {
                "state": state,
                "timestamp": _now(),
                "message": _msg("agent", texto),
            },
            "artifacts": [
                {
                    "artifactId": _uuid("art"),
                    "name": "resposta",
                    "parts": [{"kind": "text", "text": texto}],
                }
            ],
            "history": [_msg("user", pergunta)],
        }

    # --- métodos JSON-RPC ---
    async def message_send(
        self, params: dict[str, Any], context: Any = None
    ) -> dict[str, Any]:
        msg, pergunta = self._pergunta(params)
        ctx = msg.get("contextId") or _uuid("ctx")
        tenant = self._tenant(context)
        task_id = _uuid("task")
        async with self._lock(tenant, ctx):
            res = await self._arun(self._agent(context), pergunta, self._history(tenant, ctx))
            self._remember(tenant, ctx, pergunta, res.text)
        task = self._task(task_id, ctx, "completed", res.text, pergunta)
        self._guardar_task(tenant, task)
        return task

    def tasks_get(self, params: dict[str, Any], context: Any = None) -> dict[str, Any]:
        """`tasks/get` — recupera um `Task` por id (erro se desconhecido ou de
        outro tenant)."""
        return self._buscar_task(params, context)

    def tasks_cancel(self, params: dict[str, Any], context: Any = None) -> dict[str, Any]:
        """`tasks/cancel` — cancela um `Task` ainda em andamento (um `message/stream`
        em curso para no próximo token). Task em estado terminal →
        `TaskNotCancelableError` (-32002), como manda a spec."""
        task = self._buscar_task(params, context)
        estado = (task.get("status") or {}).get("state")
        if estado in _TERMINAIS:
            raise _TaskNotCancelable(f"task {task['id']} já está em estado terminal ({estado})")
        task["status"] = {"state": "canceled", "timestamp": _now()}
        return task

    async def message_stream(
        self, params: dict[str, Any], context: Any = None
    ) -> AsyncIterator[dict[str, Any]]:
        """Emite os eventos do `message/stream` (Task inicial → status-updates).
        Uma falha no meio vira um `status-update` `failed` com `final: true` — o
        cliente nunca fica com o SSE cortado sem desfecho."""
        msg, pergunta = self._pergunta(params)
        ctx = msg.get("contextId") or _uuid("ctx")
        tenant = self._tenant(context)
        task_id = _uuid("task")
        inicial = {
            "kind": "task",
            "id": task_id,
            "contextId": ctx,
            "status": {"state": "working", "timestamp": _now()},
            "artifacts": [],
            "history": [_msg("user", pergunta)],
        }
        self._guardar_task(tenant, inicial)  # `tasks/cancel` enxerga a task em curso
        yield dict(inicial)

        def _final(state: str, texto: str) -> dict[str, Any]:
            return {
                "kind": "status-update",
                "taskId": task_id,
                "contextId": ctx,
                "status": {"state": state, "timestamp": _now(), "message": _msg("agent", texto)},
                "final": True,
            }

        partes: list[str] = []
        try:
            async with self._lock(tenant, ctx):
                async for token in self._agent(context).astream(
                    pergunta, history=self._history(tenant, ctx)
                ):
                    if inicial["status"]["state"] == "canceled":
                        break
                    partes.append(token)
                    yield {
                        "kind": "status-update",
                        "taskId": task_id,
                        "contextId": ctx,
                        "status": {
                            "state": "working",
                            "timestamp": _now(),
                            "message": _msg("agent", token),
                        },
                        "final": False,
                    }
                texto = "".join(partes)
                if inicial["status"]["state"] == "canceled":
                    yield _final("canceled", texto)
                    return
                self._remember(tenant, ctx, pergunta, texto)
        except Exception:
            _log.exception("A2A message/stream falhou (task %s)", task_id)
            self._guardar_task(tenant, self._task(task_id, ctx, "failed", _ERRO_INTERNO, pergunta))
            yield _final("failed", _ERRO_INTERNO)
            return
        self._guardar_task(tenant, self._task(task_id, ctx, "completed", texto, pergunta))
        yield _final("completed", texto)

    async def handle_rpc(
        self, body: dict[str, Any], context: Any = None
    ) -> dict[str, Any]:
        """Despacha um JSON-RPC **não-streaming** e devolve o envelope de resposta."""
        if not isinstance(body, dict):  # batch (lista) ou lixo: não suportado
            return _rpc_error(None, -32600, "requisição JSON-RPC inválida (esperado um objeto)")
        rid = body.get("id")
        method = body.get("method")
        params = body.get("params") or {}
        if not isinstance(method, str) or not isinstance(params, dict):
            return _rpc_error(rid, -32600, "requisição JSON-RPC inválida")
        try:
            if method == "message/send":
                result = await self.message_send(params, context)
            elif method == "tasks/get":
                result = self.tasks_get(params, context)
            elif method == "tasks/cancel":
                result = self.tasks_cancel(params, context)
            else:
                return _rpc_error(rid, -32601, f"método não suportado: {method}")
            return {"jsonrpc": "2.0", "id": rid, "result": result}
        except KeyError as e:  # task inexistente (TaskNotFoundError do A2A)
            return _rpc_error(rid, -32001, str(e).strip("'"))
        except _TaskNotCancelable as e:
            return _rpc_error(rid, -32002, str(e))
        except _InvalidParams as e:
            return _rpc_error(rid, -32602, str(e))
        except Exception:
            # detalhe (mensagem do provider, URL interna, caminho de arquivo) fica
            # no LOG do servidor; o cliente recebe só uma mensagem genérica.
            _log.exception("A2A %s falhou", method)
            return _rpc_error(rid, -32603, _ERRO_INTERNO)


def request_context(request: Any) -> dict[str, Any]:
    """Extrai o contexto de um `Request` Starlette para o resolver/tenant_key.

    Entrega os headers crus e o `Authorization` — **não** decodifica JWT (isso é
    responsabilidade da aplicação: o seu `resolver`/`tenant_key` lê daqui). Passe
    um `context_factory` ao `build_a2a_app` para enriquecer (ex.: validar o token).
    """
    headers = {k.lower(): v for k, v in request.headers.items()}
    return {"headers": headers, "auth": headers.get("authorization")}


def build_a2a_app(
    handlers: A2AHandler | list[A2AHandler],
    *,
    path: str = "/",
    context_factory: Callable[[Any], Any] = request_context,
) -> Any:
    """Monta um app **Starlette** (ASGI) servindo um ou mais agentes via A2A.

    Rotas:
    - `GET /.well-known/agent-card.json` (spec ≥ 0.3) e `GET /.well-known/agent.json`
      (legado) → Agent Card do agente principal (o 1º);
    - `GET /agents` → catálogo (lista de Agent Cards);
    - `POST {path}` (e `POST /agents/{name}`) → JSON-RPC: `message/send`
      (resposta JSON) e `message/stream` (resposta `text/event-stream`).

    `context_factory(request)` produz o **contexto da requisição** repassado ao
    `resolver`/`tenant_key` do handler (multi-tenant). O padrão extrai
    headers/`Authorization`; troque-o para validar/decodificar o JWT antes.

    Importa Starlette aqui dentro (extra `jangada-ai[a2a]`).
    """
    try:
        from starlette.applications import Starlette
        from starlette.responses import JSONResponse, StreamingResponse
        from starlette.routing import Route
    except ImportError as exc:
        raise ImportError('Instale: pip install "jangada-ai[a2a]" (starlette)') from exc

    hs = [handlers] if isinstance(handlers, A2AHandler) else list(handlers)
    by_name = {h.name: h for h in hs}
    primary = hs[0]

    async def _dispatch(handler: A2AHandler, request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(_rpc_error(None, -32700, "JSON inválido"))
        context = context_factory(request)
        if inspect.isawaitable(context):  # context_factory async (ex.: valida JWT)
            context = await context
        if isinstance(body, dict) and body.get("method") == "message/stream":
            params = body.get("params") or {}
            try:  # valida ANTES de abrir o SSE: erro de params sai como JSON-RPC
                handler._pergunta(params)
            except _InvalidParams as e:
                return JSONResponse(_rpc_error(body.get("id"), -32602, str(e)))

            async def eventos():
                async for ev in handler.message_stream(params, context):
                    payload = {"jsonrpc": "2.0", "id": body.get("id"), "result": ev}
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            return StreamingResponse(eventos(), media_type="text/event-stream")
        return JSONResponse(await handler.handle_rpc(body, context))

    async def well_known(request):
        return JSONResponse(primary.agent_card())

    async def catalogo(request):
        return JSONResponse([h.agent_card() for h in hs])

    async def rpc_primary(request):
        return await _dispatch(primary, request)

    async def rpc_named(request):
        handler = by_name.get(request.path_params["name"])
        if handler is None:
            return JSONResponse({"error": "agente desconhecido"}, status_code=404)
        return await _dispatch(handler, request)

    rotas = [
        Route("/.well-known/agent-card.json", well_known, methods=["GET"]),
        Route("/.well-known/agent.json", well_known, methods=["GET"]),  # legado (spec 0.2.x)
        Route("/agents", catalogo, methods=["GET"]),
        Route("/agents/{name}", rpc_named, methods=["POST"]),
        Route(path, rpc_primary, methods=["POST"]),
    ]
    return Starlette(routes=rotas)
