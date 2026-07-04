"""Servidor A2A (Agent2Agent) — transporte HTTP/JSON-RPC opcional.

Expõe um `Agent` da lib como um **servidor A2A** falando o binding JSON-RPC 2.0
do protocolo (https://a2a-protocol.org):

- **descoberta** do Agent Card em `GET /.well-known/agent.json` e catálogo de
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

import json
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable

from .message import Message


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
    entre tenants. O padrão é um dict em memória — passe o seu para persistir.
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
        self._store: dict[str, list[Message]] = store if store is not None else {}
        self._tasks: dict[
            str, dict[str, Any]
        ] = {}  # taskId -> Task (para tasks/get|cancel)
        self._tenant_key = tenant_key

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
        if self._resolver is not None and context is None:
            return {
                "name": self.name,
                "description": self.description or self.name,
                "version": self.version,
                "url": self.url,
                "capabilities": {"streaming": True, "pushNotifications": False},
                "defaultInputModes": ["text/plain"],
                "defaultOutputModes": ["text/plain"],
                "skills": [],
            }
        card = self._agent(context).card(url=self.url, version=self.version)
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
        h = self._store.setdefault(self._key(tenant, ctx), [])
        h.append(Message("user", pergunta))
        h.append(Message("assistant", resposta))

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
        msg = params.get("message") or {}
        pergunta = _text_from_parts(msg.get("parts"))
        ctx = msg.get("contextId") or _uuid("ctx")
        tenant = self._tenant(context)
        task_id = _uuid("task")
        res = await self._agent(context).arun(
            pergunta, history=self._history(tenant, ctx)
        )
        self._remember(tenant, ctx, pergunta, res.text)
        task = self._task(task_id, ctx, "completed", res.text, pergunta)
        self._tasks[task_id] = task
        return task

    def tasks_get(self, params: dict[str, Any]) -> dict[str, Any]:
        """`tasks/get` — recupera um `Task` por id (erro se desconhecido)."""
        task = self._tasks.get(params.get("id"))
        if task is None:
            raise KeyError(f"task desconhecida: {params.get('id')}")
        return task

    def tasks_cancel(self, params: dict[str, Any]) -> dict[str, Any]:
        """`tasks/cancel` — marca um `Task` como `canceled` (se ainda existir)."""
        task = self._tasks.get(params.get("id"))
        if task is None:
            raise KeyError(f"task desconhecida: {params.get('id')}")
        task["status"] = {"state": "canceled", "timestamp": _now()}
        return task

    async def message_stream(
        self, params: dict[str, Any], context: Any = None
    ) -> AsyncIterator[dict[str, Any]]:
        """Emite os eventos do `message/stream` (Task inicial → status-updates)."""
        msg = params.get("message") or {}
        pergunta = _text_from_parts(msg.get("parts"))
        ctx = msg.get("contextId") or _uuid("ctx")
        tenant = self._tenant(context)
        task_id = _uuid("task")
        yield {
            "kind": "task",
            "id": task_id,
            "contextId": ctx,
            "status": {"state": "working", "timestamp": _now()},
            "artifacts": [],
            "history": [_msg("user", pergunta)],
        }
        partes: list[str] = []
        async for token in self._agent(context).astream(
            pergunta, history=self._history(tenant, ctx)
        ):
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
        self._remember(tenant, ctx, pergunta, texto)
        self._tasks[task_id] = self._task(task_id, ctx, "completed", texto, pergunta)
        yield {
            "kind": "status-update",
            "taskId": task_id,
            "contextId": ctx,
            "status": {
                "state": "completed",
                "timestamp": _now(),
                "message": _msg("agent", texto),
            },
            "final": True,
        }

    async def handle_rpc(
        self, body: dict[str, Any], context: Any = None
    ) -> dict[str, Any]:
        """Despacha um JSON-RPC **não-streaming** e devolve o envelope de resposta."""
        rid = body.get("id")
        method = body.get("method")
        params = body.get("params") or {}
        try:
            if method == "message/send":
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": await self.message_send(params, context),
                }
            if method == "tasks/get":
                return {"jsonrpc": "2.0", "id": rid, "result": self.tasks_get(params)}
            if method == "tasks/cancel":
                return {
                    "jsonrpc": "2.0",
                    "id": rid,
                    "result": self.tasks_cancel(params),
                }
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32601, "message": f"método não suportado: {method}"},
            }
        except KeyError as e:  # task inexistente (TaskNotFoundError do A2A)
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32001, "message": str(e).strip("'")},
            }
        except Exception as e:  # JSON-RPC internal error
            return {
                "jsonrpc": "2.0",
                "id": rid,
                "error": {"code": -32603, "message": str(e)},
            }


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
    - `GET /.well-known/agent.json` → Agent Card do agente principal (o 1º);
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
        body = await request.json()
        context = context_factory(request)
        if body.get("method") == "message/stream":

            async def eventos():
                async for ev in handler.message_stream(
                    body.get("params") or {}, context
                ):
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
        Route("/.well-known/agent.json", well_known, methods=["GET"]),
        Route("/agents", catalogo, methods=["GET"]),
        Route("/agents/{name}", rpc_named, methods=["POST"]),
        Route(path, rpc_primary, methods=["POST"]),
    ]
    return Starlette(routes=rotas)
