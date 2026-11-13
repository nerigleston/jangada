"""Servidor MCP nativo (opt-in): exponha suas funções/`Agent` como um **servidor
MCP** para clientes (Claude Desktop, Cursor, outro agente) consumirem.

Construído sobre o `Server` low-level do SDK oficial (`mcp`, extra
`jangada-ai[mcp]`) — o **protocolo**, não o framework FastMCP. É o lado servidor
equivalente ao `MCPClient` (que é o lado cliente, em `mcp.py`). Reaproveita o
`tools.py` do jangada: o schema das ferramentas sai da assinatura/anotações.

    from jangada_ai import serve_mcp

    def soma(a: int, b: int) -> int:
        "Soma dois números."
        return a + b

    serve_mcp("minha-calc", tools=[soma])     # transporte stdio (Claude Desktop/Cursor)

Expor um agente inteiro como uma ferramenta `ask`:

    from jangada_ai import Agent, LLM, serve_mcp
    agente = Agent(LLM("openai", "gpt-4o-mini"), role="suporte", tools=[soma])
    serve_mcp("suporte", agent=agente)

Catálogo grande? `code_mode=True` troca as N tools por `search`/`get_schema`/
`execute` (o cliente escreve Python que chama as tools num sandbox) — veja
`mcp_code_mode.py`.

Quem chamou? Dentro de uma ferramenta servida por HTTP, `request_headers()` dá os
headers da chamada atual e `current_user()` lê a identidade que o gateway do
jangada Cloud manda (`x-jangada-user-*`, `x-jangada-claims`):

    from jangada_ai import current_user

    def meus_pedidos() -> list:
        "Lista os pedidos de quem está chamando."
        usuario = current_user()          # None fora do jangada Cloud / no stdio
        return buscar_pedidos(usuario.email) if usuario else []
"""
from __future__ import annotations

import base64
import inspect
import json
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import unquote

from .mcp_code_mode import as_code_mode, descricao_atual
from .tools import Tool, to_tool


# ─── quem chamou (headers da requisição HTTP atual) ─────────────────────────
# Posto pelo handler do MCP a partir da requisição que o SDK entrega
# (`request_context.request` no mcp 1.x, `ctx.request` no 2.x), na MESMA task que
# executa a ferramenta. Por isso vale também com sessão (stateful): um ContextVar
# posto no ASGI ficaria com os headers da 1ª requisição da sessão. O `anyio`
# copia o contexto para a thread das ferramentas síncronas.
_HEADERS: ContextVar[dict[str, str] | None] = ContextVar("jangada_mcp_request_headers", default=None)


def request_headers() -> dict[str, str]:
    """Headers HTTP da chamada MCP atual (nomes em minúsculas).

    Vazio fora de uma chamada (ex.: no transporte stdio, que não tem HTTP).
    Use dentro das ferramentas, do `tool_filter` e do `tool_description`."""
    return dict(_HEADERS.get() or {})


@dataclass(frozen=True)
class CurrentUser:
    """Quem está chamando, como o gateway do jangada Cloud informa.

    `claims` só existe no modo OAuth externo: é o `jangada_claims` que o servidor
    OAuth do produto devolveu na introspecção (empresa, permissões, credenciais)."""

    id: str
    email: str | None = None
    name: str | None = None
    claims: Any = None


def _claims(bruto: str | None) -> Any:
    if not bruto:
        return None
    try:
        return json.loads(base64.urlsafe_b64decode(bruto + "=" * (-len(bruto) % 4)))
    except (ValueError, TypeError):
        return None


def current_user() -> CurrentUser | None:
    """Identidade de quem chamou, lida dos headers `x-jangada-user-*`.

    `None` quando não há usuário: modo Token do jangada Cloud, servidor fora do
    jangada Cloud ou transporte stdio. Os headers `x-jangada-*` só são confiáveis
    atrás do gateway do jangada Cloud (ele remove os que vêm do cliente); num
    servidor exposto direto, qualquer um poderia mandá-los."""
    h = _HEADERS.get() or {}
    uid = h.get("x-jangada-user-id")
    if not uid:
        return None
    nome = h.get("x-jangada-user-name")
    return CurrentUser(
        id=uid,
        email=h.get("x-jangada-user-email") or None,
        name=unquote(nome) if nome else None,
        claims=_claims(h.get("x-jangada-claims")),
    )


def _headers_de(request: Any) -> dict[str, str] | None:
    """Headers de uma `starlette.Request` (ou `None` se não houver requisição HTTP)."""
    headers = getattr(request, "headers", None)
    if headers is None:
        return None
    try:
        return {str(k).lower(): str(v) for k, v in headers.items()}
    except Exception:  # objeto inesperado do SDK: melhor sem headers do que quebrar a tool
        return None


def _stringify(out: Any) -> str:
    if isinstance(out, str):
        return out
    text = getattr(out, "text", None)  # Completion-like
    if isinstance(text, str):
        return text
    try:
        return json.dumps(out, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(out)


def _agent_tool(agent: Any) -> Callable[..., Any]:
    async def ask(question: str) -> str:
        """Faz uma pergunta ao agente; ele decide as ferramentas e responde."""
        if hasattr(agent, "arun"):
            res = agent.arun(question)
            res = await res if inspect.isawaitable(res) else res
        else:  # agente só-sync: fora do event loop, pra não travar as outras sessões
            res = await _run_sync(agent.run, question)
        return _stringify(res)

    return ask


async def _run_sync(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Roda uma função SÍNCRONA numa thread — uma tool que faz I/O bloqueante
    (ex.: `requests.get`) não pode parar o event loop de todas as sessões."""
    import functools

    import anyio

    return await anyio.to_thread.run_sync(functools.partial(fn, *args, **kwargs))


async def _executar(fn: Callable[..., Any], arguments: dict | None) -> Any:
    if inspect.iscoroutinefunction(fn):
        return await fn(**(arguments or {}))
    out = await _run_sync(fn, **(arguments or {}))
    return await out if inspect.isawaitable(out) else out


def _collect(tools: list[Any] | None, agent: Any) -> tuple[list[Tool], dict[str, Callable]]:
    """Normaliza tools (callables/Pydantic/dict/Tool) em (specs, name->callable)."""
    specs: list[Tool] = []
    funcs: dict[str, Callable] = {}
    for t in tools or []:
        spec = to_tool(t)
        if spec.func is None:
            raise ValueError(
                f"a ferramenta '{spec.name}' não é executável (passe uma função, "
                "não só um schema, para servir via MCP)"
            )
        specs.append(spec)
        funcs[spec.name] = spec.func
    if agent is not None:
        spec = to_tool(_agent_tool(agent))
        specs.append(spec)
        funcs[spec.name] = spec.func
    if not specs:
        raise ValueError("informe ao menos uma tool ou um agent para servir")
    return specs, funcs


def _identidade(server_cls: Any, *, title: str | None, version: str | None,
                website_url: str | None, icons: list[Any] | None) -> dict[str, Any]:
    """kwargs de identidade do servidor (vão no `serverInfo` do `initialize`).

    Só passa o que o `Server` instalado aceita: o `mcp` 1.x não tem `title`, e
    versões antigas não têm `icons`/`website_url` — nesses casos o campo é
    ignorado com um aviso, em vez de derrubar o servidor. `icons` aceita URLs
    (str) ou dicts no formato do protocolo (`{"src", "mimeType", "sizes"}`)."""
    import inspect
    import warnings

    import mcp.types as mt

    pedidos: dict[str, Any] = {"title": title, "version": version, "website_url": website_url}
    if icons:
        pedidos["icons"] = [
            mt.Icon.model_validate({"src": i} if isinstance(i, str) else i) for i in icons
        ]
    aceitos = inspect.signature(server_cls.__init__).parameters
    saida: dict[str, Any] = {}
    for chave, valor in pedidos.items():
        if valor is None:
            continue
        if chave in aceitos:
            saida[chave] = valor
        else:
            warnings.warn(f"o pacote `mcp` instalado não suporta `{chave}` no servidor; ignorado",
                          stacklevel=3)
    return saida


def _permitidas(tool_filter: Callable[[], Any] | None) -> set[str] | None:
    """Nomes liberados nesta requisição (`None` = todos)."""
    if tool_filter is None:
        return None
    nomes = tool_filter()
    return None if nomes is None else set(nomes)


def build_mcp_server(name: str = "jangada", *, tools: list[Any] | None = None, agent: Any = None,
                     code_mode: Any = False, title: str | None = None, version: str | None = None,
                     website_url: str | None = None, icons: list[Any] | None = None,
                     tool_filter: Callable[[], Any] | None = None,
                     tool_description: Callable[[str, str], str | None] | None = None):
    """Monta (sem rodar) um `Server` MCP que expõe as `tools`/`agent`. Útil para
    plugar num runner próprio. Use `serve_mcp(...)` para rodar direto (stdio).

    `code_mode=True` (ou um `CodeMode(...)`) expõe só as meta-ferramentas
    `search`/`get_schema`/`execute` no lugar do catálogo (extra `[code-mode]`).

    `title`/`version`/`website_url`/`icons` vão no `serverInfo` do handshake — é
    de onde clientes como o Claude tiram o nome bonito e o ícone do conector.
    `icons`: lista de URLs ou de dicts `{"src", "mimeType", "sizes"}`.

    `tool_filter`: função sem argumentos chamada a cada `tools/list` e `tools/call`
    que devolve os nomes das tools liberadas (ou `None` para todas) — permissões
    por usuário/tenant, lidas de um `ContextVar` posto pelo middleware HTTP. Uma
    tool fora da lista some da listagem e responde como desconhecida. No Code Mode
    o filtro vale para o `search`, o `get_schema` e o `call_tool` do sandbox; as
    meta-ferramentas continuam visíveis.

    `tool_description`: função `(nome, descrição) -> descrição` chamada a cada
    requisição para cada tool mostrada (no `tools/list` e, no Code Mode, no `search`
    e no `get_schema`); devolva `None` para manter a original. Serve para instruções
    por usuário/tenant, lidas de um `ContextVar` como no `tool_filter`."""
    try:
        from mcp.server.lowlevel import Server  # lazy (extra [mcp])
        import mcp.types as mt
    except ImportError as exc:
        raise ImportError('Instale: pip install "jangada-ai[mcp]"') from exc

    specs, funcs = _collect(tools, agent)
    cm = as_code_mode(code_mode)
    sempre: set[str] = set()  # visíveis com qualquer filtro (meta-ferramentas do Code Mode)
    if cm is not None:
        specs, funcs = cm.wrap(specs, funcs, _executar, tool_filter=tool_filter,
                               tool_description=tool_description)
        # o filtro age dentro das meta-ferramentas e nas tools `direct` do Code Mode
        sempre = {s.name for s in specs} - set(cm.direct)

    def _mcp_tool(s: Tool) -> Any:
        extra = {"annotations": mt.ToolAnnotations.model_validate(s.annotations)} if s.annotations else {}
        base = descricao_atual(s)  # Code Mode sem discovery: catálogo filtrado por requisição
        descricao = (tool_description(s.name, base) if tool_description else None) or base
        return mt.Tool(name=s.name, description=descricao, inputSchema=s.parameters, **extra)

    def _tools() -> list[Any]:
        ok = _permitidas(tool_filter)
        return [_mcp_tool(s) for s in specs if ok is None or s.name in ok or s.name in sempre]

    async def _run_tool(tool_name: str, arguments: dict | None) -> list[Any]:
        ok = _permitidas(tool_filter)
        livre = ok is None or tool_name in ok or tool_name in sempre
        fn = funcs.get(tool_name) if livre else None
        if fn is None:
            raise ValueError(f"ferramenta desconhecida: {tool_name}")
        out = await _executar(fn, arguments)
        return [mt.TextContent(type="text", text=_stringify(out))]

    ident = _identidade(Server, title=title, version=version, website_url=website_url, icons=icons)

    if hasattr(Server, "list_tools"):  # mcp 1.x: handlers por decorator
        server = Server(name, **ident)

        def _req_1x() -> Any:
            try:
                return getattr(server.request_context, "request", None)
            except LookupError:  # fora de uma requisição
                return None

        @server.list_tools()
        async def _list_tools() -> list[Any]:
            marca = _HEADERS.set(_headers_de(_req_1x()))
            try:
                return _tools()
            finally:
                _HEADERS.reset(marca)

        @server.call_tool()
        async def _call_tool(tool_name: str, arguments: dict | None) -> list[Any]:
            marca = _HEADERS.set(_headers_de(_req_1x()))
            try:
                return await _run_tool(tool_name, arguments)
            finally:
                _HEADERS.reset(marca)

        return server

    # mcp 2.x: handlers no construtor, recebem (ctx, params) e devolvem o Result
    async def _on_list_tools(ctx: Any, params: Any) -> Any:
        marca = _HEADERS.set(_headers_de(getattr(ctx, "request", None)))
        try:
            return mt.ListToolsResult(tools=_tools())
        finally:
            _HEADERS.reset(marca)

    async def _on_call_tool(ctx: Any, params: Any) -> Any:
        marca = _HEADERS.set(_headers_de(getattr(ctx, "request", None)))
        try:
            content = await _run_tool(params.name, params.arguments)
        except Exception as exc:  # erro da tool vira resultado isError (como no 1.x)
            return mt.CallToolResult(
                content=[mt.TextContent(type="text", text=str(exc))], isError=True)
        finally:
            _HEADERS.reset(marca)
        return mt.CallToolResult(content=content)

    return Server(name, on_list_tools=_on_list_tools, on_call_tool=_on_call_tool, **ident)


def _security(security_settings: Any, allowed_hosts: list[str] | None,
              allowed_origins: list[str] | None) -> Any:
    """Proteção contra DNS rebinding do transporte HTTP. `security_settings`
    (um `TransportSecuritySettings` do `mcp`) tem prioridade; senão, monta a
    partir de `allowed_hosts`/`allowed_origins`."""
    if security_settings is not None or (allowed_hosts is None and allowed_origins is None):
        return security_settings
    from mcp.server.transport_security import TransportSecuritySettings

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(allowed_hosts or []),
        allowed_origins=list(allowed_origins or []),
    )


def _bearer_guard(app: Any, token: str) -> Any:
    """Middleware ASGI mínimo: exige `Authorization: Bearer <token>`."""
    import hmac

    esperado = f"Bearer {token}".encode()

    async def guarded(scope, receive, send):
        if scope.get("type") == "http":
            recebido = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(recebido, esperado):
                await send({"type": "http.response.start", "status": 401, "headers": [
                    (b"content-type", b"application/json"),
                    (b"www-authenticate", b"Bearer"),
                ]})
                await send({"type": "http.response.body", "body": b'{"error":"unauthorized"}'})
                return
        await app(scope, receive, send)

    return guarded


def build_mcp_app(
    name: str = "jangada",
    *,
    tools: list[Any] | None = None,
    agent: Any = None,
    code_mode: Any = False,
    title: str | None = None,
    version: str | None = None,
    website_url: str | None = None,
    icons: list[Any] | None = None,
    tool_filter: Callable[[], Any] | None = None,
    tool_description: Callable[[str, str], str | None] | None = None,
    path: str = "/mcp",
    json_response: bool = True,
    stateless: bool = False,
    auth_token: str | None = None,
    security_settings: Any = None,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
):
    """App ASGI (Starlette) que serve o MCP por **streamable-HTTP** no `path`.

    Para montar num servidor próprio (FastAPI/Starlette) ou rodar com uvicorn.
    Requer `starlette` (e um servidor ASGI como `uvicorn`).

    Segurança (opcional, recomendado fora de localhost): `auth_token=` exige
    `Authorization: Bearer <token>` (401 sem ele); `allowed_hosts=`/
    `allowed_origins=` (ou um `security_settings=TransportSecuritySettings(...)`)
    ligam a proteção contra DNS rebinding do SDK. Sem nenhum dos dois, o
    endpoint fica ABERTO — só exponha em rede confiável."""
    import contextlib
    import warnings

    try:
        from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
        from starlette.applications import Starlette
        from starlette.routing import Mount
    except ImportError as exc:
        raise ImportError('Instale: pip install "jangada-ai[mcp]" (mcp + starlette)') from exc

    if agent is not None and getattr(agent, "memory", None) is not None:
        warnings.warn(
            "serve_mcp/build_mcp_app: o `agent` tem `memory` e é COMPARTILHADO por "
            "todos os clientes HTTP — o que um cliente disser pode aparecer para outro. "
            "Use um agente sem memória (ou uma instância por tenant).",
            stacklevel=2,
        )

    server = build_mcp_server(name, tools=tools, agent=agent, code_mode=code_mode,
                              title=title, version=version, website_url=website_url, icons=icons,
                              tool_filter=tool_filter, tool_description=tool_description)
    security = _security(security_settings, allowed_hosts, allowed_origins)

    # O `StreamableHTTPSessionManager.run()` só aceita UMA chamada por instância.
    # Um manager novo a cada ciclo de lifespan deixa o app reutilizável quando o
    # lifespan roda mais de uma vez (ex.: Mangum na Lambda dispara startup+shutdown
    # a cada invocação de um container quente).
    atual: dict[str, Any] = {}

    async def _handle(scope, receive, send):
        manager = atual.get("manager")
        if manager is None:
            raise RuntimeError("o app MCP precisa do lifespan rodando (startup) antes das requisições")
        await manager.handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        manager = StreamableHTTPSessionManager(
            app=server, json_response=json_response, stateless=stateless,
            security_settings=security,
        )
        async with manager.run():
            atual["manager"] = manager
            try:
                yield
            finally:
                atual.pop("manager", None)

    handler = _bearer_guard(_handle, auth_token) if auth_token else _handle
    return Starlette(routes=[Mount(path, app=handler)], lifespan=lifespan)


def serve_mcp(
    name: str = "jangada",
    *,
    tools: list[Any] | None = None,
    agent: Any = None,
    code_mode: Any = False,
    title: str | None = None,
    version: str | None = None,
    website_url: str | None = None,
    icons: list[Any] | None = None,
    tool_filter: Callable[[], Any] | None = None,
    tool_description: Callable[[str, str], str | None] | None = None,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8000,
    path: str = "/mcp",
    auth_token: str | None = None,
    security_settings: Any = None,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
) -> None:
    """Sobe o servidor MCP (bloqueante).

    - `transport="stdio"` (padrão): usado por Claude Desktop/Cursor.
    - `transport="streamable-http"`: sobe via uvicorn em `host:port` no `path`
      (precisa de `starlette` + `uvicorn`).

    Reúne tools (funções) e/ou um `agent` (vira a tool `ask`); `code_mode=True`
    troca o catálogo por `search`/`get_schema`/`execute` (veja `build_mcp_server`). No HTTP,
    `auth_token=`/`allowed_hosts=`/`allowed_origins=`/`security_settings=` são
    repassados ao `build_mcp_app` (veja lá)."""
    if transport == "stdio":
        import anyio

        from mcp.server.stdio import stdio_server

        server = build_mcp_server(name, tools=tools, agent=agent, code_mode=code_mode,
                              title=title, version=version, website_url=website_url, icons=icons,
                              tool_filter=tool_filter, tool_description=tool_description)

        async def _run() -> None:
            async with stdio_server() as (read, write):
                await server.run(read, write, server.create_initialization_options())

        anyio.run(_run)
        return

    if transport in ("http", "streamable-http"):
        import uvicorn

        app = build_mcp_app(
            name, tools=tools, agent=agent, code_mode=code_mode, path=path, auth_token=auth_token,
            title=title, version=version, website_url=website_url, icons=icons,
            tool_filter=tool_filter, tool_description=tool_description, security_settings=security_settings, allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        )
        uvicorn.run(app, host=host, port=port)
        return

    raise ValueError(f"transport não suportado: {transport!r} (use 'stdio' ou 'streamable-http')")
