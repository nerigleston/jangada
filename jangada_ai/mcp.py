"""MCP (Model Context Protocol): tipo normalizado de servidor + helper.

Dois modelos, conforme o SDK de cada provider:

- **Remoto (URL)** — `MCPServer(url=...)`: o PROVIDER conecta no servidor MCP e
  executa as tools (server-side). Suportado por **Anthropic, OpenAI e Groq**;
  no Gemini (`acomplete`), a jangada abre a conexão sozinha (via `MCPClient`
  interno) e entrega como sessão client-side — é o único jeito do SDK dele.
- **Client-side (sessão)** — você passa uma `ClientSession` do pacote `mcp`: o
  SDK chama as tools localmente. Suportado por **Gemini**.

Passe os dois jeitos em `mcp_servers=[...]`; cada adapter usa o que sabe e
levanta `UnsupportedError` para o modelo que não suporta (sync do Gemini incluso).
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Callable


def _attr(obj: Any, *nomes: str, default: Any = None) -> Any:
    """Lê o 1º atributo existente/não-None entre `nomes` — o pacote `mcp` 1.x usa
    camelCase (`nextCursor`, `isError`, `inputSchema`) e o 2.x snake_case
    (`next_cursor`, `is_error`, `input_schema`); a jangada aceita os dois."""
    for n in nomes:
        v = obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)
        if v is not None:
            return v
    return default


@dataclass
class MCPServer:
    """Servidor MCP REMOTO (executado pelo provider)."""
    url: str
    name: str
    # repr=False: o token nunca aparece em repr()/logs/tracebacks
    authorization_token: str | None = field(default=None, repr=False)
    allowed_tools: list[str] | None = None
    require_approval: str = "never"  # OpenAI/Groq: "never" | "always" | {...}


def split_mcp(mcp_servers: Any) -> tuple[list[MCPServer], list[Any]]:
    """Separa em (remotos por URL, sessões client-side)."""
    if not mcp_servers:
        return [], []
    remote = [s for s in mcp_servers if isinstance(s, MCPServer)]
    sessions = [s for s in mcp_servers if not isinstance(s, MCPServer)]
    return remote, sessions


# ---------------- cliente MCP + agente client-side (provider-agnóstico) ----------------
# Conecta a um servidor MCP (URL streamable-http/sse ou stdio), lista as tools e
# roda o loop de tool calling da jangada — o modelo pede a tool, o client executa,
# reenvia, até a resposta final. Funciona em QUALQUER provider (usa `tools=`,
# suportado nos 4), diferente do MCP nativo (server-side / sessão).


async def _maybe_await(fn: Callable[..., Any], *args: Any) -> Any:
    """Chama `fn` (sync ou async) e aguarda o resultado se for uma corrotina —
    os callbacks de `run_agent`/`Agent` podem ser `def` ou `async def`."""
    import inspect

    res = fn(*args)
    if inspect.isawaitable(res):
        return await res
    return res


def _merge_usage(acc: dict[str, int], usage: dict | None) -> None:
    for k, v in (usage or {}).items():
        if isinstance(v, (int, float)):
            acc[k] = acc.get(k, 0) + v


def _causas(exc: BaseException) -> list[BaseException]:
    """Descasca ExceptionGroup (duck-typed via `.exceptions` — funciona sem o
    ExceptionGroup nativo do 3.10) até achar as causas de verdade (as folhas,
    sem sub-exceções). anyio agrupa a falha real com o `CancelledError` das
    tasks irmãs; aqui é onde se separa uma causa da outra."""
    vistos: set[int] = set()
    fila: list[BaseException] = [exc]
    folhas: list[BaseException] = []
    while fila:
        atual = fila.pop()
        if id(atual) in vistos:
            continue
        vistos.add(id(atual))
        sub = getattr(atual, "exceptions", None)
        if sub:
            fila.extend(sub)
        else:
            folhas.append(atual)
    return folhas


def _connection_error(exc: BaseException) -> "APIConnectionError":  # noqa: F821
    """Descasca o `exc` (via `_causas`) até achar a causa de verdade — geralmente
    o que carrega o status HTTP real (ex.: 403 de um token inválido) — e devolve
    um erro claro da própria lib em vez do erro cru do transporte."""
    from .errors import APIConnectionError

    causa: BaseException = exc
    status: int | None = None
    for atual in _causas(exc):
        causa = atual
        resp = getattr(atual, "response", None)
        status = getattr(resp, "status_code", None) or getattr(atual, "status_code", None)
        if status is not None:
            break
    detalhe = f"HTTP {status}" if status is not None else (str(causa) or type(causa).__name__)
    return APIConnectionError(
        f"falha ao conectar no servidor MCP: {detalhe}",
        provider="mcp", status_code=status, original=exc,
    )


_MAX_PAGINAS_MCP = 10_000  # limite defensivo em _paginated (ver docstring lá)

_RECONEXAO_COOLDOWN_S = 5.0  # ver MCPClient._conectar_com_cooldown


_NOMES_ERRO_DE_CONEXAO = {
    "ConnectionError", "BrokenResourceError", "ClosedResourceError",
    "ConnectError", "RemoteProtocolError", "ReadError", "WriteError",
    "EndOfStream", "ConnectTimeout", "ReadTimeout", "HTTPStatusError",
}

# Subconjunto em que a requisição COMPROVADAMENTE não chegou a ser enviada (a
# conexão nem abriu / o stream local já estava fechado). Só nesses casos é
# seguro repetir uma operação NÃO idempotente (`call_tool`): num `ReadTimeout`/
# `ReadError`/`RemoteProtocolError` a tool pode ter executado no servidor e só a
# resposta se perdeu — repetir duplicaria o efeito colateral (pedido em dobro).
_NOMES_ERRO_ANTES_DO_ENVIO = {
    "ConnectError", "ConnectTimeout", "ClosedResourceError", "BrokenResourceError",
    "ConnectionRefusedError",
}

# Métodos da sessão que podem ser repetidos sem efeito colateral.
_METODOS_IDEMPOTENTES = {
    "list_tools", "list_resources", "list_prompts", "list_resource_templates",
    "read_resource", "get_prompt", "send_ping", "set_logging_level",
}


def _status_http(exc: BaseException) -> int | None:
    for c in _causas(exc):
        resp = getattr(c, "response", None)
        status = getattr(resp, "status_code", None) or getattr(c, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _parece_erro_de_conexao(exc: BaseException) -> bool:
    """Heurística best-effort (nome da classe, via `_causas`) para o retry
    automático do `keep_alive=True`: não tenta classificar exaustivamente, só
    evita reagir a um erro de LÓGICA da tool (ex.: `call_tool` com argumento
    inválido) como se fosse conexão caída — isso dobraria uma chamada com efeito
    colateral de verdade. 401/403 (credencial) e demais 4xx NÃO são conexão
    caída: reconectar com o mesmo token só repetiria a recusa."""
    status = _status_http(exc)
    if status is not None and 400 <= status < 500 and status not in (408, 429):
        return False
    return any(type(c).__name__ in _NOMES_ERRO_DE_CONEXAO for c in _causas(exc))


def _erro_antes_do_envio(exc: BaseException) -> bool:
    """True só quando TODAS as causas indicam que a requisição nem saiu."""
    causas = [c for c in _causas(exc) if not isinstance(c, asyncio.CancelledError)]
    return bool(causas) and all(type(c).__name__ in _NOMES_ERRO_ANTES_DO_ENVIO for c in causas)


def _path_e_sse(url: str) -> bool:
    from urllib.parse import urlparse

    return urlparse(url).path.rstrip("/").endswith("/sse")


def _read_timeout(client_session_cls: Any, segundos: float) -> Any:
    """`read_timeout_seconds` é `timedelta` no mcp 1.x e `float` no 2.x."""
    import inspect
    from datetime import timedelta

    try:
        anot = str(inspect.signature(client_session_cls.__init__).parameters["read_timeout_seconds"].annotation)
    except (KeyError, TypeError, ValueError):
        anot = "timedelta"
    return float(segundos) if "float" in anot and "timedelta" not in anot else timedelta(seconds=segundos)


def _abrir_streamable_http(stack: Any, url: str, headers: dict | None, timeout: float | None,
                           status_visto: list[int] | None = None) -> Any:
    """Context manager do transporte streamable-http, compatível com mcp 1.x e 2.x.

    - 1.x: `streamablehttp_client(url, headers=, timeout=)`.
    - 2.x (e 1.2x+): `streamable_http_client(url, http_client=)` — headers/timeout
      vão num `httpx.AsyncClient` próprio (fechado junto com a `stack`). A grafia
      antiga foi REMOVIDA no 2.x.
    Preferimos a antiga quando existe: é a que aceita headers/timeout direto."""
    import mcp.client.streamable_http as sh

    velho = getattr(sh, "streamablehttp_client", None)
    if velho is not None:
        kwargs: dict[str, Any] = {"headers": headers}
        if timeout is not None:
            kwargs["timeout"] = timeout
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return velho(url, **kwargs)
    novo = sh.streamable_http_client
    fabrica = getattr(sh, "create_mcp_http_client", None)
    if fabrica is None:  # pragma: no cover
        return novo(url)
    fk: dict[str, Any] = {"headers": headers}
    if timeout is not None:
        import importlib
        httpx_mod = importlib.import_module(type(fabrica()).__module__.split(".")[0])
        fk["timeout"] = httpx_mod.Timeout(timeout, read=max(float(timeout), 300.0))
    http_client = fabrica(**fk)
    if status_visto is not None:
        # No 2.x uma recusa HTTP (401/403...) chega como `MCPError(-32603)` sem o
        # status: anotamos o último status de erro visto para o `_connection_error`.
        async def _anota(resp: Any) -> None:
            if getattr(resp, "status_code", 0) >= 400:
                status_visto.append(resp.status_code)

        try:
            http_client.event_hooks = {**http_client.event_hooks,
                                       "response": [*http_client.event_hooks.get("response", []), _anota]}
        except Exception:  # pragma: no cover - cliente sem event_hooks
            pass
    stack.push_async_callback(http_client.aclose)
    return novo(url, http_client=http_client)


class MCPClient:
    """Cliente MCP da jangada (async). Conecta por URL (streamable-http ou SSE)
    ou stdio (subprocesso). Em cima do pacote oficial `mcp` — `pip install
    "jangada-ai[mcp]"`.

    Cobre os primitivos do MCP:
    - **Tools** (`list_tools`/`call_tool`) — funções executáveis.
    - **Resources** (`list_resources`/`read_resource`/`resource_text`) — dados/contexto.
    - **Prompts** (`list_prompts`/`get_prompt`/`prompt_messages`) — templates.
    - recursos de **cliente** (o server chama de volta): **roots** (escopo de
      filesystem), **sampling** (o server pede uma geração ao SEU `LLM`),
      **elicitation** (pede input ao usuário) e **logging**.

        from jangada_ai.mcp import MCPClient
        async with MCPClient("https://meu-mcp/mcp/") as mcp:      # streamable-http
            tools = await mcp.list_tools()
            res = await mcp.call_tool("roll_dice", {"n_dice": 3})
            doc = await mcp.resource_text("file:///guia.md")
            msgs = await mcp.prompt_messages("revisar", {"texto": "..."})

        # SSE (transporte legado, comum em servidores FastMCP): detectado pela
        # URL terminando em /sse, ou explícito com transport="sse"
        async with MCPClient("https://meu-mcp/sse") as mcp:
            ...

        # stdio + recursos de cliente (o server pode usar SEU LLM via sampling):
        from jangada_ai import LLM
        async with MCPClient(command="python", args=["server.py"],
                             roots=["./workspace"],
                             sampling_llm=LLM("openai", "gpt-4o-mini")) as mcp:
            ...

        # conexão de vida longa (sem `async with`), com auto-reconexão:
        mcp = MCPClient("https://meu-mcp/mcp/", auth_token="...", keep_alive=True)
        await mcp.connect()
        ...
        await mcp.aclose()
    """

    def __init__(
        self,
        url: str | None = None,
        *,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        headers: dict[str, str] | None = None,
        auth_token: str | None = None,
        transport: str | None = None,
        timeout: float | None = None,
        keep_alive: bool = False,
        retry_tools: bool = False,
        roots: list[Any] | None = None,
        sampling_llm: Any = None,
        on_sampling_request: Callable[[Any], Any] | None = None,
        elicitation_callback: Any = None,
        logging_callback: Any = None,
    ) -> None:
        if not url and not command:
            raise ValueError("Informe uma url (http) ou um command (stdio).")
        if transport not in (None, "sse", "streamable-http"):
            raise ValueError(f"transport deve ser 'sse' ou 'streamable-http' (recebido: {transport!r}).")
        self.url = url
        self.command = command
        self.args = args or []
        self.env = env
        headers = dict(headers) if headers else {}
        if auth_token:
            headers.setdefault("Authorization", f"Bearer {auth_token}")
        self.headers = headers or None
        # muitos servidores (ex.: FastMCP) ainda expõem /sse (transporte legado)
        # — detecta pela URL quando `transport=` não vem explícito.
        # Pelo PATH (ignora query/fragment): "https://x/sse?token=1" também é SSE.
        self.transport = transport or ("sse" if url and _path_e_sse(url) else "streamable-http")
        # `timeout` (s) vale para o transporte HTTP/SSE E para cada requisição
        # da sessão (`read_timeout_seconds`) — inclusive no stdio, onde não há
        # transporte HTTP: sem isso, uma tool travada pendura a chamada pra sempre.
        self.timeout = timeout
        # keep_alive: conecta sozinho na 1ª chamada (sem precisar de `async with`/
        # `connect()`) e reconecta UMA vez, sozinho, se uma chamada falhar por
        # algo que parece conexão caída (ver `_parece_erro_de_conexao`).
        self.keep_alive = keep_alive
        # retry_tools: por padrão o retry automático do keep_alive só repete
        # `call_tool` quando o erro foi claramente ANTES do envio; com True,
        # repete também em erro de leitura (só use com tools idempotentes).
        self.retry_tools = retry_tools
        # recursos de CLIENTE (o server pode chamá-los de volta)
        self.roots = roots
        self.sampling_llm = sampling_llm
        # aprovação humana do sampling (a spec recomenda human-in-the-loop):
        # recebe os params do pedido; devolver False recusa a geração.
        self.on_sampling_request = on_sampling_request
        self.elicitation_callback = elicitation_callback
        self.logging_callback = logging_callback
        self._session: Any = None
        self._stack: Any = None
        # protege o connect/reconnect automático do keep_alive contra corrida:
        # sem isso, N chamadas concorrentes que percebem a conexão caída ao
        # mesmo tempo disparariam N reconnects concorrentes (cada um fechando/
        # reabrindo a stack por baixo dos outros).
        self._lock = asyncio.Lock()
        # (timestamp, erro) da última falha de connect/reconnect -- enquanto
        # dentro do cooldown, chamadas que só estavam esperando a vez no lock
        # reusam esse erro em vez de tentar de novo (ver `_conectar_com_cooldown`).
        self._ultimo_erro_conexao: tuple[float, BaseException] | None = None

    def __repr__(self) -> str:
        # nunca expõe headers/auth_token/env (podem carregar credenciais)
        alvo = self.url or f"{self.command} {' '.join(self.args)}".strip()
        estado = "conectado" if self._session is not None else "desconectado"
        return f"MCPClient({alvo!r}, transport={self.transport!r}, {estado})"

    def _session_callbacks(self) -> dict[str, Any]:
        """Monta os callbacks de cliente (sampling/roots/elicitation/logging)
        que serão passados ao ClientSession — só os que foram configurados."""
        cb: dict[str, Any] = {}
        if self.sampling_llm is not None:
            cb["sampling_callback"] = make_sampling_callback(
                self.sampling_llm, on_request=self.on_sampling_request)
        if self.roots is not None:
            cb["list_roots_callback"] = make_roots_callback(self.roots)
        if self.elicitation_callback is not None:
            cb["elicitation_callback"] = self.elicitation_callback
        if self.logging_callback is not None:
            cb["logging_callback"] = self.logging_callback
        return cb

    async def __aenter__(self) -> "MCPClient":
        from contextlib import AsyncExitStack

        try:
            from mcp import ClientSession
        except ImportError as exc:  # pragma: no cover
            raise ImportError('Instale: pip install "jangada-ai[mcp]"') from exc

        self._stack = AsyncExitStack()
        status_visto: list[int] = []
        try:
            if self.url:
                kwargs: dict[str, Any] = {"headers": self.headers}
                if self.timeout is not None:
                    kwargs["timeout"] = self.timeout
                if self.transport == "sse":
                    from mcp.client.sse import sse_client
                    read, write = await self._stack.enter_async_context(sse_client(self.url, **kwargs))
                else:
                    read, write, *_ = await self._stack.enter_async_context(
                        _abrir_streamable_http(self._stack, self.url, self.headers, self.timeout,
                                               status_visto))
            else:
                from mcp.client.stdio import StdioServerParameters, stdio_client
                params = StdioServerParameters(command=self.command, args=self.args, env=self.env)
                read, write = await self._stack.enter_async_context(stdio_client(params))
            sess_kwargs = self._session_callbacks()
            if self.timeout is not None:
                sess_kwargs["read_timeout_seconds"] = _read_timeout(ClientSession, self.timeout)
            self._session = await self._stack.enter_async_context(
                ClientSession(read, write, **sess_kwargs))
            await self._session.initialize()
        except BaseException as exc:
            # O transporte (streamable-http/sse/stdio) roda em task groups do
            # anyio: uma falha real de conexão (ex.: 400/403 HTTP de um servidor
            # que recusa a conexão) pode só aparecer quando o task group é
            # FECHADO — não na abertura. Nesse caso o `exc` capturado aqui é um
            # CancelledError "puro" das tasks irmãs, e a causa de verdade
            # (ex.: HTTPStatusError) só surge dentro do próprio `aclose()`.
            # Reportado por um usuário da lib (a 1.8.3 só convertia quando o
            # erro real já vinha agrupado no `exc` original — não cobria esse
            # caso). Por isso o `aclose()` roda DENTRO do except, e se ele
            # levantar, é a exceção QUE ELE levantou que decide a conversão.
            stack, self._stack, self._session = self._stack, None, None
            try:
                await stack.aclose()
            except BaseException as close_exc:
                exc = close_exc
            if isinstance(exc, Exception) or getattr(exc, "exceptions", None):
                erro = _connection_error(exc)
                if erro.status_code is None and status_visto:
                    erro.status_code = status_visto[-1]
                    erro.args = (f"falha ao conectar no servidor MCP: HTTP {status_visto[-1]}",)
                raise erro from exc
            raise exc
        return self

    async def __aexit__(self, *exc: Any) -> None:
        # Zera ANTES de fechar (e de qualquer jeito): se o `aclose()` levantar
        # (ex.: anyio recusando fechar o cancel scope numa task diferente da que
        # abriu — caso real do keep_alive, em que a conexão nasce na task de uma
        # requisição e o reconnect roda na de outra), o cliente não pode ficar
        # apontando pra sessão morta — `connect()` viraria no-op pra sempre.
        stack, self._stack, self._session = self._stack, None, None
        if stack is not None:
            await stack.aclose()

    async def connect(self) -> "MCPClient":
        """Conecta e mantém a sessão aberta manualmente, fora de `async with` —
        para uma conexão de vida longa (ex.: abrir no startup do app, fechar no
        shutdown com `aclose()`). Idempotente: chamar de novo já conectado é no-op."""
        if self._session is not None:
            return self
        return await self.__aenter__()

    async def aclose(self) -> None:
        """Fecha a conexão aberta por `connect()` (ou por `async with`)."""
        await self.__aexit__(None, None, None)

    async def reconnect(self) -> "MCPClient":
        """Fecha e reabre a sessão — útil numa conexão de vida longa que
        percebeu o transporte caído (manualmente, ou via `keep_alive=True`)."""
        try:
            await self.aclose()
        except BaseException as exc:
            # Fechar a conexão VELHA é best-effort: ela já está morta, e o erro
            # típico aqui é o anyio reclamando de cancel scope fechado em outra
            # task. `_session`/`_stack` já foram zerados pelo `__aexit__`, então
            # dá pra seguir e abrir a nova. Cancelamento genuíno continua subindo.
            if isinstance(exc, asyncio.CancelledError) and not getattr(exc, "exceptions", None):
                raise
            if not isinstance(exc, Exception) and not getattr(exc, "exceptions", None):
                raise
        return await self.connect()

    async def ping(self) -> Any:
        """Ping da sessão MCP (`session/ping`) — útil para health check numa
        conexão de vida longa."""
        return await self._call("send_ping")

    async def _conectar_com_cooldown(self, fn: Callable[[], Any]) -> None:
        """Chamado JÁ DENTRO do `self._lock`. Se uma tentativa recente (dentro
        de `_RECONEXAO_COOLDOWN_S`) falhou, repropaga o MESMO erro em vez de
        tentar `fn()` (que é `connect`/`reconnect`) de novo — sem isso, N
        chamadas concorrentes que esperaram a vez no lock empilhariam N
        tentativas de timeout completo, uma depois da outra (caso real visto
        com 5 chamadas e timeout de 30s: a 5ª esperava ~150s pra falhar)."""
        loop = asyncio.get_running_loop()
        if self._ultimo_erro_conexao is not None:
            quando, erro = self._ultimo_erro_conexao
            if loop.time() - quando < _RECONEXAO_COOLDOWN_S:
                raise erro
        try:
            await fn()
            self._ultimo_erro_conexao = None
        except Exception as exc:
            # sempre um erro normalizado da lib (nunca RuntimeError/erro cru do
            # transporte), inclusive para quem só reaproveita via cooldown.
            from .errors import LLMError
            erro: BaseException = exc
            if not isinstance(exc, LLMError):
                erro = _connection_error(exc)
                erro.__cause__ = exc
            # o timestamp tem que ser do momento em que fn() FALHOU, não de
            # antes de chamá-lo — se a tentativa (fn()) demorar mais que o
            # próprio cooldown, um timestamp "de antes" nasceria expirado, e
            # cada chamada em fila voltaria a tentar de novo (bug real: 5
            # chamadas com tentativa de 0,6s e cooldown de 0,1s geravam 5
            # tentativas de ~0,6s cada, não 1).
            self._ultimo_erro_conexao = (loop.time(), erro)
            raise erro

    async def _garantir_sessao(self) -> None:
        """Sem sessão: erro claro, ou (keep_alive) conecta sozinho, uma vez só
        mesmo com chamadas concorrentes."""
        if self._session is not None:
            return
        if not self.keep_alive:
            raise RuntimeError(
                "MCPClient não está conectado — use `async with`, chame "
                "`connect()` antes, ou passe keep_alive=True para conectar sozinho."
            )
        async with self._lock:
            if self._session is None:   # outra chamada pode ter conectado enquanto esperávamos
                await self._conectar_com_cooldown(self.connect)

    async def _call(self, metodo: str, *args: Any, **kwargs: Any) -> Any:
        """Executa um método da sessão. Com `keep_alive=True`: conecta sozinho
        na 1ª chamada; se a chamada falhar com algo que parece conexão caída,
        reconecta UMA vez (não em loop) e tenta de novo. Se várias chamadas
        concorrentes perceberem a queda ao mesmo tempo, só UMA reconecta de
        verdade — as demais, ao pegar a vez no lock, reaproveitam a sessão
        nova (double-check por identidade, comparando com a sessão que ELAS
        MESMAS usaram, capturada ANTES da chamada falhar — não com o que
        `self._session` for nesse instante, que pode já ter mudado por
        outra chamada) ou, se a reconexão falhou, o mesmo erro (via cooldown)."""
        await self._garantir_sessao()
        sessao = self._session
        try:
            return await getattr(sessao, metodo)(*args, **kwargs)
        except Exception as exc:
            if not self.keep_alive or not _parece_erro_de_conexao(exc):
                raise
            # Operação NÃO idempotente (`call_tool`): só repete se a requisição
            # comprovadamente não saiu (ou com `retry_tools=True`, opt-in). Do
            # contrário reconecta para as PRÓXIMAS chamadas, mas repropaga o erro
            # desta — repetir poderia executar a tool duas vezes.
            repetir = (metodo in _METODOS_IDEMPOTENTES or self.retry_tools
                       or _erro_antes_do_envio(exc))
            async with self._lock:
                # ninguém reconectou ainda a partir DESSA sessão (`is sessao`)
                # OU a reconexão de outra chamada acabou de falhar e zerou
                # `_session` (`is None`, via `aclose()` dentro de `reconnect()`)
                # -- sem o segundo caso, quem só esperou o lock cairia no
                # getattr(None, metodo) em vez de repropagar o erro real via
                # `_conectar_com_cooldown` (regressão real: 5 chamadas com o
                # servidor fora do ar geravam 1 APIConnectionError + 4
                # AttributeError em vez de 5 APIConnectionError).
                if self._session is sessao or self._session is None:
                    await self._conectar_com_cooldown(self.reconnect)
            if not repetir:
                raise
            return await getattr(self._session, metodo)(*args, **kwargs)

    def _args_cursor(self, metodo: str, cursor: str | None) -> tuple[tuple, dict]:
        """`list_*(cursor)` no mcp 1.x; `list_*(params=PaginatedRequestParams)`
        no 2.x (keyword-only). Decide pela assinatura real da sessão."""
        import inspect

        try:
            params = inspect.signature(getattr(self._session, metodo)).parameters
        except (TypeError, ValueError, AttributeError):
            return (cursor,), {}
        if "cursor" in params or "params" not in params:
            return (cursor,), {}
        if cursor is None:
            return (), {}
        from mcp import types as t
        return (), {"params": t.PaginatedRequestParams(cursor=cursor)}

    async def _paginated(self, metodo: str, attr: str) -> list[Any]:
        """Segue `nextCursor` até esgotar as páginas — sem isso, servidores com
        muitas tools/resources/prompts devolvem só a 1ª página em silêncio. Se
        o servidor tiver um bug e repetir o mesmo cursor, para (em vez de travar
        num loop infinito); e mesmo que os cursores nunca se repitam (ex.: um
        servidor mal-comportado que sempre devolve um cursor "novo"), um limite
        defensivo de páginas (`_MAX_PAGINAS_MCP`) evita rodar pra sempre — batendo
        nesse limite SEM esgotar o cursor emite um `UserWarning` (a lista pode
        estar incompleta; repetir isso em silêncio seria o mesmo bug de antes)."""
        import warnings

        itens: list[Any] = []
        cursores_vistos: set[str] = set()
        cursor: str | None = None
        # a assinatura de `list_*` muda entre mcp 1.x e 2.x — precisa da sessão
        # REAL para decidir (com keep_alive ela só nasce na 1ª chamada).
        await self._garantir_sessao()
        for _ in range(_MAX_PAGINAS_MCP):
            pos, nomeados = self._args_cursor(metodo, cursor)
            res = await self._call(metodo, *pos, **nomeados)
            itens.extend(getattr(res, attr))
            cursor = _attr(res, "nextCursor", "next_cursor")
            if not cursor or cursor in cursores_vistos:
                return itens
            cursores_vistos.add(cursor)
        else:
            warnings.warn(
                f"MCP {metodo}: parou em {_MAX_PAGINAS_MCP} páginas sem esgotar o "
                "nextCursor (servidor com muitas páginas de verdade, ou com bug "
                "devolvendo cursores sempre novos) — a lista pode estar incompleta.",
                stacklevel=3,
            )
        return itens

    # ---- Tools ----
    async def list_tools(self) -> Any:
        return await self._paginated("list_tools", "tools")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        return await self._call("call_tool", name, arguments)

    # ---- Resources (dados/contexto que o server expõe) ----
    async def list_resources(self) -> Any:
        return await self._paginated("list_resources", "resources")

    async def read_resource(self, uri: Any) -> Any:
        return await self._call("read_resource", uri)

    async def resource_text(self, uri: Any) -> str:
        """Lê um resource e devolve só o texto concatenado (ignora binários)."""
        res = await self.read_resource(uri)
        partes = [getattr(c, "text", None) for c in getattr(res, "contents", [])]
        return "\n".join(t for t in partes if t)

    # ---- Prompts (templates reutilizáveis que o server expõe) ----
    async def list_prompts(self) -> Any:
        return await self._paginated("list_prompts", "prompts")

    async def get_prompt(self, name: str, arguments: dict[str, str] | None = None) -> Any:
        return await self._call("get_prompt", name, arguments)

    async def prompt_messages(self, name: str, arguments: dict[str, str] | None = None) -> list[Any]:
        """Pega um prompt do server e converte em `list[Message]` da jangada
        (pronto para `history=`/`complete`)."""
        from .message import Message

        res = await self.get_prompt(name, arguments)
        # `_sampling_content` preserva imagem (ImagePart) em vez de virar "".
        return [Message(m.role, _sampling_content(m.content) or "") for m in res.messages]

    # ---- Logging (nível de log que o server deve mandar) ----
    async def set_logging_level(self, level: str) -> Any:
        return await self._call("set_logging_level", level)


# ---------------- recursos de cliente: callbacks p/ o ClientSession ----------------


def _to_root(r: Any) -> Any:
    """Normaliza um root em `mcp.types.Root` (uri file:// + name). Aceita `Root`,
    str (caminho), (caminho, nome) ou dict."""
    import os

    from mcp import types as t

    if isinstance(r, t.Root):
        return r
    if isinstance(r, dict):
        return t.Root(**r)
    if isinstance(r, (tuple, list)):
        uri, name = str(r[0]), (r[1] if len(r) > 1 else None)
    else:
        uri, name = str(r), None
    if not uri.startswith("file://"):
        uri = "file://" + os.path.abspath(uri)
    return t.Root(uri=uri, name=name)


def make_roots_callback(roots: list[Any]) -> Any:
    """Cria um `list_roots_callback`: o server pergunta quais diretórios pode usar
    e o client responde com a lista (escopo de filesystem)."""
    from mcp import types as t

    normalizados = [_to_root(r) for r in roots]

    async def callback(context: Any) -> Any:
        return t.ListRootsResult(roots=normalizados)

    return callback


def _sampling_content(content: Any) -> Any:
    """Normaliza o `content` de uma `SamplingMessage` (bloco único ou lista) em
    texto puro (se só tiver texto) ou `list[TextPart | ImagePart]` (se tiver
    imagem) — o shape que `Message.content` aceita."""
    from .message import Image, TextPart

    blocos = content if isinstance(content, list) else [content]
    partes: list[Any] = []
    for b in blocos:
        if getattr(b, "type", None) == "image":
            partes.append(Image.from_base64(b.data, _attr(b, "mimeType", "mime_type")))
        else:
            texto = getattr(b, "text", None)
            if texto:
                partes.append(TextPart(texto))
    if len(partes) == 1 and isinstance(partes[0], TextPart):
        return partes[0].text
    return partes


_STOP_REASON = {"length": "maxTokens", "max_tokens": "maxTokens", "MAX_TOKENS": "maxTokens",
                "tool_calls": "toolUse", "tool_use": "toolUse", "tool": "toolUse",
                "stop_sequence": "stopSequence"}


def _stop_reason(finish: Any) -> str:
    """finish_reason normalizado/nativo → `stopReason` do MCP (default endTurn)."""
    return _STOP_REASON.get(str(finish), "endTurn") if finish else "endTurn"


def make_sampling_callback(llm: Any, *, on_request: Callable[[Any], Any] | None = None) -> Any:
    """Cria um `sampling_callback`: o SERVER pede uma geração de LLM e o client a
    executa com o `LLM` da jangada — o server fica model-independent e quem paga/
    controla é o cliente (você). Espelha `sampling/createMessage`: honra
    `systemPrompt`/`maxTokens`/`temperature`/`stopSequences`, e mensagens com
    imagem (não só texto). `on_request(params)` (sync/async) é o gancho de
    aprovação humana: devolver `False` recusa o pedido (o server recebe erro)."""
    from mcp import types as t

    from .message import Message

    async def callback(context: Any, params: Any) -> Any:
        if on_request is not None and await _maybe_await(on_request, params) is False:
            return t.ErrorData(code=-1, message="sampling recusado pelo cliente (on_sampling_request)")
        history = [Message(m.role, _sampling_content(m.content)) for m in params.messages]
        extra: dict[str, Any] = {}
        temperatura = getattr(params, "temperature", None)
        if temperatura is not None:
            extra["temperature"] = temperatura
        stop = _attr(params, "stopSequences", "stop_sequences")
        if stop:
            extra["stop"] = list(stop)
        comp = await llm.acomplete(
            None,
            history=history,
            system=_attr(params, "systemPrompt", "system_prompt"),
            max_tokens=_attr(params, "maxTokens", "max_tokens"),
            **extra,
        )
        return t.CreateMessageResult(
            role="assistant",
            content=t.TextContent(type="text", text=comp.text),
            model=getattr(comp, "model", None) or "jangada",
            stopReason=_stop_reason(getattr(comp, "finish_reason", None)),
        )

    return callback


async def mcp_tools(client: Any, *, allowed_tools: list[str] | None = None) -> list["Tool"]:  # noqa: F821
    """Lista as tools do servidor MCP e converte em `Tool` da jangada.
    `allowed_tools` (opcional) filtra pelo nome — servidor com muitas tools,
    mas o agente só deve ver/usar um subconjunto."""
    from .tools import Tool

    raw = await client.list_tools()
    permitidas = set(allowed_tools) if allowed_tools is not None else None
    tools: list[Tool] = []
    for t in raw:
        name = getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else None)
        if not name or (permitidas is not None and name not in permitidas):
            continue
        desc = getattr(t, "description", None) or (t.get("description") if isinstance(t, dict) else "") or ""
        schema = _attr(t, "inputSchema", "input_schema") or {"type": "object", "properties": {}}
        tools.append(Tool(name=name, description=desc, parameters=schema))
    return tools


def tool_result_text(res: Any) -> str:
    """Extrai texto do resultado de `call_tool` do servidor MCP."""
    content = getattr(res, "content", None)
    if content:
        textos = [getattr(b, "text", None) for b in content]
        juntos = "\n".join(t for t in textos if t)
        if juntos:
            return juntos
    data = _attr(res, "data", "structuredContent", "structured_content")
    if data is not None:
        return data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, default=str)
    return str(res)


_result_text = tool_result_text  # alias de compat: nome privado usado até a 1.8.3


async def run_agent(
    llm: Any,
    prompt: str | None,
    *,
    client: Any,
    max_iterations: int = 10,
    system: str | None = None,
    history: list[Any] | None = None,
    allowed_tools: list[str] | None = None,
    on_tool_call: Callable[[Any], Any] | None = None,
    on_tool_result: Callable[[Any, Any], Any] | None = None,
    tools: list["Tool"] | None = None,  # noqa: F821
    parallel_tool_calls: bool | None = None,
) -> Any:
    """Roda o agente MCP: lista as tools do `client`, e itera
    (modelo pede tool → `client.call_tool` → reenvia) até a resposta final ou
    `max_iterations`. Devolve o `Completion` final — compatível com sempre, só
    ganha atributos extras:

    - `tool_trace`: lista de `{"call", "result", "is_error"}` de TODAS as
      chamadas de tool feitas no loop (todas as rodadas, na ordem).
    - `iterations`: quantas rodadas o loop deu.
    - `stopped_by_limit`: `True` se parou por bater em `max_iterations` com
      `tool_calls` ainda pendentes (mesmo caso do `UserWarning`).
    - `usage_total`/`cost_total`/`cost_complete`: agregados de TODAS as
      chamadas ao `llm` no loop (`usage`/`cost` do `Completion` continuam sendo
      só os da última chamada, como sempre foram).

    `client` é um `MCPClient` (ou qualquer objeto com `list_tools`/`call_tool`
    async). `history=` injeta turnos anteriores antes da tarefa — `prompt=None`
    continua só do histórico, sem adicionar mensagem vazia. `allowed_tools=`
    restringe quais tools do MCP ficam visíveis ao modelo. `on_tool_call(call)`/
    `on_tool_result(call, result)` (sync ou async) são chamados a cada tool
    call; se `on_tool_call` devolver `False`, a chamada é VETADA (o modelo
    recebe um `tool_result` de erro, sem a tool executar de verdade).
    `ToolDenied("motivo")` veta com a mensagem dada e `ToolApproved(override_args=
    {...})` executa com outros argumentos (de `jangada_ai.tools`).

    `tools=` pula o `client.list_tools()` (e o round-trip que ele faz) e usa a
    lista já pronta — útil pra evitar relistar as tools em toda chamada (ex.:
    um chatbot que chama `run_agent` a cada mensagem). Liste uma vez com
    `await mcp_tools(client)` e reuse; `allowed_tools=` continua sendo
    aplicado por cima de `tools=` (filtra a lista já pronta), então dá pra
    listar sem filtro e restringir por chamada.

    `parallel_tool_calls=False` pede ao modelo no máximo uma tool call por
    rodada (repassado ao `acomplete`); `None` mantém o padrão do provider.

        from jangada_ai import LLM
        from jangada_ai.mcp import MCPClient, mcp_tools, run_agent

        llm = LLM("openai", "gpt-4o-mini")
        async with MCPClient("https://meu-mcp/mcp/") as mcp:
            ans = await run_agent(llm, "Role uns dados", client=mcp)
            print(ans.text, ans.iterations, ans.tool_trace)

            tools_prontas = await mcp_tools(mcp)   # lista uma vez, reusa nas próximas
            ans2 = await run_agent(llm, "De novo", client=mcp, tools=tools_prontas)
    """
    import warnings

    from .message import Message

    if tools is None:
        tools = await mcp_tools(client, allowed_tools=allowed_tools)
    elif allowed_tools is not None:
        # tools= já veio pronta, mas allowed_tools= ainda tem que valer — do
        # contrário o mesmo bug de "filtro ignorado em silêncio" corrigido no
        # Gemini reapareceria aqui.
        permitidas = set(allowed_tools)
        tools = [t for t in tools if t.name in permitidas]
    # Conjunto REALMENTE oferecido ao modelo — `allowed_tools` precisa valer na
    # EXECUÇÃO, não só na vitrine: um modelo induzido (prompt injection) pode
    # pedir pelo nome uma tool que nunca viu.
    oferecidas = {t.name for t in tools}
    msgs: list[Message] = list(history) if history else []
    if prompt is not None:
        msgs.append(Message("user", prompt))
    comp = None
    tool_trace: list[dict[str, Any]] = []
    usage_total: dict[str, int] = {}
    cost_total = 0.0
    cost_complete = True
    i = 0
    for i in range(1, max_iterations + 1):
        comp = await llm.acomplete(None, history=msgs, system=system, tools=tools,
                                   **({} if parallel_tool_calls is None
                                      else {"parallel_tool_calls": parallel_tool_calls}))
        if comp.cost is None:
            cost_complete = False
        cost_total += comp.cost or 0.0
        _merge_usage(usage_total, comp.usage)
        if not comp.tool_calls:
            break
        results = []
        for call in comp.tool_calls:
            if call.name not in oferecidas:
                result = call.result(
                    f"tool '{call.name}' não está disponível/permitida nesta conversa", is_error=True)
                tool_trace.append({"call": call, "result": result.content, "is_error": True})
                results.append(result)
                continue
            veto = await _maybe_await(on_tool_call, call) if on_tool_call else None
            from .tools import apply_approval

            executa, result = apply_approval(call, veto)
            if result is None:
                try:
                    res = await client.call_tool(executa.name, executa.args)
                    # isError=True é uma chamada MCP BEM-SUCEDIDA que a tool
                    # reportou como falha — sem isso o modelo recebe o erro como
                    # se fosse resultado normal e não tem como reagir de propósito.
                    result = call.result(tool_result_text(res), is_error=bool(_attr(res, "isError", "is_error", default=False)))
                except Exception as e:  # erro vira tool_result p/ o modelo reagir
                    result = call.result(f"erro ao executar a tool: {e}", is_error=True)
            if on_tool_result:
                await _maybe_await(on_tool_result, executa, result)
            tool_trace.append({"call": call, "result": result.content, "is_error": result.is_error})
            results.append(result)
        msgs.append(comp.assistant_message())
        msgs.append(Message.tool_results(*results))
    if comp is None:  # max_iterations <= 0: nunca chamou o LLM
        return None
    stopped_by_limit = bool(comp.tool_calls)
    if stopped_by_limit:
        # Atingiu max_iterations com tool_calls ainda pendentes: o `comp`
        # devolvido não é a resposta final do modelo, é o último passo do loop
        # — sem aviso, isso passa por resposta normal em silêncio.
        warnings.warn(
            f"run_agent atingiu max_iterations={max_iterations} com tool_calls pendentes; "
            "a resposta devolvida não é necessariamente a final. Aumente max_iterations "
            "se a tarefa precisar de mais rodadas.",
            stacklevel=2,
        )
    comp.tool_trace = tool_trace
    comp.iterations = i
    comp.stopped_by_limit = stopped_by_limit
    comp.usage_total = usage_total
    comp.cost_total = cost_total
    comp.cost_complete = cost_complete
    return comp
