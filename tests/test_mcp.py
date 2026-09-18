"""MCP: remoto (URL) em Anthropic/OpenAI/Groq; client-side (sessão) no Gemini."""
from __future__ import annotations

import asyncio
import contextlib

import pytest

from jangada_ai import MCPServer
from jangada_ai.errors import UnsupportedError
from jangada_ai.message import Completion, Message
from jangada_ai.providers.anthropic import AnthropicProvider
from jangada_ai.providers.openai_compat import GroqProvider, OpenAIProvider


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


MSGS = [Message("system", "seja breve"), Message("user", "use o MCP")]
SRV = MCPServer(url="https://mcp.exemplo/sse", name="docs", authorization_token="t0k")


# ----------------- Anthropic (Messages API) -----------------

def _anthropic_client():
    class Messages:
        def __init__(self): self.calls = []
        def create(self, **kw):
            self.calls.append(kw)
            return _Obj(content=[_Obj(type="text", text="ok")], usage=_Obj(input_tokens=1, output_tokens=2))
    m = Messages()
    return _Obj(messages=m), m


def test_anthropic_mcp_remoto_monta_request():
    prov = AnthropicProvider(model="claude-opus-4-8")
    prov._client, m = _anthropic_client()
    comp = prov.complete(MSGS, mcp_servers=[SRV])
    kw = m.calls[-1]
    assert kw["extra_headers"]["anthropic-beta"] == "mcp-client-2025-11-20"
    body = kw["extra_body"]   # campos beta vão por extra_body (robusto a versão do SDK)
    assert body["mcp_servers"][0] == {"type": "url", "url": SRV.url, "name": "docs", "authorization_token": "t0k"}
    assert body["tools"][0] == {"type": "mcp_toolset", "mcp_server_name": "docs"}
    assert comp.text == "ok"


def test_anthropic_mcp_allowlist_usa_configs():
    """Allowlist no shape mcp-client-2025-11-20: default off + configs por tool
    (o campo `allowed_tools` do shape antigo 2025-04-04 não existe no mcp_toolset)."""
    prov = AnthropicProvider(model="claude-opus-4-8")
    prov._client, m = _anthropic_client()
    srv = MCPServer(url="https://mcp.exemplo/sse", name="docs", allowed_tools=["buscar", "ler"])
    prov.complete(MSGS, mcp_servers=[srv])
    toolset = m.calls[-1]["extra_body"]["tools"][0]
    assert "allowed_tools" not in toolset
    assert toolset == {
        "type": "mcp_toolset", "mcp_server_name": "docs",
        "default_config": {"enabled": False},
        "configs": {"buscar": {"enabled": True}, "ler": {"enabled": True}},
    }


def test_anthropic_recusa_sessao_clientside():
    prov = AnthropicProvider(model="claude-opus-4-8")
    prov._client, _ = _anthropic_client()
    with pytest.raises(UnsupportedError, match="MCP remoto"):
        prov.complete(MSGS, mcp_servers=[object()])   # objeto != MCPServer = sessão


# ----------------- OpenAI/Groq (Responses API) -----------------

def _responses_client():
    class Responses:
        def __init__(self): self.calls = []
        def create(self, **kw):
            self.calls.append(kw)
            return _Obj(output_text="resposta via mcp", usage=_Obj(input_tokens=3, output_tokens=4))
    r = Responses()
    return _Obj(responses=r), r


def test_openai_mcp_usa_responses_api():
    prov = OpenAIProvider(model="gpt-4o")
    prov._client, r = _responses_client()
    comp = prov.complete(MSGS, mcp_servers=[SRV], max_tokens=100)
    kw = r.calls[-1]
    assert kw["instructions"] == "seja breve"                 # system -> instructions
    assert kw["input"] == [{"role": "user", "content": "use o MCP"}]
    tool = kw["tools"][0]
    assert tool["type"] == "mcp" and tool["server_url"] == SRV.url
    assert tool["headers"]["Authorization"] == "Bearer t0k"
    assert kw["max_output_tokens"] == 100                     # max_tokens -> max_output_tokens
    assert comp.text == "resposta via mcp"


def test_openai_sem_mcp_continua_chat_completions():
    prov = OpenAIProvider(model="gpt-4o-mini")
    class Ep:
        def create(self, **kw): return _Obj(choices=[_Obj(message=_Obj(content="oi", tool_calls=None))], usage=None)
    prov._client = _Obj(chat=_Obj(completions=Ep()))
    assert prov.complete([Message("user", "oi")]).text == "oi"   # caminho normal intacto


def test_groq_mcp_usa_client_openai_no_base_url_groq():
    prov = GroqProvider(model="llama-3.3-70b")
    # o caminho de Responses do Groq usa _responses_client() (client OpenAI no
    # base_url do Groq), não o self.client nativo — injetamos o fake aí.
    client, r = _responses_client()
    prov._resp_client = client
    prov.complete(MSGS, mcp_servers=[SRV])
    assert r.calls[-1]["tools"][0]["type"] == "mcp"


def test_openai_recusa_sessao_clientside():
    prov = OpenAIProvider(model="gpt-4o")
    prov._client, _ = _responses_client()
    with pytest.raises(Exception):
        prov.complete(MSGS, mcp_servers=[object()])


# ----------------- Gemini (sessão client-side) -----------------

class TestGeminiMCP:
    def setup_method(self):
        pytest.importorskip("google.genai")

    def _client(self):
        class Models:
            def __init__(self): self.calls = []
            def generate_content(self, **kw):
                self.calls.append(kw)
                return _Obj(function_calls=None,
                            usage_metadata=_Obj(prompt_token_count=1, candidates_token_count=2), text="ok")
        m = Models()
        return _Obj(models=m), m

    def test_recusa_url_remota(self):
        from jangada_ai.providers.gemini import GeminiProvider
        prov = GeminiProvider(model="gemini-2.5-flash")
        prov._client, _ = self._client()
        with pytest.raises(UnsupportedError, match="client-side"):
            prov.complete([Message("user", "x")], mcp_servers=[SRV])

    async def test_acomplete_auto_abre_mcpserver_url(self, monkeypatch):
        # Regressão (item 14 do backlog): no async, MCPServer(url=...) não pode
        # mais levantar UnsupportedError — a jangada abre um MCPClient próprio
        # (client-side é o único jeito do SDK do Gemini) e some sozinha.
        from jangada_ai.providers.gemini import GeminiProvider

        aberto: dict = {}

        class _FakeMCPClient:
            def __init__(self, url=None, auth_token=None, **kw):
                aberto["url"], aberto["auth_token"] = url, auth_token
                self._session = "sessao-fake"

            async def __aenter__(self):
                aberto["entrou"] = True
                return self

            async def __aexit__(self, *exc):
                aberto["saiu"] = True
                return False

        monkeypatch.setattr("jangada_ai.mcp.MCPClient", _FakeMCPClient)

        class Models:
            def __init__(self): self.calls = []
            async def generate_content(self, **kw):
                self.calls.append(kw)
                return _Obj(function_calls=None, candidates=[], usage_metadata=None, text="ok")
        m = Models()
        prov = GeminiProvider(model="gemini-2.5-flash")
        prov._client = _Obj(aio=_Obj(models=m))   # aclient -> client.aio no Gemini

        comp = await prov.acomplete([Message("user", "use o mcp")], mcp_servers=[SRV])
        assert comp.text == "ok"
        assert aberto == {"url": SRV.url, "auth_token": "t0k", "entrou": True, "saiu": True}
        # a sessão fake entrou no tools do config, junto do que o SDK do Gemini
        # chama sozinho (automatic function calling)
        assert "sessao-fake" in m.calls[-1]["config"].tools

    async def test_acomplete_recusa_allowed_tools_em_vez_de_ignorar_em_silencio(self):
        # allowed_tools do MCPServer filtra de verdade no Anthropic/OpenAI/Groq
        # (ver testes acima) — ignorar em silêncio no Gemini quebraria a
        # promessa de trocar de provider sem mudar o código.
        from jangada_ai.providers.gemini import GeminiProvider

        prov = GeminiProvider(model="gemini-2.5-flash")
        prov._client = _Obj(aio=_Obj(models=None))
        srv = MCPServer(url="https://mcp.exemplo/mcp/", name="docs", allowed_tools=["ler"])
        with pytest.raises(UnsupportedError, match="allowed_tools"):
            await prov.acomplete([Message("user", "x")], mcp_servers=[srv])

    async def test_acomplete_recusa_require_approval_em_vez_de_ignorar_em_silencio(self):
        from jangada_ai.providers.gemini import GeminiProvider

        prov = GeminiProvider(model="gemini-2.5-flash")
        prov._client = _Obj(aio=_Obj(models=None))
        srv = MCPServer(url="https://mcp.exemplo/mcp/", name="docs", require_approval="always")
        with pytest.raises(UnsupportedError, match="require_approval"):
            await prov.acomplete([Message("user", "x")], mcp_servers=[srv])

    async def test_acomplete_fecha_a_conexao_mesmo_quando_generate_content_falha(self, monkeypatch):
        # AsyncExitStack fecha o MCPClient mesmo quando a chamada ao Gemini
        # (depois de já ter aberto o MCP) explode.
        from jangada_ai.providers.gemini import GeminiProvider

        aberto: dict = {}

        class _FakeMCPClient:
            def __init__(self, url=None, auth_token=None, **kw):
                self._session = "sessao-fake"

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                aberto["saiu"] = True
                return False

        monkeypatch.setattr("jangada_ai.mcp.MCPClient", _FakeMCPClient)

        class Models:
            async def generate_content(self, **kw):
                raise RuntimeError("explodiu")

        prov = GeminiProvider(model="gemini-2.5-flash")
        prov._client = _Obj(aio=_Obj(models=Models()))
        with pytest.raises(Exception):
            await prov.acomplete([Message("user", "x")], mcp_servers=[SRV])
        assert aberto == {"saiu": True}


def test_gemini_sessao_no_sync_exige_acomplete():
    # não precisa do SDK: o guard roda antes de tocar no google.genai
    from jangada_ai.providers.gemini import GeminiProvider
    prov = GeminiProvider(model="gemini-2.5-flash")
    with pytest.raises(UnsupportedError, match="acomplete"):
        prov.complete([Message("user", "x")], mcp_servers=[object()])


# ----------------- agente MCP client-side (loop, provider-agnóstico) -----------------

from jangada_ai.message import ToolCall  # noqa: E402


class _FakeMCP:
    async def list_tools(self):
        return [_Obj(name="roll_dice", description="rola dados",
                     inputSchema={"type": "object", "properties": {"n": {"type": "integer"}}})]

    async def call_tool(self, name, args):
        return _Obj(content=[_Obj(text=f"{name}({args}) = 4")])


class _FakeAgentLLM:
    def __init__(self):
        self.calls = 0
        self.seen_tools = None

    async def acomplete(self, prompt, *, history=None, system=None, tools=None):
        self.calls += 1
        self.seen_tools = tools
        if self.calls == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="c1", name="roll_dice", args={"n": 3})])
        return Completion(text="rolei e deu 4", model="m", provider="fake")


async def test_run_agent_loop_mcp():
    from jangada_ai.mcp import run_agent
    llm, mcp = _FakeAgentLLM(), _FakeMCP()
    comp = await run_agent(llm, "role uns dados", client=mcp)
    assert comp.text == "rolei e deu 4"
    assert llm.calls == 2                          # 1 pediu a tool, 2 respondeu
    assert llm.seen_tools[0].name == "roll_dice"   # tools vieram do MCP (list_tools)


class _FakeMCPIsError:
    """call_tool 'sucede' no RPC mas a tool reporta erro (isError=True) —
    diferente de uma exceção, que já era tratada."""
    async def list_tools(self):
        return [_Obj(name="dividir", description="divide",
                     inputSchema={"type": "object", "properties": {}})]

    async def call_tool(self, name, args):
        return _Obj(content=[_Obj(text="divisão por zero")], isError=True)


class _RecordingAgentLLM:
    """Sempre pede a tool; grava se o tool_result que voltou veio marcado como erro."""
    def __init__(self):
        self.calls = 0
        self.last_history = None

    async def acomplete(self, prompt, *, history=None, system=None, tools=None):
        self.calls += 1
        self.last_history = history
        return Completion(text="", model="m", provider="fake",
                          tool_calls=[ToolCall(id="c1", name="dividir", args={})])


async def test_run_agent_propaga_is_error_do_mcp():
    # Regressão: isError=True do MCP (chamada bem-sucedida, tool reportou falha)
    # tem que chegar ao modelo como tool_result de erro — antes virava sucesso.
    from jangada_ai.mcp import run_agent

    llm = _RecordingAgentLLM()
    with pytest.warns(UserWarning, match="max_iterations"):
        await run_agent(llm, "divida", client=_FakeMCPIsError(), max_iterations=1)
    tool_result_msg = llm.last_history[-1]
    assert tool_result_msg.role == "tool"
    assert tool_result_msg.content[0].is_error is True
    assert tool_result_msg.content[0].content == "divisão por zero"


async def test_run_agent_avisa_no_limite_de_iteracoes():
    # Regressão: bater em max_iterations com tool_calls pendentes não pode
    # passar em silêncio.
    from jangada_ai.mcp import run_agent

    llm = _FakeAgentLLM()  # sempre pede a tool na 1ª chamada; aqui nunca teria a 2ª
    with pytest.warns(UserWarning, match="max_iterations=1"):
        comp = await run_agent(llm, "role uns dados", client=_FakeMCP(), max_iterations=1)
    assert comp.tool_calls  # é o passo do meio do loop, não a resposta final


# ----------------- recursos novos do MCPClient (resources/prompts/roots/sampling) -----------------


class _FakeSession:
    """Sessão MCP fake: ecoa resources/prompts; sem rede."""
    async def list_resources(self, cursor=None):
        return _Obj(resources=[_Obj(uri="file:///guia.md", name="guia")])

    async def read_resource(self, uri):
        return _Obj(contents=[_Obj(text="conteúdo do "), _Obj(text=str(uri)), _Obj(text="", blob=b"x")])

    async def list_prompts(self, cursor=None):
        return _Obj(prompts=[_Obj(name="revisar")])

    async def get_prompt(self, name, arguments=None):
        return _Obj(messages=[
            _Obj(role="system", content=_Obj(text="seja crítico")),
            _Obj(role="user", content=_Obj(text=f"{name}:{arguments}")),
        ])


async def test_resource_text_concatena_so_texto():
    from jangada_ai.mcp import MCPClient
    mcp = MCPClient("http://x")
    mcp._session = _FakeSession()
    assert await mcp.resource_text("file:///guia.md") == "conteúdo do \nfile:///guia.md"


async def test_prompt_messages_vira_messages_da_jangada():
    from jangada_ai.mcp import MCPClient
    mcp = MCPClient("http://x")
    mcp._session = _FakeSession()
    msgs = await mcp.prompt_messages("revisar", {"texto": "oi"})
    assert [m.role for m in msgs] == ["system", "user"]
    assert msgs[0].content == "seja crítico"
    assert "revisar:" in msgs[1].content


# ----------------- paginação (nextCursor) -----------------

class _PaginatedSession:
    """3 páginas de tools/resources/prompts (2 itens, 2 itens, 1 item) — segue
    o mesmo shape do SDK real (PaginatedResult.nextCursor)."""
    PAGES = [["a", "b"], ["c", "d"], ["e"]]

    async def list_tools(self, cursor=None):
        return self._page(cursor, "tools")

    async def list_resources(self, cursor=None):
        return self._page(cursor, "resources")

    async def list_prompts(self, cursor=None):
        return self._page(cursor, "prompts")

    def _page(self, cursor, attr):
        i = int(cursor) if cursor else 0
        proximo = str(i + 1) if i + 1 < len(self.PAGES) else None
        itens = [_Obj(name=n) for n in self.PAGES[i]]
        return _Obj(**{attr: itens, "nextCursor": proximo})


@pytest.mark.parametrize("metodo", ["list_tools", "list_resources", "list_prompts"])
async def test_paginacao_segue_nextcursor_ate_esgotar(metodo):
    # Regressão: list_tools/list_resources/list_prompts ignoravam nextCursor e
    # só devolviam a 1ª página — servidores com muitas tools ficavam incompletos.
    from jangada_ai.mcp import MCPClient
    mcp = MCPClient("http://x")
    mcp._session = _PaginatedSession()
    itens = await getattr(mcp, metodo)()
    assert [it.name for it in itens] == ["a", "b", "c", "d", "e"]


# ----------------- __aenter__: erro de conexão não pode escapar cru -----------------

class _FakeExceptionGroup(Exception):
    """Fake de ExceptionGroup: só precisa do atributo `.exceptions` (a lib
    descasca por duck typing, não por isinstance — funciona no 3.10 sem o
    ExceptionGroup nativo)."""
    def __init__(self, exceptions):
        super().__init__("grupo")
        self.exceptions = exceptions


class _HTTPStatusErrorFake(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.response = _Obj(status_code=status_code)


async def test_aenter_converte_exceptiongroup_em_erro_da_lib(monkeypatch):
    # Regressão: uma falha real (ex.: 403 de token inválido) chega envelopada
    # num ExceptionGroup ao lado de um CancelledError das tasks irmãs — um
    # `except Exception` comum não pega isso e o erro cru escapava (já visto
    # derrubando o startup de um FastAPI).
    pytest.importorskip("mcp")
    from jangada_ai.errors import APIConnectionError
    from jangada_ai.mcp import MCPClient

    grupo = _FakeExceptionGroup([asyncio.CancelledError(), _HTTPStatusErrorFake(403)])

    @contextlib.asynccontextmanager
    async def _quebra(*a, **kw):
        raise grupo
        yield  # pragma: no cover

    monkeypatch.setattr("mcp.client.streamable_http.streamablehttp_client", _quebra, raising=False)

    mcp_client = MCPClient("https://mcp.exemplo/mcp")
    with pytest.raises(APIConnectionError, match="HTTP 403") as exc_info:
        async with mcp_client:
            pass
    assert exc_info.value.status_code == 403
    assert exc_info.value.original is grupo


async def test_aenter_repropaga_cancellederror_puro_sem_grupo(monkeypatch):
    # Um CancelledError "puro" (cancelamento genuíno vindo de fora, sem causa
    # real agrupada) não deve ser convertido — é cancelamento cooperativo real.
    pytest.importorskip("mcp")
    from jangada_ai.mcp import MCPClient

    @contextlib.asynccontextmanager
    async def _cancela(*a, **kw):
        raise asyncio.CancelledError()
        yield  # pragma: no cover

    monkeypatch.setattr("mcp.client.streamable_http.streamablehttp_client", _cancela, raising=False)

    mcp_client = MCPClient("https://mcp.exemplo/mcp")
    with pytest.raises(asyncio.CancelledError):
        async with mcp_client:
            pass


async def test_aenter_converte_erro_que_so_aparece_no_aclose(monkeypatch):
    # Regressão real reportada por usuário (pós-1.8.3): num servidor que recusa
    # a conexão HTTP (400/403) via streamable-http, a falha real só aparece
    # quando o task group do transporte é FECHADO (aqui, dentro do próprio
    # `await self._stack.aclose()`) — o `exc` capturado no `except` é um
    # CancelledError "puro" das tasks irmãs. A 1.8.3 só convertia quando a causa
    # já vinha agrupada no `exc` ORIGINAL; se `aclose()` levantasse por cima,
    # esse erro escapava cru (ExceptionGroup), sem nunca chegar no `if
    # isinstance(exc, Exception)...`.
    pytest.importorskip("mcp")
    from jangada_ai.errors import APIConnectionError
    from jangada_ai.mcp import MCPClient

    grupo = _FakeExceptionGroup([asyncio.CancelledError(), _HTTPStatusErrorFake(400)])

    class _StreamCtxFalhaNoClose:
        async def __aenter__(self):
            return (object(), object(), None)

        async def __aexit__(self, *exc):
            raise grupo   # a causa real só aparece ao fechar o task group

    class _SessionQueFalhaNoInitialize:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def initialize(self):
            raise asyncio.CancelledError()   # sintoma: cancelamento "puro" aqui

    monkeypatch.setattr(
        "mcp.client.streamable_http.streamablehttp_client",
        lambda *a, **kw: _StreamCtxFalhaNoClose(),
        raising=False,   # mcp 2.x removeu a grafia antiga; a lib a usa se existir
    )
    monkeypatch.setattr("mcp.ClientSession", _SessionQueFalhaNoInitialize)

    mcp_client = MCPClient("http://localhost:9000/mcp")
    with pytest.raises(APIConnectionError, match="HTTP 400") as exc_info:
        async with mcp_client:
            pass
    assert exc_info.value.status_code == 400


def test_to_root_normaliza_caminho_e_tupla():
    pytest.importorskip("mcp")
    from jangada_ai.mcp import _to_root
    r = _to_root("./workspace")
    assert str(r.uri).startswith("file://") and "workspace" in str(r.uri)
    r2 = _to_root(("/tmp/dados", "Dados"))
    assert r2.name == "Dados" and str(r2.uri) == "file:///tmp/dados"


async def test_sampling_callback_usa_o_llm_da_jangada():
    pytest.importorskip("mcp")
    from mcp import types as t

    from jangada_ai.mcp import make_sampling_callback

    class _LLM:
        async def acomplete(self, prompt, *, history=None, system=None, max_tokens=None):
            self.system = system
            return Completion(text=f"resp[{history[-1].content}]", model="m", provider="fake")

    llm = _LLM()
    cb = make_sampling_callback(llm)
    params = _Obj(
        messages=[t.SamplingMessage(role="user", content=t.TextContent(type="text", text="analise"))],
        systemPrompt="seja expert", maxTokens=100,
    )
    res = await cb(None, params)
    assert isinstance(res, t.CreateMessageResult)
    assert res.content.text == "resp[analise]"
    assert res.role == "assistant" and llm.system == "seja expert"


def test_session_callbacks_so_inclui_o_configurado():
    pytest.importorskip("mcp")
    from jangada_ai.mcp import MCPClient

    class _DummyLLM: ...
    mcp = MCPClient("http://x", roots=["./w"], sampling_llm=_DummyLLM())
    cbs = mcp._session_callbacks()
    assert set(cbs) == {"list_roots_callback", "sampling_callback"}   # elicitation/logging ausentes
    assert MCPClient("http://x")._session_callbacks() == {}           # nada configurado -> vazio


def test_prompt_none_continua_so_do_historico():
    from jangada_ai import LLM
    llm = LLM("fake", "m")   # FakeProvider (conftest) ecoa a última mensagem em .raw
    comp = llm.complete(None, history=[Message("user", "oi"), Message("assistant", "olá")])
    assert comp.raw == "olá"   # prompt=None NÃO adicionou mensagem de usuário vazia


# ----------------- transporte SSE, auth_token, timeout (item 8/9) -----------------

def test_transport_detectado_pela_url_ou_explicito():
    from jangada_ai.mcp import MCPClient
    assert MCPClient("https://x/sse").transport == "sse"
    assert MCPClient("https://x/mcp/").transport == "streamable-http"
    assert MCPClient("https://x/mcp/", transport="sse").transport == "sse"
    with pytest.raises(ValueError, match="transport"):
        MCPClient("https://x", transport="websocket")


def test_auth_token_vira_header_authorization():
    from jangada_ai.mcp import MCPClient
    assert MCPClient("https://x", auth_token="abc123").headers == {"Authorization": "Bearer abc123"}


def test_auth_token_nao_sobrescreve_header_explicito():
    from jangada_ai.mcp import MCPClient
    mcp = MCPClient("https://x", auth_token="abc", headers={"Authorization": "Bearer manual"})
    assert mcp.headers["Authorization"] == "Bearer manual"


async def test_aenter_usa_sse_quando_transporte_e_sse(monkeypatch):
    pytest.importorskip("mcp")
    from jangada_ai.mcp import MCPClient

    chamado: dict = {}

    @contextlib.asynccontextmanager
    async def _sse_fake(url, **kw):
        chamado["url"], chamado["kw"] = url, kw
        yield (object(), object())

    class _SessionOk:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *exc): return False
        async def initialize(self): return None

    monkeypatch.setattr("mcp.client.sse.sse_client", _sse_fake)
    monkeypatch.setattr("mcp.ClientSession", _SessionOk)

    async with MCPClient("https://meu-mcp/sse", auth_token="tok", timeout=5):
        pass
    assert chamado["url"] == "https://meu-mcp/sse"
    assert chamado["kw"]["headers"]["Authorization"] == "Bearer tok"
    assert chamado["kw"]["timeout"] == 5


# ----------------- keep_alive / connect / aclose / reconnect / ping (item 9/10) -----------------

async def test_call_sem_conexao_levanta_sem_keep_alive():
    from jangada_ai.mcp import MCPClient
    mcp = MCPClient("https://x")
    with pytest.raises(RuntimeError, match="não está conectado"):
        await mcp.list_tools()


async def test_keep_alive_conecta_sozinho_na_1a_chamada():
    from jangada_ai.mcp import MCPClient
    mcp = MCPClient("https://x", keep_alive=True)

    async def _connect_fake():
        mcp._session = _Obj(list_tools=lambda cursor=None: _corrotina_lista())
        return mcp

    async def _corrotina_lista():
        return _Obj(tools=[_Obj(name="a")], nextCursor=None)

    mcp.connect = _connect_fake
    itens = await mcp.list_tools()
    assert [i.name for i in itens] == ["a"]


from jangada_ai.errors import APIConnectionError as _APIConnErr


class ConnectError(Exception):
    """Mesmo NOME do httpx.ConnectError: a requisição nem saiu — é o único caso
    em que o keep_alive repete um `call_tool` (não idempotente) sozinho."""


async def test_keep_alive_reconecta_uma_vez_em_erro_de_conexao():
    from jangada_ai.mcp import MCPClient

    class _SessaoQuebrada:
        async def call_tool(self, name, args):
            raise ConnectError("caiu")

    class _SessaoOk:
        async def call_tool(self, name, args):
            return "ok"

    mcp = MCPClient("https://x", keep_alive=True)
    mcp._session = _SessaoQuebrada()

    async def _reconnect():
        mcp._session = _SessaoOk()
        return mcp

    mcp.reconnect = _reconnect
    assert await mcp.call_tool("f", {}) == "ok"


async def test_keep_alive_reconecta_so_uma_vez_com_chamadas_concorrentes():
    # Regressão: N chamadas concorrentes que percebem a conexão caída ao mesmo
    # tempo não podem disparar N reconnects (cada um fechando/reabrindo por
    # cima do outro) -- só a primeira reconecta de verdade; as outras esperam
    # o lock e reaproveitam a sessão nova.
    from jangada_ai.mcp import MCPClient

    reconectou = 0

    class _SessaoQuebrada:
        async def call_tool(self, name, args):
            raise ConnectError("caiu")

    class _SessaoOk:
        async def call_tool(self, name, args):
            return "ok"

    mcp = MCPClient("https://x", keep_alive=True)
    mcp._session = _SessaoQuebrada()

    async def _reconnect():
        nonlocal reconectou
        reconectou += 1
        await asyncio.sleep(0.01)   # simula o tempo real de reconectar
        mcp._session = _SessaoOk()
        return mcp

    mcp.reconnect = _reconnect
    resultados = await asyncio.gather(*[mcp.call_tool("f", {}) for _ in range(5)])
    assert resultados == ["ok"] * 5
    assert reconectou == 1


async def test_keep_alive_double_check_nao_reconecta_se_sessao_ja_foi_trocada():
    # Regressão real (reportada por um usuário): o double-check tinha que
    # comparar com a sessão que ESSA chamada usou (capturada ANTES da chamada
    # falhar) -- comparando com self._session no momento em que cai no
    # except (depois de outra coisa já ter trocado a sessão nesse meio
    # tempo), a comparação seria trivialmente verdadeira (lê e compara a
    # mesma variável) e reconectaria de novo por cima de uma sessão já boa.
    from jangada_ai.mcp import MCPClient

    liberar = asyncio.Event()
    reconexoes = []

    class _SessaoLentaQuebrada:
        async def call_tool(self, name, args):
            await liberar.wait()
            raise ConnectError("caiu")

    class _SessaoOk:
        async def call_tool(self, name, args):
            return "ok"

    mcp = MCPClient("https://x", keep_alive=True)
    mcp._session = _SessaoLentaQuebrada()

    async def _reconnect():
        reconexoes.append(1)
        mcp._session = _SessaoOk()
        return mcp

    mcp.reconnect = _reconnect

    tarefa = asyncio.ensure_future(mcp.call_tool("f", {}))
    await asyncio.sleep(0)   # deixa a tarefa entrar no call_tool e travar no wait()

    # simula: outra chamada já resolveu a troca de sessão enquanto essa
    # continuava travada na chamada antiga
    mcp._session = _SessaoOk()

    liberar.set()   # agora a chamada travada finalmente falha
    resultado = await tarefa

    assert resultado == "ok"
    assert reconexoes == []   # não reconectou de novo por cima da sessão já boa


async def test_reconexao_usa_cooldown_para_nao_reconectar_em_fila(monkeypatch):
    # Regressão real: sem cooldown, cada chamada que esperava a vez no lock
    # tentava reconectar de novo (e esperar o timeout completo de connect)
    # mesmo sabendo que a tentativa mais recente tinha acabado de falhar --
    # com 5 chamadas e timeout de 30s, a 5ª esperava ~150s pra falhar.
    import jangada_ai.mcp as mcp_mod

    monkeypatch.setattr(mcp_mod, "_RECONEXAO_COOLDOWN_S", 10.0)

    tentativas = []

    class _SessaoQuebrada:
        async def call_tool(self, name, args):
            raise ConnectError("caiu")

    mcp = mcp_mod.MCPClient("https://x", keep_alive=True)
    mcp._session = _SessaoQuebrada()

    async def _reconnect_falha():
        tentativas.append(1)
        raise RuntimeError("servidor fora do ar")

    mcp.reconnect = _reconnect_falha

    with pytest.raises(_APIConnErr):
        await mcp.call_tool("f", {})
    assert len(tentativas) == 1

    with pytest.raises(_APIConnErr):
        await mcp.call_tool("f", {})
    assert len(tentativas) == 1   # ainda no cooldown -- não tentou de novo


async def test_reconexao_lenta_ainda_usa_cooldown_com_chamadas_concorrentes(monkeypatch):
    # Regressão real: o timestamp cacheado era de ANTES de chamar fn()
    # (connect/reconnect), não do momento em que fn() FALHOU -- se a
    # tentativa demorasse mais que o próprio cooldown (caso real: timeout de
    # 30s vs cooldown de 5s), o cache já nascia "expirado" pro próximo da
    # fila, que tentava reconectar de novo. Aqui: tentativa de 0,6s vs
    # cooldown de 0,1s (mesma proporção, mais rápido pro teste).
    import jangada_ai.mcp as mcp_mod

    monkeypatch.setattr(mcp_mod, "_RECONEXAO_COOLDOWN_S", 0.1)

    tentativas = []

    class _SessaoQuebrada:
        async def call_tool(self, name, args):
            await asyncio.sleep(0)
            raise ConnectError("caiu")

    mcp = mcp_mod.MCPClient("https://x", keep_alive=True)
    mcp._session = _SessaoQuebrada()

    async def _reconnect_lento_e_falho():
        tentativas.append(1)
        await asyncio.sleep(0.6)   # mais lento que o cooldown
        raise RuntimeError("servidor fora do ar")

    mcp.reconnect = _reconnect_lento_e_falho

    resultados = await asyncio.gather(
        *[mcp.call_tool("f", {}) for _ in range(5)], return_exceptions=True
    )
    assert len(tentativas) == 1   # só 1 tentativa de verdade
    assert all(isinstance(r, _APIConnErr) for r in resultados)


async def test_conexao_inicial_lenta_ainda_usa_cooldown_com_chamadas_concorrentes(monkeypatch):
    # Mesma regressão, mas no caminho da 1ª conexão (self._session nunca
    # setado), não no de reconexão.
    import jangada_ai.mcp as mcp_mod

    monkeypatch.setattr(mcp_mod, "_RECONEXAO_COOLDOWN_S", 0.1)

    tentativas = []
    mcp = mcp_mod.MCPClient("https://x", keep_alive=True)

    async def _connect_lento_e_falho():
        tentativas.append(1)
        await asyncio.sleep(0.6)
        raise RuntimeError("servidor fora do ar")

    mcp.connect = _connect_lento_e_falho

    resultados = await asyncio.gather(
        *[mcp.list_tools() for _ in range(5)], return_exceptions=True
    )
    assert len(tentativas) == 1
    assert all(isinstance(r, _APIConnErr) for r in resultados)


async def test_reconexao_tenta_de_novo_apos_cooldown_expirar(monkeypatch):
    import jangada_ai.mcp as mcp_mod

    monkeypatch.setattr(mcp_mod, "_RECONEXAO_COOLDOWN_S", 0.01)

    tentativas = []

    class _SessaoQuebrada:
        async def call_tool(self, name, args):
            raise ConnectError("caiu")

    mcp = mcp_mod.MCPClient("https://x", keep_alive=True)
    mcp._session = _SessaoQuebrada()

    async def _reconnect_falha():
        tentativas.append(1)
        raise RuntimeError("servidor fora do ar")

    mcp.reconnect = _reconnect_falha

    with pytest.raises(_APIConnErr):
        await mcp.call_tool("f", {})
    assert len(tentativas) == 1

    await asyncio.sleep(0.02)   # espera o cooldown expirar

    with pytest.raises(_APIConnErr):
        await mcp.call_tool("f", {})
    assert len(tentativas) == 2   # cooldown expirou -- tentou de novo


async def test_keep_alive_reconexao_falha_todas_recebem_erro_de_conexao_nao_attributeerror(monkeypatch):
    # Regressão real: reconnect() chama aclose() (zera self._session) ANTES
    # de connect() falhar. As chamadas que só esperavam a vez no lock
    # comparavam self._session (agora None) contra a sessão antiga
    # (não-None) -- False -- e pulavam o _conectar_com_cooldown direto pro
    # getattr(None, metodo), estourando AttributeError em vez do erro de
    # conexão real. Reproduzido: 5 chamadas simultâneas com o servidor fora
    # do ar geravam 1 APIConnectionError + 4 AttributeError.
    import jangada_ai.mcp as mcp_mod
    from jangada_ai.errors import APIConnectionError

    monkeypatch.setattr(mcp_mod, "_RECONEXAO_COOLDOWN_S", 10.0)

    tentativas = []

    class _SessaoQuebrada:
        async def call_tool(self, name, args):
            await asyncio.sleep(0)   # yield real -- dá tempo das 5 chamadas tentarem antes de qualquer reconexão terminar
            raise ConnectError("caiu")

    mcp = mcp_mod.MCPClient("https://x", keep_alive=True)
    mcp._session = _SessaoQuebrada()

    async def _reconnect_falha():
        tentativas.append(1)
        await asyncio.sleep(0.01)   # simula o tempo real de tentar conectar
        await mcp.aclose()          # zera self._session ANTES de falhar -- igual o reconnect() real
        raise APIConnectionError("servidor fora do ar", provider="mcp")

    mcp.reconnect = _reconnect_falha

    resultados = await asyncio.gather(
        *[mcp.call_tool("f", {}) for _ in range(5)], return_exceptions=True
    )
    assert len(tentativas) == 1   # só 1 tentativa de conexão de verdade
    assert all(isinstance(r, APIConnectionError) for r in resultados)   # nenhum AttributeError


async def test_keep_alive_nao_reconecta_em_erro_de_logica_da_tool():
    # Erro de LÓGICA da tool (não de transporte) não pode disparar reconexão —
    # isso dobraria uma chamada com efeito colateral de verdade.
    from jangada_ai.mcp import MCPClient

    chamadas = []

    class _Sessao:
        async def call_tool(self, name, args):
            chamadas.append(1)
            raise ValueError("argumento inválido")

    mcp = MCPClient("https://x", keep_alive=True)
    mcp._session = _Sessao()
    with pytest.raises(ValueError):
        await mcp.call_tool("f", {})
    assert len(chamadas) == 1   # não repetiu a chamada


async def test_connect_e_idempotente_quando_ja_conectado():
    from jangada_ai.mcp import MCPClient
    mcp = MCPClient("https://x")
    marcador = object()
    mcp._session = marcador
    assert await mcp.connect() is mcp
    assert mcp._session is marcador


async def test_aclose_fecha_a_stack_e_zera_a_sessao():
    from jangada_ai.mcp import MCPClient

    fechado = []

    class _Stack:
        async def aclose(self):
            fechado.append(1)

    mcp = MCPClient("https://x")
    mcp._session = object()
    mcp._stack = _Stack()
    await mcp.aclose()
    assert fechado == [1]
    assert mcp._session is None


async def test_reconnect_fecha_e_reabre():
    from jangada_ai.mcp import MCPClient

    eventos = []
    mcp = MCPClient("https://x")

    async def _aclose():
        eventos.append("close")

    async def _connect():
        eventos.append("connect")
        return mcp

    mcp.aclose = _aclose
    mcp.connect = _connect
    await mcp.reconnect()
    assert eventos == ["close", "connect"]


async def test_ping_chama_send_ping_da_sessao():
    from jangada_ai.mcp import MCPClient

    class _Sessao:
        async def send_ping(self):
            return "pong"

    mcp = MCPClient("https://x")
    mcp._session = _Sessao()
    assert await mcp.ping() == "pong"


# ----------------- paginação: cursor repetido não trava (menor, pós-1.8.3) -----------------

async def test_paginacao_para_se_cursor_repetir():
    from jangada_ai.mcp import MCPClient

    class _SessaoCursorRepetido:
        async def list_tools(self, cursor=None):
            return _Obj(tools=[_Obj(name="a")], nextCursor="sempre-o-mesmo")

    mcp = MCPClient("https://x")
    mcp._session = _SessaoCursorRepetido()
    itens = await mcp.list_tools()
    assert [i.name for i in itens] == ["a", "a"]   # 1ª página + a repetida, depois para


async def test_paginacao_para_no_limite_com_cursores_sempre_diferentes(monkeypatch):
    # Servidor mal-comportado que nunca repete o cursor (então a checagem de
    # repetição não pega) tem que parar assim mesmo, num limite defensivo.
    import jangada_ai.mcp as mcp_mod

    monkeypatch.setattr(mcp_mod, "_MAX_PAGINAS_MCP", 3)

    class _SessaoCursorInfinito:
        def __init__(self):
            self.chamadas = 0

        async def list_tools(self, cursor=None):
            self.chamadas += 1
            return _Obj(tools=[_Obj(name=str(self.chamadas))], nextCursor=f"cursor-{self.chamadas}")

    sessao = _SessaoCursorInfinito()
    mcp = mcp_mod.MCPClient("https://x")
    mcp._session = sessao
    # Regressão: bater no limite SEM esgotar o cursor não pode passar em
    # silêncio — seria o mesmo bug de paginação truncada de antes da 1.8.3.
    with pytest.warns(UserWarning, match="páginas sem esgotar"):
        itens = await mcp.list_tools()
    assert sessao.chamadas == 3          # parou no limite, não ficou pra sempre
    assert [i.name for i in itens] == ["1", "2", "3"]


# ----------------- allowed_tools / tool_result_text renomeado (item 11/12) -----------------

async def test_mcp_tools_filtra_por_allowed_tools():
    from jangada_ai.mcp import mcp_tools

    class _Client:
        async def list_tools(self):
            return [_Obj(name="ler", description="", inputSchema={}),
                    _Obj(name="apagar", description="", inputSchema={})]

    tools = await mcp_tools(_Client(), allowed_tools=["ler"])
    assert [t.name for t in tools] == ["ler"]


def test_tool_result_text_exportado_e_publico():
    from jangada_ai import tool_result_text as do_pacote
    from jangada_ai.mcp import tool_result_text as do_modulo
    assert do_pacote is do_modulo
    assert do_modulo(_Obj(content=[_Obj(text="ok")])) == "ok"


def test_result_text_alias_de_compat_com_o_nome_privado_antigo():
    # _result_text era o nome (privado) até a 1.8.3 -- mantém como alias pra
    # não quebrar quem já importava, mesmo sendo um nome underscore.
    from jangada_ai.mcp import _result_text, tool_result_text
    assert _result_text is tool_result_text


# ----------------- sampling: temperature/stopSequences/imagem (item 15) -----------------

async def test_sampling_callback_honra_temperature_stopsequences_e_imagem():
    pytest.importorskip("mcp")
    import base64

    from mcp import types as t

    from jangada_ai.mcp import make_sampling_callback
    from jangada_ai.message import ImagePart

    class _LLM:
        async def acomplete(self, prompt, *, history=None, system=None, max_tokens=None,
                            temperature=None, stop=None):
            self.temperature, self.stop, self.history = temperature, stop, history
            return Completion(text="ok", model="m", provider="fake")

    llm = _LLM()
    cb = make_sampling_callback(llm)
    img_b64 = base64.b64encode(b"fakebytes").decode()
    params = _Obj(
        messages=[t.SamplingMessage(
            role="user",
            content=[t.TextContent(type="text", text="veja a imagem"),
                    t.ImageContent(type="image", data=img_b64, mimeType="image/png")],
        )],
        systemPrompt="seja expert", maxTokens=100, temperature=0.3, stopSequences=["FIM"],
    )
    res = await cb(None, params)
    assert llm.temperature == 0.3
    assert llm.stop == ["FIM"]
    assert any(isinstance(p, ImagePart) for p in llm.history[0].content)
    assert res.content.text == "ok"


# ----------------- run_agent: history, callbacks, retorno enriquecido (item 5/6/7/11) -----------------

class _FakeAgentLLMComCusto:
    def __init__(self):
        self.calls = 0

    async def acomplete(self, prompt, *, history=None, system=None, tools=None):
        self.calls += 1
        if self.calls == 1:
            c = Completion(text="", model="m", provider="fake",
                          tool_calls=[ToolCall(id="c1", name="roll_dice", args={"n": 3})])
        else:
            c = Completion(text="rolei e deu 4", model="m", provider="fake")
        c.cost = 0.01
        c.usage = {"input_tokens": 10, "output_tokens": 5}
        return c


async def test_run_agent_retorno_enriquecido():
    from jangada_ai.mcp import run_agent

    comp = await run_agent(_FakeAgentLLMComCusto(), "role uns dados", client=_FakeMCP())
    assert comp.text == "rolei e deu 4"
    assert comp.iterations == 2
    assert comp.stopped_by_limit is False
    assert comp.cost_total == pytest.approx(0.02)
    assert comp.usage_total == {"input_tokens": 20, "output_tokens": 10}
    assert comp.cost_complete is True
    assert len(comp.tool_trace) == 1
    assert comp.tool_trace[0]["is_error"] is False
    assert "roll_dice" in comp.tool_trace[0]["result"]


async def test_run_agent_aceita_history_sem_prompt_vazio():
    from jangada_ai.mcp import run_agent

    llm = _RecordingAgentLLM()
    hist = [Message("user", "oi"), Message("assistant", "olá")]
    with pytest.warns(UserWarning):
        await run_agent(llm, None, client=_FakeMCPIsError(), history=hist, max_iterations=1)
    assert llm.last_history[0].content == "oi"
    assert llm.last_history[1].content == "olá"
    assert llm.last_history[2].role == "assistant"   # nada de mensagem de usuário vazia entre os dois


async def test_run_agent_on_tool_call_veta_com_false():
    from jangada_ai.mcp import run_agent

    chamadas, resultados = [], []

    def vetar(call):
        chamadas.append(call.name)
        return False

    def registrar(call, result):
        resultados.append((call.name, result.is_error))

    with pytest.warns(UserWarning):
        comp = await run_agent(_FakeAgentLLM(), "role uns dados", client=_FakeMCP(), max_iterations=1,
                               on_tool_call=vetar, on_tool_result=registrar)
    assert chamadas == ["roll_dice"]
    assert resultados == [("roll_dice", True)]
    assert comp.tool_trace[0]["is_error"] is True
    assert "vetada" in comp.tool_trace[0]["result"]


async def test_run_agent_callbacks_podem_ser_async():
    from jangada_ai.mcp import run_agent

    vistos = []

    async def ver_chamada(call):
        vistos.append(("call", call.name))

    async def ver_resultado(call, result):
        vistos.append(("result", result.is_error))

    comp = await run_agent(_FakeAgentLLM(), "role uns dados", client=_FakeMCP(),
                           on_tool_call=ver_chamada, on_tool_result=ver_resultado)
    assert vistos == [("call", "roll_dice"), ("result", False)]
    assert comp.text == "rolei e deu 4"


async def test_run_agent_tools_pre_listadas_pula_list_tools():
    from jangada_ai.mcp import run_agent
    from jangada_ai.tools import Tool

    class _ClientSemListTools:
        async def list_tools(self):
            raise AssertionError("não devia chamar list_tools quando tools= já foi passado")

        async def call_tool(self, name, args):
            return _Obj(content=[_Obj(text="ok")])

    tools_prontas = [Tool(name="roll_dice", description="", parameters={"type": "object", "properties": {}})]
    llm = _FakeAgentLLM()
    comp = await run_agent(llm, "role uns dados", client=_ClientSemListTools(), tools=tools_prontas)
    assert comp.text == "rolei e deu 4"
    assert [t.name for t in llm.seen_tools] == ["roll_dice"]


async def test_run_agent_allowed_tools_ainda_filtra_com_tools_pre_listadas():
    # Regressão real: allowed_tools= não podia ser ignorado em silêncio só
    # porque tools= também veio -- é o mesmo tipo de bug corrigido no Gemini
    # (allowed_tools sendo ignorado sem aviso nenhum).
    from jangada_ai.mcp import run_agent
    from jangada_ai.tools import Tool

    class _LLMSemToolCall:
        def __init__(self):
            self.seen_tools = None

        async def acomplete(self, prompt, *, history=None, system=None, tools=None):
            self.seen_tools = tools
            return Completion(text="ok", model="m", provider="fake")

    tools_prontas = [
        Tool(name="ler", description="", parameters={"type": "object", "properties": {}}),
        Tool(name="apagar", description="", parameters={"type": "object", "properties": {}}),
    ]
    llm = _LLMSemToolCall()
    await run_agent(llm, "oi", client=_FakeMCP(), tools=tools_prontas, allowed_tools=["ler"])
    assert [t.name for t in llm.seen_tools] == ["ler"]


async def test_run_agent_allowed_tools_filtra_antes_do_modelo_ver():
    from jangada_ai.mcp import run_agent

    class _MultiToolMCP:
        async def list_tools(self):
            return [_Obj(name="roll_dice", description="", inputSchema={}),
                    _Obj(name="apagar_tudo", description="", inputSchema={})]

        async def call_tool(self, name, args):
            return _Obj(content=[_Obj(text="ok")])

    llm = _FakeAgentLLM()
    await run_agent(llm, "oi", client=_MultiToolMCP(), allowed_tools=["roll_dice"])
    assert [t.name for t in llm.seen_tools] == ["roll_dice"]
