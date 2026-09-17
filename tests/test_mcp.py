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

    monkeypatch.setattr("mcp.client.streamable_http.streamablehttp_client", _quebra)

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

    monkeypatch.setattr("mcp.client.streamable_http.streamablehttp_client", _cancela)

    mcp_client = MCPClient("https://mcp.exemplo/mcp")
    with pytest.raises(asyncio.CancelledError):
        async with mcp_client:
            pass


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
