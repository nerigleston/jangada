"""Agentes e times (B3): Agent, Squad (sequencial/hierárquico), RAGMemory, plan."""
from __future__ import annotations

import pytest

from jangada_ai import Agent, RAGMemory, Squad, plan
from jangada_ai.message import Completion, Message, ToolCall


class CostLLM:
    """LLM stub que responde com um custo fixo (`None` = modelo sem preço)."""

    def __init__(self, answer="ok", cost=0.001):
        self.answer, self._cost = answer, cost

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        c = Completion(text=self.answer, model="m", provider="fake")
        c.cost = self._cost
        return c

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)


class FakeLLM:
    """Emite uma tool_call na 1ª chamada (se `tool`), depois responde `answer`."""

    def __init__(self, *, answer="pronto", tool=None):
        self.answer = answer
        self.tool = tool          # (nome, args) | None
        self.calls = 0
        self.seen_tools = None

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.calls += 1
        self.seen_tools = tools
        if self.tool and self.calls == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="c1", name=self.tool[0], args=self.tool[1])])
        return Completion(text=self.answer, model="m", provider="fake")

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)

    async def astream(self, prompt, *, system=None, history=None, tools=None, **kw):
        for pedaco in self.answer.split(" "):
            yield pedaco + " "


class RecordingLLM:
    """Guarda o histórico/system recebidos; sempre responde `answer`."""

    def __init__(self, answer="ok"):
        self.answer = answer
        self.last_history = None
        self.last_system = None

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.last_history, self.last_system = history, system
        return Completion(text=self.answer, model="m", provider="fake")

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)

    async def astream(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.last_history, self.last_system = history, system
        yield self.answer


# --------------------- custo parcial (cost_complete) ---------------------

def test_agent_cost_complete_true_quando_precificado():
    r = Agent(CostLLM(cost=0.002), role="X").run("t")
    assert r.cost == pytest.approx(0.002)
    assert r.cost_complete is True


def test_agent_cost_complete_false_quando_sem_preco():
    r = Agent(CostLLM(cost=None), role="X").run("t")
    assert r.cost == 0.0                 # None não soma
    assert r.cost_complete is False      # ...e sinaliza custo desconhecido


def test_squad_cost_parcial_propaga_de_um_agente_sem_preco():
    # A precificado + B sem preço -> total parcial (só A), sinalizado no SquadResult
    squad = Squad([Agent(CostLLM(cost=0.001), role="A"),
                   Agent(CostLLM(cost=None), role="B")])
    r = squad.run("t")
    assert r.cost == pytest.approx(0.001)
    assert r.cost_complete is False


def test_squad_cost_complete_true_quando_todos_precificados():
    squad = Squad([Agent(CostLLM(cost=0.001), role="A"),
                   Agent(CostLLM(cost=0.002), role="B")])
    r = squad.run("t")
    assert r.cost == pytest.approx(0.003)
    assert r.cost_complete is True


# ----------------------------- Agent -----------------------------

def test_agent_sem_tools_responde_direto():
    llm = RecordingLLM("olá")
    res = Agent(llm, role="Saudador", goal="cumprimentar").run("oi")
    assert res.text == "olá" and res.iterations == 1
    assert "Saudador" in res_system(llm)


def res_system(llm):
    return llm.last_system or ""


def test_agent_executa_function_tool():
    chamada = []

    def soma(a: int, b: int) -> int:
        "Soma dois inteiros."
        chamada.append((a, b))
        return a + b

    llm = FakeLLM(answer="deu 5", tool=("soma", {"a": 2, "b": 3}))
    res = Agent(llm, role="Mat", tools=[soma]).run("quanto é 2+3?")

    assert chamada == [(2, 3)]            # a tool FOI executada localmente
    assert res.text == "deu 5"
    assert llm.calls == 2 and res.iterations == 2
    assert llm.seen_tools[0].name == "soma"   # schema da tool enviado ao modelo


def _ficha() -> dict:
    "Devolve a ficha do produto."
    return {"sku": "A1", "ativo": True, "tags": ["x"], "preco": None}


def test_agent_tool_que_devolve_dict_vai_como_json():
    # Regressão: str(saida) mandava o repr do Python ({'sku': 'A1', 'ativo': True})
    import json

    vistos = []
    llm = FakeLLM(answer="ok", tool=("_ficha", {}))
    Agent(llm, role="R", tools=[_ficha],
          on_tool_result=lambda call, r: vistos.append(r.content)).run("ficha?")
    assert json.loads(vistos[0]) == {"sku": "A1", "ativo": True, "tags": ["x"], "preco": None}


async def test_agent_arun_tool_que_devolve_lista_vai_como_json():
    import json

    async def lista() -> list:
        "Lista itens."
        return [{"id": 1}, {"id": 2}]

    vistos = []
    llm = FakeLLM(answer="ok", tool=("lista", {}))
    await Agent(llm, role="R", tools=[lista],
                on_tool_result=lambda call, r: vistos.append(r.content)).arun("lista?")
    assert json.loads(vistos[0]) == [{"id": 1}, {"id": 2}]


def test_agent_tool_escalar_continua_como_str():
    vistos = []

    def n() -> int:
        "Número."
        return 42

    llm = FakeLLM(answer="ok", tool=("n", {}))
    Agent(llm, role="R", tools=[n],
          on_tool_result=lambda call, r: vistos.append(r.content)).run("n?")
    assert vistos == ["42"]


def test_agent_usa_memoria():
    class Mem:
        def __init__(self): self.lembrado = []
        def recall(self, q): return "fato lembrado"
        def remember(self, t): self.lembrado.append(t)

    mem = Mem()
    llm = RecordingLLM("resposta")
    Agent(llm, role="X", memory=mem).run("pergunta")
    assert "fato lembrado" in llm.last_history[0].content   # recall injetado no prompt
    assert mem.lembrado and "resposta" in mem.lembrado[0]    # remember chamado depois


# ----------------------------- Squad sequencial -----------------------------

def test_squad_sequencial_handoff():
    a1, a2 = RecordingLLM("saida-1"), RecordingLLM("saida-2")
    squad = Squad([Agent(a1, role="A"), Agent(a2, role="B")])
    res = squad.run("tarefa")

    assert res.outputs == {"A": "saida-1", "B": "saida-2"}
    assert res.text == "saida-2"                         # saída do último
    assert "saida-1" in a2.last_history[0].content       # B recebeu a saída de A


# ----------------------------- Squad hierárquico (delegação) -----------------------------

def test_squad_manager_delega_ao_membro():
    membro_llm = FakeLLM(answer="resposta-do-especialista")
    membro = Agent(membro_llm, role="Especialista", goal="resolver")
    manager_llm = FakeLLM(answer="consolidado",
                          tool=("delegar_para_especialista", {"tarefa": "faça X"}))
    squad = Squad([membro], manager=Agent(manager_llm, role="Gerente"))

    res = squad.run("objetivo")
    assert res.text == "consolidado"
    assert membro_llm.calls == 1          # o membro foi acionado pela delegação
    # a tool de delegação foi oferecida ao gerente
    assert any(t.name == "delegar_para_especialista" for t in manager_llm.seen_tools)


# ----------------------------- plan -----------------------------

def test_plan_decompoe_e_respeita_limite():
    class ParseLLM:
        def parse(self, prompt, schema, **kw):
            return Completion(text="", model="m", provider="fake",
                              parsed=schema(tarefas=["t1", "t2", "t3"]))

    tarefas = plan(ParseLLM(), "lançar newsletter", max_tasks=2)
    assert tarefas == ["t1", "t2"]        # respeita max_tasks


# ----------------------------- RAGMemory -----------------------------

def test_rag_memory_recall_e_remember():
    class Chunk:
        content = "lembrança relevante"

    class FakeResult:
        chunk = Chunk()

    class FakeRAG:
        def __init__(self): self.added = []
        def search(self, q, k): return [FakeResult()]
        def add_texts(self, texts): self.added.extend(texts)

    rag = FakeRAG()
    mem = RAGMemory(rag, k=2)
    assert "lembrança relevante" in mem.recall("q")
    mem.remember("novo fato")
    assert rag.added == ["novo fato"]


# ----------------------------- async -----------------------------

async def test_agent_arun_sem_mcp():
    llm = FakeLLM(answer="async ok")
    res = await Agent(llm, role="X").arun("oi")
    assert res.text == "async ok"


async def test_agent_arun_executa_tool_async():
    """tool `async def` deve ser aguardada (não virar '<coroutine>')."""
    chamada = []

    async def consulta(x: int) -> str:
        "Consulta assíncrona."
        chamada.append(x)
        return f"valor={x * 2}"

    llm = FakeLLM(answer="deu 84", tool=("consulta", {"x": 42}))
    res = await Agent(llm, role="Async", tools=[consulta]).arun("consulta 42")

    assert chamada == [42]                       # a corrotina FOI aguardada
    assert res.text == "deu 84"
    # o tool_result enviado de volta carrega o valor, não um repr de coroutine
    tool_msg = res.messages[-1]
    assert "valor=84" in str(tool_msg.content)
    assert "coroutine" not in str(tool_msg.content)


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _McpIsErrorClient:
    """MCPClient fake: call_tool 'sucede' no RPC mas a tool reporta erro
    (isError=True) — diferente de uma exceção, que já era tratada."""
    async def list_tools(self):
        # a tool precisa estar entre as oferecidas: nome fora da lista não executa
        return [_Obj(name="apagar_arquivo", description="", inputSchema={"type": "object"})]

    async def call_tool(self, name, args):
        return _Obj(content=[_Obj(text="acesso negado")], isError=True)


async def test_agent_arun_mcp_propaga_is_error():
    # Regressão: isError=True do MCP (chamada bem-sucedida, tool reportou
    # falha) tem que chegar ao modelo como tool_result de erro — antes virava
    # sucesso porque `_exec_async` não olhava `res.isError`.
    llm = FakeLLM(answer="entendido", tool=("apagar_arquivo", {"path": "/x"}))
    res = await Agent(llm, role="X", mcp_client=_McpIsErrorClient()).arun("apague /x")
    tool_msg = res.messages[-1]
    assert tool_msg.content[0].is_error is True
    assert tool_msg.content[0].content == "acesso negado"


class _AlwaysToolLLM:
    """Nunca para de pedir a mesma tool — força bater em max_iterations."""
    def __init__(self):
        self.calls = 0

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.calls += 1
        return Completion(text="", model="m", provider="fake",
                          tool_calls=[ToolCall(id=f"c{self.calls}", name="f", args={})])

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)


def _f(**kw) -> str:
    return "ok"


def test_agent_run_stopped_by_limit_quando_bate_no_limite():
    # Regressão: bater em max_iterations com tool_calls pendentes passava em
    # silêncio (sem erro, sem aviso, sem sinal no resultado).
    llm = _AlwaysToolLLM()
    with pytest.warns(UserWarning, match="max_iterations=2"):
        res = Agent(llm, role="X", tools=[_f], max_iterations=2).run("tarefa")
    assert res.stopped_by_limit is True
    assert res.iterations == 2


async def test_agent_arun_stopped_by_limit_quando_bate_no_limite():
    llm = _AlwaysToolLLM()
    with pytest.warns(UserWarning, match="max_iterations=2"):
        res = await Agent(llm, role="X", tools=[_f], max_iterations=2).arun("tarefa")
    assert res.stopped_by_limit is True


def test_agent_run_stopped_by_limit_false_quando_termina_normal():
    # Sanity: quando o modelo para de pedir tool por conta própria, o campo
    # novo não pode acusar limite atingido.
    llm = FakeLLM(answer="pronto")
    res = Agent(llm, role="X").run("oi")
    assert res.stopped_by_limit is False


def test_agent_run_sync_rejeita_tool_async():
    """no loop síncrono, tool async vira tool_result de erro claro (não trava)."""
    async def consulta(x: int) -> str:
        "Consulta assíncrona."
        return f"valor={x}"

    llm = FakeLLM(answer="final", tool=("consulta", {"x": 1}))
    res = Agent(llm, role="Sync", tools=[consulta]).run("vai")

    tool_msg = res.messages[2]                   # assistant(tool_call) -> tool_result
    assert "assíncrona" in str(tool_msg.content)
    assert "coroutine" not in str(tool_msg.content)


# ----------------------------- history multi-turno (5.2) -----------------------------

def test_agent_run_aceita_history():
    """`history=` injeta turnos anteriores antes da nova tarefa."""
    from jangada_ai.message import Message

    llm = RecordingLLM("ok")
    anterior = [Message("user", "quem é você?"), Message("assistant", "sou a Sofia")]
    Agent(llm, role="Sofia").run("e antes disso?", history=anterior)

    # o histórico recebido pelo LLM começa com os turnos anteriores...
    assert llm.last_history[0].content == "quem é você?"
    assert llm.last_history[1].content == "sou a Sofia"
    # ...e termina com a nova tarefa
    assert "e antes disso?" in str(llm.last_history[-1].content)


# ----------------------------- callbacks/allowed_tools/tool_trace (backlog 7/11) -----------------------------

def test_agent_run_on_tool_call_veta_com_false():
    chamadas, resultados = [], []

    def vetar(call):
        chamadas.append(call.name)
        return False

    def registrar(call, result):
        resultados.append((call.name, result.is_error))

    llm = FakeLLM(answer="final", tool=("apagar", {}))
    res = Agent(llm, role="X", tools=[_f], on_tool_call=vetar, on_tool_result=registrar).run("vai")
    assert chamadas == ["apagar"]
    assert resultados == [("apagar", True)]
    assert len(res.tool_trace) == 1
    assert res.tool_trace[0]["is_error"] is True
    assert "vetada" in res.tool_trace[0]["result"]


async def test_agent_arun_on_tool_call_veta_com_false_async():
    async def vetar(call):
        return False

    llm = FakeLLM(answer="final", tool=("apagar", {}))
    res = await Agent(llm, role="X", tools=[_f], on_tool_call=vetar).arun("vai")
    assert res.tool_trace[0]["is_error"] is True
    assert "vetada" in res.tool_trace[0]["result"]


def test_agent_run_tool_trace_registra_chamadas_normais():
    llm = FakeLLM(answer="final", tool=("_f", {}))
    res = Agent(llm, role="X", tools=[_f]).run("vai")
    assert len(res.tool_trace) == 1
    assert res.tool_trace[0]["call"].name == "_f"
    assert res.tool_trace[0]["is_error"] is False


async def test_agent_arun_mcp_tools_cache_pula_list_tools():
    # mcp_tools_cache evita relistar as tools do MCP em toda chamada de arun
    # (ex.: um chatbot chamando arun por mensagem).
    class _ClientSemListTools:
        async def list_tools(self):
            raise AssertionError("não devia chamar list_tools com mcp_tools_cache=")

        async def call_tool(self, name, args):
            return type("R", (), {"content": [type("C", (), {"text": "ok"})()], "isError": False})()

    from jangada_ai.tools import Tool
    cache = [Tool(name="ler", description="", parameters={"type": "object", "properties": {}})]

    llm = FakeLLM(answer="pronto", tool=("ler", {}))
    res = await Agent(llm, role="X", mcp_client=_ClientSemListTools(), mcp_tools_cache=cache).arun("vai")
    assert res.text == "pronto"
    assert [t.name for t in llm.seen_tools] == ["ler"]


async def test_agent_arun_mcp_allowed_tools_ainda_filtra_com_cache():
    # Regressão real: mcp_allowed_tools não podia ser ignorado em silêncio só
    # porque mcp_tools_cache também veio.
    class _ClientSemListTools:
        async def list_tools(self):
            raise AssertionError("não devia chamar list_tools com mcp_tools_cache=")

    from jangada_ai.tools import Tool
    cache = [
        Tool(name="ler", description="", parameters={"type": "object", "properties": {}}),
        Tool(name="apagar", description="", parameters={"type": "object", "properties": {}}),
    ]

    llm = FakeLLM(answer="pronto")
    await Agent(llm, role="X", mcp_client=_ClientSemListTools(),
               mcp_tools_cache=cache, mcp_allowed_tools=["ler"]).arun("vai")
    assert [t.name for t in llm.seen_tools] == ["ler"]


async def test_agent_arun_mcp_allowed_tools_filtra():
    class _MultiToolMCP:
        async def list_tools(self):
            from jangada_ai.mcp import mcp_tools  # noqa: F401 (garante import ok)
            return [type("T", (), {"name": "ler", "description": "", "inputSchema": {}})(),
                    type("T", (), {"name": "apagar", "description": "", "inputSchema": {}})()]

        async def call_tool(self, name, args):
            return type("R", (), {"content": [type("C", (), {"text": "ok"})()], "isError": False})()

    llm = FakeLLM(answer="pronto")
    await Agent(llm, role="X", mcp_client=_MultiToolMCP(), mcp_allowed_tools=["ler"]).arun("vai")
    assert [t.name for t in llm.seen_tools] == ["ler"]


async def test_agent_arun_aceita_history():
    from jangada_ai.message import Message

    llm = RecordingLLM("ok")
    anterior = [Message("user", "oi"), Message("assistant", "olá")]
    await Agent(llm, role="X").arun("continua", history=anterior)
    assert llm.last_history[0].content == "oi"
    assert "continua" in str(llm.last_history[-1].content)


# ----------------------------- streaming (5.4) -----------------------------

async def test_agent_astream_sem_tools():
    llm = FakeLLM(answer="oi mundo agora")
    tokens = [t async for t in Agent(llm, role="X").astream("vai")]
    assert "".join(tokens).strip() == "oi mundo agora"


async def test_agent_astream_resolve_tools_antes_de_streamar():
    chamada = []

    async def consulta(x: int) -> str:
        "Consulta async."
        chamada.append(x)
        return f"v={x}"

    llm = FakeLLM(answer="resposta final", tool=("consulta", {"x": 7}))
    agente = Agent(llm, role="X", tools=[consulta])
    tokens = [t async for t in agente.astream("vai")]

    assert chamada == [7]                                  # tool resolvida antes do stream
    assert "".join(tokens).strip() == "resposta final"


# ----------------------------- agent card (5.3) -----------------------------

def test_agent_card_expoe_skills():
    def buscar(termo: str) -> str:
        "Busca por um termo."
        return termo

    card = Agent(FakeLLM(), role="Sofia", goal="ajudar", tools=[buscar]).card(
        url="https://x/agents/sofia", version="2.0.0"
    )
    assert card["name"] == "Sofia" and "ajudar" in card["description"]
    assert card["version"] == "2.0.0" and card["url"] == "https://x/agents/sofia"
    assert card["capabilities"]["streaming"] is True
    assert card["skills"][0]["id"] == "buscar"
    # `parameters` não existe em AgentSkill (spec A2A): nomes dos params viram tags
    assert "parameters" not in card["skills"][0]
    assert card["skills"][0]["tags"] == ["termo"]
    assert card["protocolVersion"] and card["preferredTransport"] == "JSONRPC"


# --------------------- #6 steps (observabilidade por agente) ---------------------

def test_squad_steps_por_agente():
    squad = Squad([Agent(CostLLM(cost=0.001), role="A"),
                   Agent(CostLLM(cost=0.002), role="B")])
    res = squad.run("t")
    assert [s.role for s in res.steps] == ["A", "B"]
    assert res.steps[0].cost == pytest.approx(0.001)
    assert res.steps[1].cost == pytest.approx(0.002)
    assert all(s.dt >= 0 for s in res.steps)


# --------------------- #8 handoff: context="last" | "full" ---------------------

def test_squad_context_last_passa_so_o_anterior():
    a, b, c = RecordingLLM("saida-A"), RecordingLLM("saida-B"), RecordingLLM("saida-C")
    Squad([Agent(a, role="A"), Agent(b, role="B"), Agent(c, role="C")]).run("tarefa")
    msg = c.last_history[-1].content          # o que o 3º agente recebeu
    assert "saida-B" in msg and "saida-A" not in msg   # só a saída anterior


def test_squad_context_full_passa_transcript_acumulado():
    a, b, c = RecordingLLM("saida-A"), RecordingLLM("saida-B"), RecordingLLM("saida-C")
    Squad([Agent(a, role="A"), Agent(b, role="B"), Agent(c, role="C")],
          context="full").run("tarefa")
    msg = c.last_history[-1].content
    assert "saida-A" in msg and "saida-B" in msg       # transcript inteiro


def test_squad_context_invalido():
    with pytest.raises(ValueError):
        Squad([Agent(RecordingLLM(), role="A")], context="tudo")
