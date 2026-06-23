"""Agentes e times (B3): Agent, Squad (sequencial/hierárquico), RAGMemory, plan."""
from __future__ import annotations

from jangada_ai import Agent, RAGMemory, Squad, plan
from jangada_ai.message import Completion, Message, ToolCall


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
