"""Regressões da auditoria 2026-09-17 (núcleo B2): agents, graph, flow, tools, detect."""
from __future__ import annotations

import asyncio
import struct
import types
import typing

import pytest
from pydantic import BaseModel

from jangada_ai import LLM, Agent, Flow, Graph, Squad, plan
from jangada_ai import tools as tools_mod
from jangada_ai.agents import RAGMemory, _slug
from jangada_ai.detect import detect_objects_full, image_size
from jangada_ai.message import Completion, Image, ToolCall
from jangada_ai.tools import coerce_args, to_tool


# ----------------------------- stubs -----------------------------

class ScriptLLM:
    """Devolve as respostas do roteiro, em ordem (Completion ou texto)."""

    def __init__(self, *script, cost=0.001):
        self.script, self.cost, self.calls, self.stream_calls = list(script), cost, 0, 0

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        c = item if isinstance(item, Completion) else Completion(text=item, model="m", provider="fake")
        c.cost = self.cost
        c.usage = {"input_tokens": 10, "output_tokens": 5}
        return c

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)

    async def astream(self, prompt, **kw):
        self.stream_calls += 1
        yield "direto"


def call(name, **args):
    return Completion(text="", model="m", provider="fake",
                      tool_calls=[ToolCall(id="c1", name=name, args=args)])


# ----------------------------- Squad hierárquico -----------------------------

async def test_squad_arun_delega_com_arun_e_soma_custo_dos_membros():
    usados = []

    class Membro(Agent):
        def run(self, *a, **k):
            usados.append("run")
            return super().run(*a, **k)

        async def arun(self, *a, **k):
            usados.append("arun")
            return await super().arun(*a, **k)

    membro = Membro(ScriptLLM("pesquisado"), role="Pesquisador")
    gerente = Agent(ScriptLLM(call("delegar_para_pesquisador", tarefa="x"), "final"), role="Gerente")
    res = await Squad([membro], manager=gerente).arun("t")
    assert usados == ["arun"]                      # não bloqueia o loop com run() sync
    assert res.text == "final"
    assert res.outputs == {"Pesquisador": "pesquisado", "Gerente": "final"}
    assert res.cost == pytest.approx(0.003)        # 2 do gerente + 1 do membro
    assert res.usage["input_tokens"] == 30
    assert [s.role for s in res.steps] == ["Pesquisador"]


def test_squad_run_sync_tambem_soma_membros():
    membro = Agent(ScriptLLM("ok", cost=None), role="Revisor")
    gerente = Agent(ScriptLLM(call("delegar_para_revisor", tarefa="x"), "fim"), role="Gerente")
    res = Squad([membro], manager=gerente).run("t")
    assert res.cost_complete is False              # membro sem preço -> custo parcial
    assert res.outputs["Revisor"] == "ok"


def test_manager_preserva_veto_de_tool_e_campos():
    vetadas = []

    def veto(c):
        vetadas.append(c.name)
        return False

    membro = Agent(ScriptLLM("nunca"), role="Executor")
    gerente = Agent(ScriptLLM(call("delegar_para_executor", tarefa="x"), "fim"),
                    role="Gerente", on_tool_call=veto, mcp_allowed_tools=["a"], max_iterations=3)
    squad = Squad([membro], manager=gerente)
    g = squad._manager_agent()
    assert g.on_tool_call is veto and g.mcp_allowed_tools == ["a"] and g.max_iterations == 3
    assert "delegar_para_executor" not in gerente._fns   # original intacto
    res = squad.run("t")
    assert vetadas == ["delegar_para_executor"] and "Executor" not in res.outputs


def test_slugs_de_delegacao_dedup_translit_e_limite():
    assert _slug("Revisão Técnica") == "revisao_tecnica"
    assert _slug("日本語") == "agente"
    agentes = [Agent(ScriptLLM("a"), role="Revisor"), Agent(ScriptLLM("b"), role="revisor!"),
               Agent(ScriptLLM("c"), role="日本語"), Agent(ScriptLLM("d"), role="x" * 200)]
    squad = Squad(agentes, manager=Agent(ScriptLLM("fim"), role="Gerente"))
    nomes = [f.__name__ for f in squad._delegation_tools()]
    assert nomes[:3] == ["delegar_para_revisor", "delegar_para_revisor_2", "delegar_para_agente"]
    assert len(set(nomes)) == 4 and all(len(n) <= 64 for n in nomes)


def test_outputs_sequencial_nao_sobrescreve_papel_repetido():
    res = Squad([Agent(ScriptLLM("um"), role="R"), Agent(ScriptLLM("dois"), role="R")]).run("t")
    assert res.outputs == {"R": "um", "R#2": "dois"}


# ----------------------------- astream -----------------------------

async def test_astream_com_tools_nao_gera_resposta_duas_vezes():
    def soma(a: int, b: int) -> int:
        "Soma."
        return a + b

    llm = ScriptLLM(call("soma", a=1, b=2), "o resultado é três")
    ag = Agent(llm, tools=[soma])
    texto = "".join([t async for t in ag.astream("quanto?", chunk_size=4)])
    assert texto == "o resultado é três"
    assert llm.calls == 2 and llm.stream_calls == 0   # sem 2ª geração, sem astream sem tools
    r = ag.last_stream_result
    assert r.cost == pytest.approx(0.002) and r.iterations == 2 and len(r.tool_trace) == 1
    assert r.stopped_by_limit is False


async def test_astream_sem_tools_faz_streaming_real():
    llm = ScriptLLM("x")
    ag = Agent(llm)
    assert "".join([t async for t in ag.astream("oi")]) == "direto"
    assert llm.calls == 0 and llm.stream_calls == 1
    assert ag.last_stream_result.text == "direto"


async def test_astream_sinaliza_limite():
    ag = Agent(ScriptLLM(call("f")), tools=[lambda: "x"], max_iterations=2)
    ag._tools[0].name = "f"
    ag._fns = {"f": lambda: "x"}
    with pytest.warns(UserWarning):
        _ = [t async for t in ag.astream("t")]
    assert ag.last_stream_result.stopped_by_limit is True


# ----------------------------- memória / plan -----------------------------

def test_ragmemory_loga_em_vez_de_engolir(caplog):
    class Quebrado:
        def search(self, *a, **k):
            raise RuntimeError("db fora")

        def add_texts(self, *a, **k):
            raise RuntimeError("db fora")

    mem = RAGMemory(Quebrado())
    with caplog.at_level("WARNING", logger="jangada_ai"):
        assert mem.recall("q") == ""
        mem.remember("t")
    assert caplog.text.count("db fora") == 2


def test_remember_nao_grava_quando_parou_no_limite():
    gravado = []

    class Mem:
        def recall(self, q):
            return ""

        def remember(self, t):
            gravado.append(t)

    c = call("f")
    c.text = "parcial"
    ag = Agent(ScriptLLM(c), tools=[lambda: "x"], memory=Mem(), max_iterations=1)
    with pytest.warns(UserWarning):
        assert ag.run("t").stopped_by_limit
    assert gravado == []


def test_plan_com_parsed_none_da_erro_claro():
    class L:
        def parse(self, *a, **k):
            return Completion(text="recusado", model="m", provider="fake")

    with pytest.raises(ValueError, match="plano estruturado"):
        plan(L(), "objetivo")


# ----------------------------- tools.py -----------------------------

def test_optional_pep604_e_union_varios_tipos():
    def f(a: int | None = None, b: typing.Union[int, str] = 1, c: typing.Optional[float] = None):
        "x"

    p = to_tool(f).parameters["properties"]
    assert p["a"] == {"type": "integer"} and p["c"] == {"type": "number"}
    assert p["b"] == {"anyOf": [{"type": "integer"}, {"type": "string"}]}


def test_union_type_do_python_310_a_313(monkeypatch):
    """Simula o 3.10–3.13, onde `int | None` tem origin `types.UnionType` (≠ typing.Union)."""
    class FakeUnionType:
        pass

    U = object()  # anotação-sentinela cujo origin é o "UnionType" simulado
    monkeypatch.setattr(tools_mod, "_UNION_ORIGINS", (typing.Union, FakeUnionType))
    monkeypatch.setattr(tools_mod, "get_origin",
                        lambda a: FakeUnionType if a is U else typing.get_origin(a))
    monkeypatch.setattr(tools_mod, "get_args",
                        lambda a: (int, type(None)) if a is U else typing.get_args(a))
    assert tools_mod._json_type(U) == {"type": "integer"}   # antes caía em "string"


def test_uniontype_reconhecido_nos_origins():
    assert types.UnionType in tools_mod._UNION_ORIGINS or typing.get_origin(int | None) is typing.Union
    assert typing.get_origin(int | None) in tools_mod._UNION_ORIGINS


class Endereco(BaseModel):
    rua: str
    numero: int = 0


class Pessoa(BaseModel):
    nome: str
    endereco: Endereco


def test_parametro_basemodel_vira_schema_e_e_validado_na_execucao():
    recebido = []

    def cadastrar(pessoa: Pessoa) -> str:
        "Cadastra."
        recebido.append(pessoa)
        return pessoa.nome

    node = to_tool(cadastrar).parameters["properties"]["pessoa"]
    assert node["type"] == "object" and "$defs" not in node and "title" not in node
    assert node["properties"]["endereco"]["properties"]["rua"]["type"] == "string"  # $ref inline
    args = coerce_args(cadastrar, {"pessoa": {"nome": "Ana", "endereco": {"rua": "A"}}})
    assert isinstance(args["pessoa"], Pessoa)
    ag = Agent(ScriptLLM(call("cadastrar", pessoa={"nome": "Ana", "endereco": {"rua": "A"}}), "ok"),
               tools=[cadastrar])
    assert ag.run("t").text == "ok" and isinstance(recebido[0], Pessoa)


def test_forward_ref_quebrada_nao_derruba():
    def f(x: "TipoQueNaoExiste", y: int):  # noqa: F821
        "doc"

    p = to_tool(f).parameters
    assert p["properties"] == {"x": {}, "y": {"type": "integer"}} and p["required"] == ["x", "y"]


# ----------------------------- graph / flow -----------------------------

async def test_graph_max_steps_corta_ciclo():
    llm = LLM("fake", "m")
    g = Graph(max_steps=5).node("a", llm, "p").route("a", lambda ctx: "a")
    with pytest.raises(RuntimeError, match="max_steps=5"):
        await g.arun("a")


async def test_graph_no_revisitado_nao_sobrescreve_completions():
    llm = LLM("fake", "m")
    visitas = {"n": 0}

    def router(ctx):
        visitas["n"] += 1
        return "a" if visitas["n"] < 3 else None

    res = await Graph().node("a", llm, "p").route("a", router).arun("a")
    assert list(res.completions) == ["a", "a#2", "a#3"] and res.path == ["a", "a", "a"]
    assert res.outputs == {"a": "ok"}


async def test_graph_raise_cancela_ramos_irmaos():
    cancelado = asyncio.Event()

    class Lento:
        async def acomplete(self, *a, **k):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelado.set()
                raise

    class Falha:
        async def acomplete(self, *a, **k):
            raise ValueError("boom")

    g = Graph().parallel("p", {"lento": (Lento(), "x"), "falha": (Falha(), "x")})
    with pytest.raises(ValueError, match="boom"):
        await asyncio.wait_for(g.arun("p"), timeout=5)
    assert cancelado.is_set()


def test_graph_erros_de_definicao_sao_claros():
    llm = LLM("fake", "m")
    g = Graph().parallel("p", {"x": (llm, "a")}, join="nao_existe")
    with pytest.raises(ValueError, match="bloco paralelo"):
        g.then("p", "x")
    with pytest.raises(ValueError, match="bloco paralelo"):
        g.route("p", lambda c: None)
    with pytest.raises(ValueError, match="join de 'p'"):
        g.run("p")
    with pytest.raises(ValueError, match="nó inicial"):
        g.run("zzz")


def test_nomes_reservados_graph_e_flow():
    llm = LLM("fake", "m")
    with pytest.raises(ValueError, match="reservado"):
        Graph().node("system", llm, "p")
    with pytest.raises(ValueError, match="reservado"):
        Graph().parallel("p", {"params": (llm, "x")})
    with pytest.raises(ValueError, match="reservado"):
        Graph().node("a", llm, "p").run("a", params="texto")
    with pytest.raises(ValueError, match="reservado"):
        Flow(llm).step("tools", "p")
    with pytest.raises(ValueError, match="reservado"):
        Flow(llm).step("a", "p").run(history="x")


async def test_flow_arun_e_nome_repetido():
    llm = LLM("fake", "m")
    flow = Flow(llm).step("a", "um").step("a", "dois {{a}}", output="b")
    res = await flow.arun(x=1)
    sync = flow.run(x=1)
    assert list(res.completions) == ["a", "a#2"] == list(sync.completions)
    assert res.outputs == sync.outputs == {"a": "ok", "b": "ok"}


# ----------------------------- detect -----------------------------

def _png(w=10, h=20):
    return b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", w, h)


def test_image_size_truncada_vira_valueerror():
    assert image_size(_png()) == (10, 20)
    for ruim in (_png()[:18], b"\xff\xd8\xff", b"GIF89a", b"BM", b"RIFF\x00\x00\x00\x00WEBPVP8 "):
        with pytest.raises(ValueError):
            image_size(ruim)


@pytest.mark.parametrize("dados,fmt", [
    (b"\x00\x00\x00\x18ftypheic" + b"\x00" * 16, "HEIC"),
    (b"II*\x00" + b"\x00" * 16, "TIFF"),
])
def test_formato_sem_leitor_falha_antes_da_chamada_paga(dados, fmt):
    class Conta:
        calls = 0

        def parse(self, *a, **k):
            Conta.calls += 1
            raise AssertionError("não deveria gastar a chamada")

    with pytest.raises(ValueError, match=fmt):
        detect_objects_full(Conta(), Image.from_bytes(dados, "image/png"))
    assert Conta.calls == 0
