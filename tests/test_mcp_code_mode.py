"""Code Mode do servidor MCP: meta-ferramentas search/get_schema/execute + sandbox
Monty. Sem rede/API; pula o que depende de `pydantic_monty`/`mcp` se ausentes."""
from __future__ import annotations

import os
import sys

import pytest
from pydantic import BaseModel

from jangada_ai import CodeMode
from jangada_ai.mcp_code_mode import _bm25, _plain, _render, as_code_mode
from jangada_ai.mcp_server import _collect, _executar
from jangada_ai.tools import to_tool


def somar(a: int, b: int) -> int:
    """Soma dois números inteiros."""
    return a + b


async def buscar_cliente(cliente_id: int) -> dict:
    """Busca os dados de um cliente pelo id."""
    return {"id": cliente_id, "nome": f"Cliente {cliente_id}", "vip": cliente_id % 2 == 0}


def listar_pedidos(cliente_id: int, status: str = "aberto") -> list:
    """Lista os pedidos de um cliente, filtrando pelo status."""
    return [{"pedido": i, "cliente": cliente_id, "valor": 10.0 * i, "status": status} for i in range(1, 4)]


def falha() -> str:
    """Sempre levanta erro."""
    raise ValueError("deu ruim na tool")


class Produto(BaseModel):
    nome: str
    preco: float


def produto(nome: str) -> Produto:
    """Devolve um produto (Pydantic)."""
    return Produto(nome=nome, preco=9.9)


TOOLS = [somar, buscar_cliente, listar_pedidos, falha, produto]


def _meta(**kw):
    pytest.importorskip("pydantic_monty")
    specs, funcs = _collect(TOOLS, None)
    return CodeMode(**kw).wrap(specs, funcs, _executar)


# --- helpers puros (sem monty) ---------------------------------------------

def test_as_code_mode():
    assert as_code_mode(False) is None
    assert as_code_mode(None) is None
    assert isinstance(as_code_mode(True), CodeMode)
    cm = CodeMode(search_limit=3)
    assert as_code_mode(cm) is cm
    with pytest.raises(TypeError):
        as_code_mode("sim")


def test_limits_mesclam_com_padrao():
    cm = CodeMode(limits={"max_memory": 1})
    assert cm.limits["max_memory"] == 1
    assert cm.limits["max_feed_duration_secs"] == 30


def test_bm25_rankeia_pelo_texto():
    docs = ["somar soma dois números", "buscar_cliente busca os dados de um cliente", "listar_pedidos pedidos"]
    scores = _bm25("cliente", docs)
    assert scores[1] > 0 and scores[0] == 0
    assert _bm25("pedidos", docs)[2] > 0           # nome com _ também casa


def test_render_niveis():
    spec = to_tool(listar_pedidos)
    assert _render(spec, "brief") == "- listar_pedidos: Lista os pedidos de um cliente, filtrando pelo status."
    det = _render(spec, "detailed")
    assert "`cliente_id`: integer (obrigatório)" in det
    assert "`status`: string" in det
    assert '"parameters"' in _render(spec, "full")


def test_plain_converte_tipos():
    from jangada_ai.message import Completion

    assert _plain(Completion(text="t", model="m", provider="p")) == "t"
    assert _plain(Produto(nome="x", preco=1.0)) == {"nome": "x", "preco": 1.0}
    assert _plain({"a": (1, 2)}) == {"a": [1, 2]}
    assert _plain(3) == 3


# --- meta-ferramentas (monty) -----------------------------------------------

def test_wrap_expoe_so_meta_tools():
    specs, funcs = _meta()
    assert [s.name for s in specs] == ["search", "get_schema", "execute"]
    assert set(funcs) == {"search", "get_schema", "execute"}
    assert "call_tool" in specs[2].description


def test_wrap_sem_discovery_poe_catalogo_no_execute():
    specs, _ = _meta(discovery=False)
    assert [s.name for s in specs] == ["execute"]
    assert "### listar_pedidos" in specs[0].description


async def test_sem_discovery_catalogo_do_execute_segue_o_filtro():
    """Sem search/get_schema, o catálogo no execute é a única descrição das tools:
    precisa respeitar o tool_filter e o tool_description de cada requisição."""
    pytest.importorskip("pydantic_monty")
    from contextvars import ContextVar

    from jangada_ai.mcp_code_mode import descricao_atual

    liberadas: ContextVar = ContextVar("liberadas", default=None)
    specs, funcs = _collect(TOOLS, None)
    meta, _ = CodeMode(discovery=False).wrap(
        specs, funcs, _executar, tool_filter=liberadas.get,
        tool_description=lambda nome, desc: f"{desc} [tenant]" if nome == "somar" else None)
    execute = meta[0]
    assert "### listar_pedidos" in execute.description  # fora de requisição: catálogo inteiro
    assert "### listar_pedidos" in descricao_atual(execute)
    assert "Soma dois números inteiros. [tenant]" in descricao_atual(execute)

    liberadas.set(["somar"])
    doc = descricao_atual(execute)
    assert "### somar" in doc
    assert "listar_pedidos" not in doc and "buscar_cliente" not in doc

    liberadas.set([])
    assert "### " not in descricao_atual(execute)


def test_descricao_atual_de_tool_comum():
    from jangada_ai.mcp_code_mode import descricao_atual

    t = to_tool(somar)
    assert descricao_atual(t) == t.description


async def test_search_e_get_schema():
    _, funcs = _meta(search_limit=2)
    out = await funcs["search"]("pedidos do cliente")
    assert "listar_pedidos" in out and out.startswith("2 de 5")
    assert "Nenhuma" in await funcs["search"]("xyzzy")
    sch = await funcs["get_schema"](["buscar_cliente", "nao_existe"])
    assert "`cliente_id`: integer (obrigatório)" in sch
    assert "nao_existe: ferramenta desconhecida" in sch


async def test_execute_encadeia_tools_sync_e_async():
    _, funcs = _meta()
    code = (
        "c = await call_tool('buscar_cliente', {'cliente_id': 2})\n"
        "peds = await call_tool('listar_pedidos', {'cliente_id': c['id']})\n"
        "print('pedidos:', len(peds))\n"
        "return {'nome': c['nome'], 'total': sum(p['valor'] for p in peds)}"
    )
    out = await funcs["execute"](code)
    assert "pedidos: 3" in out
    assert '"total": 60.0' in out and "Cliente 2" in out


async def test_execute_paralelo_e_pydantic():
    _, funcs = _meta()
    code = (
        "import asyncio\n"
        "r = await asyncio.gather(call_tool('somar', {'a': 1, 'b': 2}), call_tool('produto', {'nome': 'café'}))\n"
        "r"
    )
    out = await funcs["execute"](code)
    assert "3" in out and "café" in out


async def test_execute_erro_de_tool_capturavel_no_sandbox():
    _, funcs = _meta()
    code = "try:\n    await call_tool('falha')\nexcept ValueError as e:\n    msg = str(e)\nmsg"
    assert "deu ruim na tool" in await funcs["execute"](code)


async def test_execute_erros_viram_excecao_legivel():
    _, funcs = _meta(limits={"max_feed_duration_secs": 0.5})
    with pytest.raises(RuntimeError, match="ferramenta desconhecida"):
        await funcs["execute"]("await call_tool('nao_existe')")
    with pytest.raises(RuntimeError, match="ZeroDivisionError"):
        await funcs["execute"]("print('antes')\n1/0")
    with pytest.raises(RuntimeError, match="TimeoutError"):
        await funcs["execute"]("while True:\n    pass")
    with pytest.raises(RuntimeError, match="SyntaxError"):
        await funcs["execute"]("def f(:")


async def test_execute_sem_acesso_a_filesystem():
    _, funcs = _meta()
    with pytest.raises(RuntimeError, match="PermissionError"):
        await funcs["execute"]("import os\nos.listdir('/')")


async def test_execute_sem_retorno():
    _, funcs = _meta()
    assert "sem retorno" in await funcs["execute"]("x = 1")


async def test_tool_filter_esconde_e_bloqueia_no_sandbox():
    pytest.importorskip("pydantic_monty")
    from contextvars import ContextVar

    liberadas: ContextVar = ContextVar("liberadas", default=None)
    specs, funcs = _collect(TOOLS, None)
    _, funcs = CodeMode().wrap(specs, funcs, _executar, tool_filter=liberadas.get)
    assert "listar_pedidos" in await funcs["search"]("pedidos do cliente")

    liberadas.set(["somar", "buscar_cliente"])
    out = await funcs["search"]("pedidos do cliente")
    assert "listar_pedidos" not in out and "de 2" in out
    assert "listar_pedidos: ferramenta desconhecida" in await funcs["get_schema"](["listar_pedidos"])
    assert "3" in await funcs["execute"]("await call_tool('somar', {'a': 1, 'b': 2})")
    with pytest.raises(RuntimeError, match="ferramenta desconhecida"):
        await funcs["execute"]("await call_tool('listar_pedidos', {'cliente_id': 1})")


def test_build_mcp_server_com_code_mode():
    pytest.importorskip("mcp")
    pytest.importorskip("pydantic_monty")
    from jangada_ai import build_mcp_server

    assert build_mcp_server("t", tools=[somar], code_mode=True) is not None


def test_code_mode_sem_monty_levanta_importerror(monkeypatch):
    monkeypatch.setitem(sys.modules, "pydantic_monty", None)
    specs, funcs = _collect([somar], None)
    with pytest.raises(ImportError, match="code-mode"):
        CodeMode().wrap(specs, funcs, _executar)


# --- e2e: servidor real por stdio + MCPClient do jangada --------------------

SERVER = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "mcp_code_mode_example.py")


async def test_e2e_stdio_via_mcpclient():
    pytest.importorskip("mcp")
    pytest.importorskip("pydantic_monty")
    from jangada_ai import MCPClient

    async with MCPClient(command=sys.executable, args=[SERVER]) as client:
        nomes = {t.name for t in await client.list_tools()}
        assert nomes == {"search", "get_schema", "execute"}

        r = await client.call_tool("search", {"query": "pedidos"})
        assert "listar_pedidos" in r.content[0].text

        code = "p = await call_tool('listar_pedidos', {'cliente_id': 7})\nlen(p)"
        r = await client.call_tool("execute", {"code": code})
        assert r.content[0].text.strip() == "3"


async def test_tool_direct_avisa_que_fica_fora_do_execute():
    pytest.importorskip("pydantic_monty")
    specs, funcs = _collect([somar, buscar_cliente], None)
    nomes: list[str] | None = None
    _, meta = CodeMode(direct=["somar"]).wrap(specs, funcs, _executar, tool_filter=lambda: nomes)

    code = "try:\n    await call_tool('somar', {'a': 1, 'b': 2})\nexcept ValueError as e:\n    msg = str(e)\nmsg"
    out = await meta["execute"](code)
    assert "ferramenta direta" in out and "desconhecida" not in out
    assert "somar: ferramenta direta" in await meta["get_schema"](["somar"])

    # fora do filtro do usuário, continua "desconhecida" (não revela que existe)
    nomes = ["buscar_cliente"]
    assert "somar: ferramenta desconhecida" in await meta["get_schema"](["somar"])
    assert "desconhecida" in await meta["execute"](code)
