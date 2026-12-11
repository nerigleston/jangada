"""Agent Skills: SKILL.md, carregamento sob demanda e integração com o Agent."""
from __future__ import annotations

import pytest

from jangada_ai import Agent, Skill, load_skills, skill_tool, skills_prompt
from jangada_ai.message import Completion, ToolCall
from jangada_ai.skills import parse_frontmatter

SKILL_MD = """---
name: nota-fiscal
description: Confere notas fiscais brasileiras. Use quando o usuário mandar uma NF-e.
license: MIT
metadata:
  author: exemplo
  version: "1.0"
---
# Conferência de NF-e

1. Confira o CNPJ do emitente.
2. Veja [a tabela](references/cfop.md).
"""


def _cria_skill(base, nome="nota-fiscal", md=SKILL_MD):
    pasta = base / nome
    (pasta / "references").mkdir(parents=True)
    (pasta / "SKILL.md").write_text(md, encoding="utf-8")
    (pasta / "references" / "cfop.md").write_text("5102: venda", encoding="utf-8")
    return pasta


class ScriptLLM:
    """Pede `load_skill` na 1ª chamada; depois responde. Guarda o que viu."""

    def __init__(self, args):
        self.args = args
        self.calls = 0
        self.systems: list[str] = []
        self.histories: list = []

    def complete(self, prompt, *, system=None, history=None, tools=None, **kw):
        self.calls += 1
        self.systems.append(system)
        self.histories.append(list(history or []))
        self.tools = tools
        if self.calls == 1:
            return Completion(text="", model="m", provider="fake",
                              tool_calls=[ToolCall(id="c1", name="load_skill", args=self.args)])
        return Completion(text="feito", model="m", provider="fake")

    async def acomplete(self, *a, **k):
        return self.complete(*a, **k)


# ---------------- frontmatter ----------------

def test_frontmatter_campos_e_metadata():
    meta, corpo = parse_frontmatter(SKILL_MD)
    assert meta["name"] == "nota-fiscal"
    assert meta["license"] == "MIT"
    assert meta["metadata"] == {"author": "exemplo", "version": "1.0"}
    assert corpo.startswith("# Conferência de NF-e")


def test_frontmatter_blocos_dobrado_e_literal():
    meta, _ = parse_frontmatter(
        "---\nname: x\ndescription: >\n  linha um\n  linha dois\nnotas: |\n  a\n  b\n---\ncorpo"
    )
    assert meta["description"] == "linha um linha dois"
    assert meta["notas"] == "a\nb"


def test_frontmatter_sem_fechamento_levanta():
    with pytest.raises(ValueError, match="fechamento"):
        parse_frontmatter("---\nname: x\n")


def test_sem_frontmatter_devolve_texto():
    assert parse_frontmatter("só texto") == ({}, "só texto")


# ---------------- Skill ----------------

@pytest.mark.parametrize("nome", ["PDF", "-pdf", "pdf-", "pdf--x", "a" * 65, ""])
def test_nome_invalido(nome):
    with pytest.raises(ValueError, match="nome de skill"):
        Skill(name=nome, description="d")


def test_descricao_obrigatoria():
    with pytest.raises(ValueError, match="description"):
        Skill(name="ok", description="  ")


def test_from_dir_e_arquivos(tmp_path):
    s = Skill.from_dir(_cria_skill(tmp_path))
    assert s.license == "MIT" and s.metadata["author"] == "exemplo"
    assert s.list_files() == ["references/cfop.md"]
    assert s.read_file("references/cfop.md") == "5102: venda"
    assert s.read_file("./references/cfop.md") == "5102: venda"


def test_from_dir_nome_diferente_da_pasta(tmp_path):
    pasta = _cria_skill(tmp_path, nome="outra")
    with pytest.raises(ValueError, match="nome da pasta"):
        Skill.from_dir(pasta)


def test_read_file_bloqueia_fuga_da_pasta(tmp_path):
    (tmp_path / "segredo.txt").write_text("x")
    s = Skill.from_dir(_cria_skill(tmp_path))
    with pytest.raises(PermissionError):
        s.read_file("../segredo.txt")
    with pytest.raises(PermissionError):
        s.read_file(str(tmp_path / "segredo.txt"))
    with pytest.raises(FileNotFoundError):
        s.read_file("references/nao-existe.md")


def test_skill_em_memoria_com_files():
    s = Skill.from_markdown(SKILL_MD, files={"references/cfop.md": "tabela"})
    assert s.path is None
    assert s.list_files() == ["references/cfop.md"]
    assert s.read_file("references/cfop.md") == "tabela"


def test_load_skills_pasta_mae_e_repetida(tmp_path):
    _cria_skill(tmp_path)
    md2 = SKILL_MD.replace("nota-fiscal", "boleto")
    _cria_skill(tmp_path, nome="boleto", md=md2)
    nomes = [s.name for s in load_skills(tmp_path)]
    assert nomes == ["boleto", "nota-fiscal"]
    assert [s.name for s in load_skills(tmp_path / "boleto")] == ["boleto"]
    with pytest.raises(ValueError, match="repetida"):
        load_skills(tmp_path, tmp_path / "boleto")
    with pytest.raises(FileNotFoundError):
        load_skills(tmp_path / "nada")


def test_prompt_e_tool(tmp_path):
    skills = load_skills(_cria_skill(tmp_path))
    assert "- nota-fiscal: Confere notas fiscais" in skills_prompt(skills)
    assert skills_prompt([]) == ""
    load = skill_tool(skills)
    saida = load("nota-fiscal")
    assert "# Conferência de NF-e" in saida and "- references/cfop.md" in saida
    assert load("nota-fiscal", file="references/cfop.md") == "5102: venda"
    with pytest.raises(ValueError, match="desconhecida"):
        load("outra")


# ---------------- Agent ----------------

def test_agent_skills_sync(tmp_path):
    _cria_skill(tmp_path)
    llm = ScriptLLM({"name": "nota-fiscal"})
    ag = Agent(llm, role="Contador", skills=str(tmp_path))
    res = ag.run("confira esta NF-e")
    assert res.text == "feito"
    assert "Skills disponíveis:" in llm.systems[0]
    assert "nota-fiscal" in llm.systems[0]
    # instruções completas NÃO vão no system prompt (carregamento sob demanda)
    assert "Confira o CNPJ" not in llm.systems[0]
    assert any(t.name == "load_skill" for t in llm.tools)
    assert "Confira o CNPJ" in res.tool_trace[0]["result"]
    assert res.tool_trace[0]["is_error"] is False


async def test_agent_skills_async_arquivo(tmp_path):
    llm = ScriptLLM({"name": "nota-fiscal", "file": "references/cfop.md"})
    ag = Agent(llm, skills=[Skill.from_dir(_cria_skill(tmp_path))])
    res = await ag.arun("qual o CFOP de venda?")
    assert res.text == "feito"
    assert res.tool_trace[0]["result"] == "5102: venda"


def test_agent_skill_desconhecida_vira_erro_de_tool(tmp_path):
    llm = ScriptLLM({"name": "inexistente"})
    ag = Agent(llm, skills=[Skill.from_dir(_cria_skill(tmp_path))])
    res = ag.run("x")
    assert res.tool_trace[0]["is_error"] is True
    assert "desconhecida" in res.tool_trace[0]["result"]


def test_agent_sem_skills_nao_muda_prompt():
    llm = ScriptLLM({})
    ag = Agent(llm, role="Contador")
    assert ag.system_prompt() == "Você é Contador."
    assert ag.skills == []
