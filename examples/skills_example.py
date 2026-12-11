"""Agent Skills: o agente carrega instruções de um SKILL.md só quando precisa.

Rode com uma chave real:  OPENAI_API_KEY=... python examples/skills_example.py
"""
import tempfile
from pathlib import Path

from jangada_ai import LLM, Agent

# cria uma skill de exemplo numa pasta temporária
base = Path(tempfile.mkdtemp()) / "skills"
pasta = base / "nota-fiscal"
(pasta / "references").mkdir(parents=True)
(pasta / "SKILL.md").write_text(
    """---
name: nota-fiscal
description: Confere notas fiscais eletrônicas (NF-e). Use quando o usuário mandar uma NF-e ou perguntar sobre CFOP.
---
# Conferência de NF-e

1. Confira se o CNPJ do emitente tem 14 dígitos.
2. Confira o CFOP de cada item em references/cfop.md.
3. Responda com uma lista de pendências, ou "NF-e sem pendências".
""",
    encoding="utf-8",
)
(pasta / "references" / "cfop.md").write_text(
    "5102: venda de mercadoria dentro do estado\n6102: venda para outro estado\n",
    encoding="utf-8",
)

agente = Agent(LLM("openai", "gpt-4o-mini"), role="Assistente fiscal", skills=base)
res = agente.run("Confira esta NF-e: emitente 12.345.678/0001-90, item com CFOP 5102.")
print(res.text)
for passo in res.tool_trace:
    print("->", passo["call"].name, passo["call"].args)
