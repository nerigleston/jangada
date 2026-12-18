"""Prazo próprio por tool (`to_tool(fn, timeout=...)`), que vence o `tool_timeout`.

Rode com uma chave real:  OPENAI_API_KEY=... python examples/tool_timeout_por_tool_example.py
"""
import time

from jangada_ai import LLM, Agent
from jangada_ai.tools import to_tool


def consultar_estoque(sku: str) -> str:
    "Consulta o estoque de um produto no ERP."
    time.sleep(30)  # simula um ERP pendurado
    return "12 unidades"


def gerar_relatorio(mes: str) -> str:
    "Gera o relatório de vendas do mês (leva alguns segundos)."
    time.sleep(8)
    return f"relatório de {mes}: 1.240 pedidos"


agente = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="Atendente",
    tools=[
        consultar_estoque,                     # usa o tool_timeout (5s)
        to_tool(gerar_relatorio, timeout=60),  # prazo próprio: 60s
    ],
    tool_timeout=5,
)

res = agente.run("Tem o SKU A-100 em estoque? E gere o relatório de novembro.")
for passo in res.tool_trace:
    print(f"{passo['call'].name}: erro={passo['is_error']} -> {passo['result']}")
print(res.text)
