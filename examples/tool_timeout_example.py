"""Prazo por tool call no Agent (`tool_timeout`).

Rode com uma chave real:  OPENAI_API_KEY=... python examples/tool_timeout_example.py
"""
import time

from jangada_ai import LLM, Agent


def consultar_estoque(sku: str) -> str:
    "Consulta o estoque de um produto no ERP."
    time.sleep(30)  # simula um ERP pendurado
    return "12 unidades"


def prazo_de_entrega(cep: str) -> str:
    "Calcula o prazo de entrega para um CEP."
    return "3 dias úteis"


agente = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="Atendente",
    tools=[consultar_estoque, prazo_de_entrega],
    tool_timeout=5,  # segundos por tool call
)

res = agente.run("Tem o SKU A-100 em estoque? E qual o prazo para o CEP 50000-000?")
for passo in res.tool_trace:
    print(f"{passo['call'].name}: erro={passo['is_error']} -> {passo['result']}")
print(res.text)
