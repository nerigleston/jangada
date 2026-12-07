"""Teto de custo (`max_cost`) no Agent e no Squad.

Rode com uma chave real:  OPENAI_API_KEY=... python examples/agents_budget_example.py
"""
from jangada_ai import LLM, Agent, Squad


def buscar(termo: str) -> str:
    "Busca um termo na base interna."
    return f"3 resultados para {termo}"


llm = LLM("openai", "gpt-4o-mini")

# um agente que para ao gastar ~US$ 0,01
agente = Agent(llm, role="Pesquisador", tools=[buscar], max_cost=0.01)
res = agente.run("Levante o que houver sobre jangadas nordestinas")
print("agente:", f"US$ {res.cost:.5f}", "parou no teto" if res.stopped_by_budget else res.text)

# um time com teto compartilhado
squad = Squad(
    [agente, Agent(llm, role="Escritor", goal="escrever um texto claro")],
    max_cost=0.02,
)
res = squad.run("Escreva um parágrafo sobre jangadas nordestinas.")
print("squad:", f"US$ {res.cost:.5f}", "stopped_by_budget =", res.stopped_by_budget)
print(res.text)
