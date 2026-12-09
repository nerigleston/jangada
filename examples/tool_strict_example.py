"""Strict tool use: argumentos da tool call sempre válidos no schema.

Rode com uma chave real:  ANTHROPIC_API_KEY=... python examples/tool_strict_example.py
"""
from jangada_ai import LLM, Agent, to_tool


def reservar(destino: str, passageiros: int) -> str:
    "Reserva um voo."
    return f"reserva confirmada: {passageiros} passageiro(s) para {destino}"


llm = LLM("anthropic", "claude-opus-4-8")
ferramenta = to_tool(reservar, strict=True)

# baixo nível: o args vem com `passageiros` inteiro, nunca "dois"
comp = llm.complete("Reserve um voo para Recife para duas pessoas.", tools=[ferramenta])
for call in comp.tool_calls:
    print(call.name, call.args)

# agente: mesma ferramenta, executada até a resposta final
res = Agent(llm, role="Agente de viagens", tools=[ferramenta]).run(
    "Reserve um voo para Recife para duas pessoas.")
print(res.text)
