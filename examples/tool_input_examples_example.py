"""Exemplos de entrada por ferramenta: mostram ao modelo como chamar a tool.

Rode com uma chave real:  ANTHROPIC_API_KEY=... python examples/tool_input_examples_example.py
"""
from jangada_ai import LLM, Agent, to_tool


def agendar(paciente: str, data: str, turno: str = "manha") -> str:
    "Agenda uma consulta. `data` no formato AAAA-MM-DD."
    return f"consulta de {paciente} em {data} ({turno})"


ferramenta = to_tool(agendar, input_examples=[
    {"paciente": "Ana Souza", "data": "2026-12-15"},
    {"paciente": "João Lima", "data": "2027-01-08", "turno": "tarde"},
])

llm = LLM("anthropic", "claude-opus-4-8")

# baixo nível: a data sai no formato dos exemplos
comp = llm.complete("Marque a Maria Alves para dia 20 de dezembro à tarde.", tools=[ferramenta])
for call in comp.tool_calls:
    print(call.name, call.args)

# agente: mesma ferramenta, executada até a resposta final
res = Agent(llm, role="Recepção da clínica", tools=[ferramenta]).run(
    "Marque a Maria Alves para dia 20 de dezembro à tarde.")
print(res.text)
