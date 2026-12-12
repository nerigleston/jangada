"""Eval de trajetória: o agente chamou as tools certas?

Precisa de OPENAI_API_KEY. Rode: python examples/eval_trajectory_example.py
"""
from jangada_ai import LLM, Agent
from jangada_ai.eval import Dataset, Evaluator, evaluate


def buscar_pedido(numero: str) -> str:
    "Busca o status de um pedido pelo número."
    return f"pedido {numero}: enviado em 10/12"


def calcular_frete(cep: str) -> str:
    "Calcula o frete para um CEP."
    return "R$ 20,00"


agente = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="atendente",
    goal="responder dúvidas sobre pedidos",
    tools=[buscar_pedido, calcular_frete],
)

ds = Dataset.from_records([
    {"inputs": {"q": "Cadê o pedido 42?"},
     "reference": [{"name": "buscar_pedido", "args": {"numero": "42"}}]},
    {"inputs": {"q": "Quanto custa o frete para 01000-000?"},
     "reference": ["calcular_frete"]},
])

res = evaluate(
    ds,
    target=lambda ex: agente.run(ex.inputs["q"]),
    evaluators=[
        Evaluator.trajectory("chamou_certo", mode="superset"),
        Evaluator.trajectory("sem_extras", mode="subset"),
    ],
    name="atendente-tools",
)
print(res.summary())
for run in res.runs:
    print(run["inputs"]["q"], run["scores"])
