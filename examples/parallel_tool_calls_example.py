"""Uma tool call por vez (`parallel_tool_calls=False`) no LLM e no Agent.

Rode com uma chave real:  OPENAI_API_KEY=... python examples/parallel_tool_calls_example.py
"""
from jangada_ai import LLM, Agent


def buscar_cliente(nome: str) -> str:
    "Retorna o id do cliente pelo nome."
    return "c-42"


def pedidos_do_cliente(cliente_id: str) -> str:
    "Lista os pedidos de um cliente pelo id."
    return f"{cliente_id}: pedido 1001 entregue"


llm = LLM("openai", "gpt-4o-mini")
pergunta = "Qual o status do último pedido da Maria?"

# baixo nível: o modelo pede no máximo uma tool call nesta resposta
comp = llm.complete(pergunta, tools=[buscar_cliente, pedidos_do_cliente],
                    parallel_tool_calls=False)
print("tool calls pedidas:", [c.name for c in comp.tool_calls])

# agente: uma tool por passo até a resposta final
agente = Agent(llm, role="Atendente", tools=[buscar_cliente, pedidos_do_cliente],
               parallel_tool_calls=False)
res = agente.run(pergunta)
print("passos:", res.iterations)
print(res.text)
