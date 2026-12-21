"""Aprovação de tool com resposta: negar com motivo ou corrigir os argumentos.

Rode com uma chave real:  OPENAI_API_KEY=... python examples/tool_approval_example.py
"""
from jangada_ai import LLM, Agent, ToolApproved, ToolDenied


def transferir(valor: float, destino: str) -> str:
    """Transfere um valor (em reais) para a conta de destino."""
    return f"transferidos R$ {valor:.2f} para {destino}"


def aprovar(call):
    valor = float(call.args.get("valor", 0))
    if valor > 1000:
        return ToolDenied("transferências acima de R$ 1000 precisam ser feitas na agência")
    if valor > 100:
        # política da empresa: acima de R$ 100 vai só o limite
        return ToolApproved(override_args={**call.args, "valor": 100.0})
    return True


agente = Agent(LLM("openai", "gpt-4o-mini"), role="Assistente financeiro",
               tools=[transferir], on_tool_call=aprovar)
res = agente.run("Transfira 250 reais para a conta 123")
for passo in res.tool_trace:
    print("pedido:", passo["call"].args, "->", passo["result"])
print(res.text)
