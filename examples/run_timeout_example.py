"""Prazo da execução inteira do agente (`run_timeout`).

Rode com uma chave real:  OPENAI_API_KEY=... python examples/run_timeout_example.py
"""
import asyncio

from jangada_ai import LLM, Agent


async def consultar_pedido(numero: str) -> str:
    "Consulta o status de um pedido no ERP."
    await asyncio.sleep(1)
    return f"pedido {numero}: enviado"


async def rastrear_entrega(codigo: str) -> str:
    "Consulta a transportadora (simula um serviço muito lento)."
    await asyncio.sleep(60)
    return "saiu para entrega"


agente = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="Atendente",
    tools=[consultar_pedido, rastrear_entrega],
    run_timeout=15,  # a execução inteira tem até 15 segundos
)


async def main() -> None:
    res = await agente.arun("Onde está o pedido 123? Rastreie a entrega também.")
    print("parou no prazo:", res.stopped_by_timeout)
    for passo in res.tool_trace:
        print(f"  {passo['call'].name}: erro={passo['is_error']} -> {passo['result']}")
    print(res.text)


asyncio.run(main())
