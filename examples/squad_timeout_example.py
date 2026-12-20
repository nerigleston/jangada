"""Prazo do time inteiro no Squad (`run_timeout`).

Rode com uma chave real:  OPENAI_API_KEY=... python examples/squad_timeout_example.py
"""
from jangada_ai import LLM, Agent, Squad

llm = LLM("openai", "gpt-4o-mini")
pesquisador = Agent(llm, role="Pesquisador", goal="levantar fatos")
escritor = Agent(llm, role="Escritor", goal="escrever um texto claro")

# o time inteiro tem até 30 segundos; cada agente roda com o que sobrou
squad = Squad([pesquisador, escritor], run_timeout=30)
res = squad.run("Escreva um parágrafo sobre jangadas nordestinas.")

print("parou no prazo:", res.stopped_by_timeout)
for passo in res.steps:
    print(f"  {passo.role}: {passo.dt:.1f}s")
print(res.text)
