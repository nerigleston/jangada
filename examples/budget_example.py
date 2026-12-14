"""Teto de gasto por dia com Budget: o LLM para de chamar o provider no teto.

A cada chamada, o custo (`Completion.cost`) entra na conta do dia (UTC). Quando o
gasto chega em `max_cost`, as próximas chamadas levantam `BudgetExceededError` sem
ir ao provider. À meia-noite UTC o gasto volta a zero.

Requer OPENAI_API_KEY.
"""
from jangada_ai import LLM, Budget
from jangada_ai.errors import BudgetExceededError

# teto bem baixo para o exemplo bater nele em poucas chamadas
orcamento = Budget(max_cost=0.0002, per="day")
llm = LLM("openai", "gpt-4o-mini", budget=orcamento)

for i in range(10):
    try:
        resp = llm.complete("Escreva um haicai sobre jangadas.")
        print(i, f"US$ {resp.cost:.6f}", resp.text.strip().replace("\n", " / "))
    except BudgetExceededError as e:
        print(i, "parou:", e)
        break

print(f"gasto hoje: US$ {orcamento.spent():.6f}; zera em {orcamento.resets_in():.0f}s")
