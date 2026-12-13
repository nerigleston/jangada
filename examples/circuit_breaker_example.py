"""Circuit breaker no fallback: pula por um tempo o candidato que falhou seguidas vezes.

Depois de 3 falhas seguidas do primário (contadas depois dos retries), as próximas
chamadas vão direto para o reserva durante 30 segundos. Depois disso, uma chamada
testa o primário de novo.

Requer OPENAI_API_KEY e ANTHROPIC_API_KEY.
"""
from jangada_ai import LLM, CircuitBreaker
from jangada_ai.errors import CircuitOpenError

breaker = CircuitBreaker(failures=3, cooldown=30)

llm = LLM(
    "openai", "gpt-4o-mini",
    circuit_breaker=breaker,
    fallbacks=[LLM("anthropic", "claude-haiku-4-5-20251001")],
)

for i in range(5):
    try:
        resp = llm.complete("Diga um número de 1 a 10.")
        print(i, resp.provider, resp.text.strip())
    except CircuitOpenError as e:
        print(i, "nenhum candidato disponível:", e)

print("estado do primário:", breaker.state("openai:gpt-4o-mini"))
