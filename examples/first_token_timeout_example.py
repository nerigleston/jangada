"""Prazo para o primeiro token no stream: provider parado cai para o reserva.

Se o primeiro pedaço do stream não chegar em 3 segundos, a tentativa vira
APITimeoutError e a jangada passa para o fallback, antes de mostrar qualquer texto.

Requer OPENAI_API_KEY e ANTHROPIC_API_KEY.
"""
from jangada_ai import LLM
from jangada_ai.errors import APITimeoutError

llm = LLM(
    "openai", "gpt-4o-mini",
    max_retries=0,
    first_token_timeout=3,
    fallbacks=[LLM("anthropic", "claude-haiku-4-5-20251001")],
)

try:
    for pedaco in llm.stream("Explique em três frases o que é streaming de tokens."):
        print(pedaco, end="", flush=True)
    print()
except APITimeoutError as e:
    print("nenhum candidato respondeu a tempo:", e)
