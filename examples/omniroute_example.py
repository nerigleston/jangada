"""OmniRoute / JangadaRouter: gateway self-hosted que fala chat.completions.

Config por env (as duas são opcionais no router local):
    OMNIROUTE_BASE_URL=http://localhost:20128/v1
    OMNIROUTE_API_KEY=sk-...   # API key criada no painel do router

Instale: pip install "jangada-ai[openai]"
"""
from pydantic import BaseModel

from jangada_ai import LLM

# O model é um id do catálogo do router: provider/modelo, alias ou combo.
llm = LLM("omniroute", "openai/gpt-5.5")

print(llm.complete("Explique {{tema}} em 1 frase.", tema="um gateway de LLM").text)


class Pessoa(BaseModel):
    nome: str
    idade: int


# json_schema com fallback para JSON Object mode, conforme o modelo de destino.
p = llm.parse("Extraia: Ana, 28 anos.", Pessoa).parsed
print(p.nome, p.idade)

# Streaming
for pedaco in llm.stream("Conte até 5."):
    print(pedaco, end="", flush=True)
print()

# Se o próprio router cair, a jangada tenta um provider direto.
seguro = LLM("omniroute", "combo-padrao", fallbacks=[LLM("openai", "gpt-5.5")])
print(seguro.complete("Oi!").text)
