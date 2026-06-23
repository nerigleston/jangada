# Pricing — o que checar (A MAIS VOLÁTIL)

**Código:** `jangada_ai/pricing.py`
**Natureza:** preços aproximados por 1M de tokens — **muda com frequência**.

## Pesquisar periodicamente (toda vez que mexer aqui)

- [ ] Preço **input/output por 1M tokens** de cada modelo na tabela:
  - OpenAI: https://platform.openai.com/docs/pricing  (ou openai.com/api/pricing)
  - Anthropic: https://www.anthropic.com/pricing#api
  - Gemini: https://ai.google.dev/gemini-api/docs/pricing
  - Groq: https://groq.com/pricing
- [ ] **Modelos novos** sem entrada na tabela (cair em preço 0 / None silencioso).
- [ ] Preços diferenciados (cache, batch, contexto longo) — hoje a tabela é simples;
  decidir se vale modelar.

## Pontos sensíveis

- `compute_cost()` é chamado após cada sucesso e seta `Completion.cost`. Se o
  modelo não está na tabela, o custo fica impreciso — **logar/documentar**.
- Embeddings e áudio têm preço próprio (por token / por minuto) — conferir se
  entram aqui ou ficam de fora.

## Regra

Sempre deixar claro no doc/README que **é estimativa, não billing**.
