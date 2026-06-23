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

- ⚠️ **ORDEM das regras** (já causou bug): `register_price` PREPENDE, então o
  específico tem que ser registrado DEPOIS do genérico para ser checado antes.
  Ex.: `gpt-4o` antes de `gpt-4o-mini` (senão `gpt-4o` casa com `gpt-4o-mini`).
  Cobertura: `tests/test_pricing.py` testa as sobreposições — rode após mexer.
- `compute_cost()` é chamado após cada sucesso e seta `Completion.cost`. Se o
  modelo não está na tabela, o custo fica `None` (honesto) — não invente preço.
- **Embeddings** já estão na tabela (só input, output=0). **Áudio** é por minuto
  (não por token) — fica de fora do modelo atual.
- Conferir modelos novos sem entrada e **preços que mudaram** (ex.: Claude Opus
  caiu de 15/75 para 5/25 no 4.8).

## Regra

Sempre deixar claro no doc/README que **é estimativa, não billing**.

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
