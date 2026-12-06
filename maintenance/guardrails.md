# Guardrails (`guardrails.py`)

`ScopeGuard` (blocklist + judge LLM) e `PIIGuard` (dados pessoais). Python puro,
sem SDK; nada aqui depende de shape de provider.

## PIIGuard: o que conferir ao mexer

- **CNPJ alfanumérico**: IN RFB 2.229/2024, emissão a partir de jul/2026. O
  regex aceita `[0-9A-Z]` nas 12 primeiras posições e o DV vem de
  `prebuilt/br/documentos.py::cnpj_valido`. Se a Receita mudar o algoritmo,
  ajuste lá (um lugar só).
- **Telefone**: formato brasileiro com DDD obrigatório (sem DDD casaria qualquer
  número de 8 dígitos). Ordem dos padrões importa: CNPJ e CPF antes de telefone.
- **Escopo do redact**: só `user` e `tool`. `assistant` fica intacto porque pode
  carregar blocos assinados em `metadata` (thinking da Anthropic, output items da
  OpenAI) que precisam voltar sem alteração.
- **Hook de reescrita**: `GuardResult.messages`/`.completion`. O `client` troca a
  lista da chamada no lugar (`messages[:] = ...`); essa lista é sempre montada
  por `_messages()`, então o histórico do usuário não é mutado.
- Referências de mercado (dez/2026): Langfuse AI Gateway guardrails com PII
  (https://langfuse.com/changelog/2026-11-27-ai-gateway-guardrails), OpenAI
  Guardrails (https://github.com/openai/guardrails).

Paridade: `jangada-js/src/guardrails.ts` (`PIIGuard`, mesmas regex e mensagens).
Testes: `tests/test_pii_guard.py` e `jangada-js/tests/pii-guard.test.ts`.
