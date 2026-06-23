# Providers e modelos — o que checar

**Código:** `jangada_ai/providers/*`, `client.py`, `profiles.py`
**Depende de:** SDKs `openai`, `anthropic`, `groq`, `google-genai`

## Pesquisar periodicamente

- [ ] **Nomes de modelo atuais** de cada provider (lançamentos e deprecations):
  - OpenAI: https://platform.openai.com/docs/models
  - Anthropic: https://docs.claude.com/en/docs/about-claude/models
  - Gemini: https://ai.google.dev/gemini-api/docs/models
  - Groq: https://console.groq.com/docs/models
- [ ] **Novos params de geração** comuns (e se algum vira canônico) — `COMMON_PARAMS` no `client.py`.
- [ ] **Versão mínima dos SDKs** no `pyproject.toml` (extras `anthropic/openai/groq/gemini`).
- [ ] Mudança de **default de modelo** recomendado nos exemplos/docs.

## Pontos sensíveis a versão

- Modelo novo com **contrato de params diferente** → NÃO espalhar `if`; criar
  regra em `profiles.py` (ver `profiles.md`).
- Anthropic exige `max_tokens`; Gemini usa `max_output_tokens`/`stop_sequences`;
  OpenAI/Groq não têm `top_k`; Anthropic não tem `seed`. Reconfirmar a cada major.

## Como validar

- `tests/test_adapters.py` (clientes nativos falsos) cobre tradução de params,
  mensagens e classify por provider. Rode após bump de SDK.
