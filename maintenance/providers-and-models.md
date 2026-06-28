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
  - ⚠️ A **Responses API** (`client.responses.create`, usada no MCP) só existe em
    versões mais novas do `openai`. Pinamos `>=1.66` como floor — **CONFIRMAR o
    número exato** em https://github.com/openai/openai-python/releases (não verifiquei).
- [ ] Mudança de **default de modelo** recomendado nos exemplos/docs.

## Pontos sensíveis a versão

- Modelo novo com **contrato de params diferente** → NÃO espalhar `if`; criar
  regra em `profiles.py` (ver `profiles.md`).
- Anthropic exige `max_tokens`; Gemini usa `max_output_tokens`/`stop_sequences`;
  OpenAI/Groq não têm `top_k`; Anthropic não tem `seed`. Reconfirmar a cada major.
- ⚠️ **Lag do `ChatModel` Literal do SDK OpenAI** (verif. 2026-06-28): a API aceita
  `gpt-5.5`/`gpt-5.5-pro` (GA), mas o tipo `Literal` do `openai-python` ainda não os
  lista — validar modelo pelo Literal do SDK rejeitaria strings GA válidas. A jangada
  passa o nome do modelo como string crua, então não é afetada; só não confie no Literal.

## Como validar

- `tests/test_adapters.py` (clientes nativos falsos) cobre tradução de params,
  mensagens e classify por provider. Rode após bump de SDK.

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
