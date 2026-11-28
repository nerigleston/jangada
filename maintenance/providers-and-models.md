# Providers e modelos — o que checar

**Código:** `jangada_ai/providers/*`, `client.py`, `profiles.py`
**Depende de:** SDKs `openai`, `anthropic`, `groq`, `google-genai`

## Pesquisar periodicamente

- [ ] **Nomes de modelo atuais** de cada provider (lançamentos e deprecations):
  - OpenAI: https://platform.openai.com/docs/models
  - Anthropic: https://docs.claude.com/en/docs/about-claude/models
  - Gemini: https://ai.google.dev/gemini-api/docs/models
  - Groq: https://console.groq.com/docs/models
  - DeepSeek: https://api-docs.deepseek.com/quick_start/pricing (modelos +
    preço na mesma página). Confirmado em ago/2026: `deepseek-v4-flash`,
    `deepseek-v4-pro`, `deepseek-v4-flash-vision-exp` (experimental). Preço tem
    variação por horário (pico/fora de pico, UTC) e cache hit/miss — a tabela
    embutida (`prices.json`) usa um valor único aproximado, não modela isso.
  - OmniRoute (`omniroute`, gateway self-hosted; fork JangadaRouter em
    `lib-ai/jangada-router`): não tem catálogo próprio, repassa para os providers
    do painel. Checar em `docs/reference/API_REFERENCE.md` do repo do router: porta
    padrão (hoje `20128`), endpoints `/v1/chat/completions`, `/v1/embeddings`,
    `/v1/audio/transcriptions`, suporte a `stream_options.include_usage` (chunk final
    com `choices: []`) e a regra de `REQUIRE_API_KEY=false` ignorar chave inválida
    (a jangada manda um marcador quando não há `OMNIROUTE_API_KEY`).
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

## Como validar

- `tests/test_adapters.py` (clientes nativos falsos) cobre tradução de params,
  mensagens e classify por provider. Rode após bump de SDK.

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
