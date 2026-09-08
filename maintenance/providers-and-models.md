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
- ⚠️ **Anthropic ≥1.0.0 removeu `temperature`/`top_p`/`top_k` da assinatura** de
  `messages.create()`/`.stream()`/`.parse()` (passá-los como kwarg = `TypeError`;
  a API ainda os aceita no corpo). O adapter os roteia por `extra_body` desde
  v1.8.2 — funciona também em `<1.0`. Ao subir o floor do SDK ou tocar
  `_kwargs`/`_translate` do `anthropic.py`, preserve esse roteamento.
  [anthropic-sdk-python MIGRATION.md v1.0.0]

## Como validar

- `tests/test_adapters.py` (clientes nativos falsos) cobre tradução de params,
  mensagens e classify por provider. Rode após bump de SDK.

---
_Última verificação: 2026-09-08 (WebSearch/WebFetch; **Context7 indisponível**
nesta sessão). Achado aplicado: Anthropic ≥1.0.0 dropou `temperature`/`top_p`/
`top_k` da assinatura de `messages.create()` → adapter passou a roteá-los por
`extra_body` (v1.8.2). Header beta MCP `mcp-client-2025-11-20`, `gemini-embedding-001`
e nomes de modelo em uso reconfirmados sem mudança. Reverifique modelos, preços,
endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._

_Verificação anterior: jun/2026 (busca web/context7)._
