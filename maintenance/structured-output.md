# Structured output — o que checar

**Código:** `parse`/`aparse` em cada adapter (`providers/*`)

## Pesquisar periodicamente

- [ ] **OpenAI**: helper `chat.completions.parse(response_format=Modelo)` ainda é
  o caminho? (vs. `response_format` json_schema). https://platform.openai.com/docs/guides/structured-outputs
- [ ] **Groq**: `response_format={"type":"json_schema",...}` — formato e suporte.
  https://console.groq.com/docs/structured-outputs
- [ ] **Gemini**: `config.response_schema=Modelo` + `response_mime_type` → `resp.parsed`.
  https://ai.google.dev/gemini-api/docs/structured-output
- [ ] **Anthropic**: usamos **tool-forcing** (`tool_choice` fixo) → validar
  `tool_use.input`. ⚠️ **NOVO (verificado 2026-06-28 via Context7
  `/anthropics/anthropic-sdk-python`)**: a Anthropic lançou structured output
  **nativo** — `client.beta.messages.parse(output_format=...)` → `ParsedMessage`
  com `.parsed_output` validado. Ainda em `beta`. **Oportunidade** (não aplicada):
  migrar `anthropic.py` para `messages.parse(output_format=)` mantendo o
  tool-forcing como fallback para modelos sem suporte. Avaliar estabilidade do beta
  antes de trocar o caminho-padrão.

## Pontos sensíveis

- Pydantic v2 (`model_json_schema`, `model_validate`).
- OpenAI exige **objeto** no root do schema (não array) — ver `tools.py`/detect.
- **Truncamento por max_tokens**: `parse`/`aparse` chamam `Provider._check_truncation`
  (base.py) ANTES de validar — se `finish_reason == "length"` levanta
  `TruncatedError` com mensagem clara, em vez do `ValidationError` confuso sobre
  JSON cortado. Cada adapter normaliza o `finish_reason` no `_completion`: OpenAI/Groq
  `"length"` direto; Anthropic `stop_reason="max_tokens"`→`"length"`; Gemini
  `candidates[0].finish_reason` enum `MAX_TOKENS`→`"length"`. Reconfirme esses nomes
  a cada versão de SDK. `TruncatedError` fica FORA de TRANSIENT/DEFAULT_FAILOVER
  (retry/failover com o mesmo max_tokens não ajuda).

## Como validar

`tests/test_adapters.py` (parse por provider), `tests/test_structured*` e
`tests/test_truncation.py` (normalização de finish_reason + TruncatedError).

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
