# Structured output — o que checar

**Código:** `parse`/`aparse` em cada adapter (`providers/*`)

## Pesquisar periodicamente

- [ ] **OpenAI**: helper `chat.completions.parse(response_format=Modelo)` ainda é
  o caminho? (vs. `response_format` json_schema). https://platform.openai.com/docs/guides/structured-outputs
- [ ] **Groq**: `response_format={"type":"json_schema",...}` — formato e suporte.
  https://console.groq.com/docs/structured-outputs
- [ ] **Gemini**: `config.response_schema=Modelo` + `response_mime_type` → `resp.parsed`.
  https://ai.google.dev/gemini-api/docs/structured-output
- [ ] **Anthropic**: não tem `response_format`; usamos **tool-forcing**
  (`tool_choice` fixo) → validar `tool_use.input`. Conferir se lançaram modo nativo.

## Pontos sensíveis

- Pydantic v2 (`model_json_schema`, `model_validate`).
- OpenAI exige **objeto** no root do schema (não array) — ver `tools.py`/detect.

## Como validar

`tests/test_adapters.py` (parse por provider) e `tests/test_structured*`.

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
