# Tools (function calling) — o que checar

**Código:** `tools.py`, tradução em `providers/*` (`message.py`: ToolCall/Part)

## Pesquisar periodicamente

- [ ] **Formato por provider** (request e response):
  - OpenAI/Groq: `tools`/`tool_calls`; results role `tool` + `tool_call_id`.
    https://platform.openai.com/docs/guides/function-calling
  - Anthropic: blocos `tool_use`/`tool_result`; results numa msg `user`.
    https://docs.claude.com/en/docs/build-with-claude/tool-use
  - Gemini: `function_declarations`/`function_call`; **`function_response` em
    `Content(role="tool")`** (convenção ATUAL do google-genai — NÃO `role="function"`).
    https://github.com/googleapis/python-genai (seção function calling)
- [ ] Gemini sem `id` de tool call → usamos o **nome como id**. Reconfirmar.
- [ ] `tool_choice`: valores aceitos (`auto`/`none`/`required`/nome).

## Pontos sensíveis

- ⚠️ **role da function_response no Gemini = `tool`** (mudou de `function`).
  Se quebrar multi-turn no Gemini, é o primeiro lugar a olhar.
- Schema de função: keyword-only (após `*`) NÃO entra no schema do modelo.
- ✅ **Gemini rejeita** `additionalProperties`/`$schema`/`title` no
  `FunctionDeclaration` (vêm de schema Pydantic) — `GeminiProvider._clean_schema`
  remove recursivamente. Se um schema Pydantic novo quebrar, olhar aqui.

## Como validar

`tests/test_tools.py` (schema + request + parse + round-trip nos 4 providers).

---
_Última verificação: 2026-07-09 (Context7 `/anthropics/anthropic-sdk-python`,
`/openai/openai-python`, `/googleapis/python-genai`, `/groq/groq-python`). Shapes
de tool calling nos 4 providers reconfirmados sem mudança. **Alterado nesta
passada (v1.3.0):** `_json_type` agora mapeia `Literal[...]` → `enum` no JSON
Schema (antes caía em `string` livre; os valores permitidos não chegavam ao
modelo). Cobre literais de string e int homogêneos —
`tests/test_tools.py::test_literal_vira_enum_no_schema`. Reverifique modelos,
endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
