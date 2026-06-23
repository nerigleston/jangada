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

## Como validar

`tests/test_tools.py` (schema + request + parse + round-trip nos 4 providers).
