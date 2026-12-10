# Tools (function calling) — o que checar

**Código:** `tools.py`, tradução em `providers/*` (`message.py`: ToolCall/Part)

## Pesquisar periodicamente

- [ ] **Formato por provider** (request e response):
  - OpenAI/Groq: `tools`/`tool_calls`; results role `tool` + `tool_call_id`.
    https://platform.openai.com/docs/guides/function-calling
  - Anthropic: blocos `tool_use`/`tool_result`; results numa msg `user`.
    https://docs.claude.com/en/docs/build-with-claude/tool-use
  - Gemini: `function_declarations`/`function_call`; **`function_response` em
    `Content(role="user")`** — a API do Gemini NÃO tem role nativo pra tool
    result (nem `"tool"` nem `"function"`; só `user`/`model` existem). Bug real
    corrigido em 1.8.2: mandávamos `role="tool"` por engano.
    https://github.com/googleapis/python-genai (seção function calling)
- [ ] Gemini sem `id` de tool call → usamos o **nome como id**. Reconfirmar.
- [ ] `tool_choice`: valores aceitos (`auto`/`none`/`required`/nome).
- [ ] `parallel_tool_calls` (canônico desde 1.18.0): conferir se cada provider
  ainda tem o controle e onde ele mora.
  - OpenAI/Groq/Azure/OpenRouter/DeepSeek/OmniRoute: `parallel_tool_calls` no topo
    do `chat.completions.create` e do `responses.create`. Só vai com `tools`
    (a OpenAI responde 400 se vier sem tools).
  - Anthropic: `tool_choice.disable_parallel_tool_use` (em `auto`/`any`/`tool`;
    `ToolChoiceNone` não tem o campo).
    https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use
  - Mistral: `parallel_tool_calls` no `chat.complete`; o `CompletionArgs` da
    Conversations API não tem o campo (descartado com log debug).
  - Gemini, Bedrock Converse, Ollama: sem controle equivalente, descartado.
    Se algum ganhar, traduzir no adapter e tirar da lista de descarte.
- [ ] `Tool.strict` (desde 1.19.0): conferir onde o campo mora e o que o schema exige.
  - Anthropic: `strict` no `ToolParam`; exige `additionalProperties: false`, aceita
    opcionais fora de `required`.
    https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use
  - OpenAI/Azure/OpenRouter: `function.strict` (chat) e `strict` no `FunctionToolParam`
    (Responses); exige todas as propriedades em `required`. Na Responses o padrão
    da API é strict; só mandamos o campo quando `Tool.strict` não é `None`.
  - Mistral: `strict` no `Function` (chat e Conversations).
  - Groq, DeepSeek (só endpoint beta) e OmniRoute: `supports_tool_strict = False`.
    Gemini, Bedrock, Ollama: o campo não é lido. Se algum ganhar, ligar no adapter.
- [ ] `Tool.input_examples` (desde 1.20.0): conferir quem tem campo nativo.
  - Anthropic: `input_examples` no `ToolParam` (estável, sem beta); a API valida
    cada exemplo no schema (400 se inválido, exceto schemas com `pattern`).
    https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
  - Demais: sem campo nativo; `description_with_examples()` anexa os exemplos à
    descrição. Se OpenAI/Gemini/Mistral ganharem campo, trocar no adapter.

## Pontos sensíveis

- ⚠️ **role da function_response no Gemini = `user`** (NÃO `tool`, NÃO
  `function` — a API só aceita `user`/`model`; `role="tool"` estourava 400
  `INVALID_ARGUMENT` em modelos com validação estrita, ex. `gemini-3.8-flash`).
  Se quebrar multi-turn no Gemini, é o primeiro lugar a olhar.
- Schema de função: keyword-only (após `*`) NÃO entra no schema do modelo.
- ✅ **Gemini rejeita** `additionalProperties`/`$schema`/`title` no
  `FunctionDeclaration` (vêm de schema Pydantic) — `GeminiProvider._clean_schema`
  remove recursivamente. Se um schema Pydantic novo quebrar, olhar aqui.

## Como validar

`tests/test_tools.py` (schema + request + parse + round-trip nos 4 providers).
`tests/test_parallel_tool_calls.py` (tradução por provider, Agent, run_agent,
stream_complete), `tests/test_tool_strict.py` (strict por provider), `tests/test_tool_input_examples.py` (exemplos por provider) e `tests/test_sdk_contracts.py` (campo presente nos SDKs reais).

---
_Última verificação: 2026-07-09 (Context7 `/anthropics/anthropic-sdk-python`,
`/openai/openai-python`, `/googleapis/python-genai`, `/groq/groq-python`). Shapes
de tool calling nos 4 providers reconfirmados sem mudança. **Alterado nesta
passada (v1.3.0):** `_json_type` agora mapeia `Literal[...]` → `enum` no JSON
Schema (antes caía em `string` livre; os valores permitidos não chegavam ao
modelo). Cobre literais de string e int homogêneos —
`tests/test_tools.py::test_literal_vira_enum_no_schema`. Reverifique modelos,
endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._

_Correção 2026-09-16 (bug real reportado por usuário, gemini-3.8-flash): o role
da function_response do Gemini estava documentado (e implementado) como
`"tool"` — errado desde sempre, nunca existiu esse role na API do Gemini (só
`user`/`model`). Passava despercebido em modelos com validação de role frouxa e
só estourou 400 `INVALID_ARGUMENT` num modelo com validação estrita. Corrigido
em `_contents()` (`gemini.py`) para `role="user"` — v1.8.2. Teste de regressão:
`tests/test_tools.py::TestGeminiTools::test_tool_result_vira_role_user_nao_tool`._

_2026-12-08 (rotina de tendências, v1.18.0): `parallel_tool_calls=` canônico.
Conferido por introspecção nos SDKs instalados: `openai` (chat e responses),
`groq` e `mistralai` 3.11 (`chat.complete`/`stream`) aceitam `parallel_tool_calls`;
`anthropic` tem `disable_parallel_tool_use` em `ToolChoiceAuto/Any/ToolParam`.
Mesmo nome de parâmetro no port TS (`parallelToolCalls`)._

_2026-12-09 (rotina de tendências, v1.19.0): `Tool.strict` / `to_tool(spec, strict=True)`.
Conferido por introspecção: `anthropic` 2.18 `ToolParam.strict`, `openai` 3.66
`FunctionDefinition.strict` e `FunctionToolParam.strict`, `mistralai` `Function.strict`.
Groq não documenta `strict` em function tools (só em `response_format`), então fica de
fora. Port TS: `toTool(spec, { strict: true })` e `Tool.strict`._

_2026-12-10 (rotina de tendências, v1.20.0): `Tool.input_examples` / `to_tool(spec,
input_examples=[...])`. Conferido por introspecção: `anthropic` 2.19 `ToolParam.input_examples`
(tipo não-beta); doc "Define tools" marca o recurso como stable. OpenAI, Mistral e Gemini
não têm campo equivalente: exemplos vão na descrição. Port TS: `toTool(spec, { inputExamples })`._
