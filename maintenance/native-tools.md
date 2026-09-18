# Tools nativas (server-side) — o que checar

**Código:** `native_tools.py` (API canônica), `providers/base.py`
(`check_native_tools`, `native_tool_kinds`, `native_tool_passthrough`,
`native_tools_with_parse`), tradução em `providers/gemini.py` (`_native_tool`,
`_native_outputs`), `providers/anthropic.py` (`_native_tool`, `_native_outputs`,
pause_turn), `providers/openai_compat.py` (`_responses_native_tool`,
`_responses_native_outputs`, `_chat_native_tool`), `message.py` (`Citation`,
`ServerToolCall`, `Message.metadata`).

## Pesquisar periodicamente

- [ ] **Gemini** — https://ai.google.dev/gemini-api/docs/tools e subpáginas
  (google-search, url-context, code-execution, file-search, maps-grounding,
  computer-use, function-calling → "combinar built-in + function calling").
  - Campos de `types.Tool` no SDK (`python -c "from google.genai import types;
    print(list(types.Tool.model_fields))"`) — surgiram `exa_ai_search`,
    `parallel_ai_search`, `enterprise_web_search`: avaliar kind canônico.
  - `ToolConfig.include_server_side_tool_invocations` (só Gemini API, não Vertex).
    Se o Vertex passar a aceitar, liberar `VertexProvider._supports_server_side_invocations`.
  - Parts `tool_call`/`tool_response`/`executable_code`/`code_execution_result`
    + `thought_signature` precisam voltar no histórico (guardamos em
    `metadata["gemini_parts"]`).
  - `segment.start_index/end_index` em BYTES (convertidos p/ caracteres).
  - Cobrança: Search no Gemini 3 é **por query** (`web_search_queries`) →
    `usage["server_tool_requests"]["web_search"]`; `tool_use_prompt_token_count`
    somado ao input.
  - Interactions API / agentes (Deep Research, Antigravity) — caminho à parte.
- [ ] **Anthropic** — docs de server tools (web search, web fetch, code execution)
  - Versões: defaults `web_search_20250305`, `web_fetch_20250910`,
    `code_execution_20250825` (não exigem programmatic tool calling). As
    `…_20260209+` mudam o default de `allowed_callers` → 400 em modelo sem PTC.
    Reavaliar os defaults em `_NATIVE_VERSIONS`.
  - Blocos `server_tool_use`/`*_tool_result`/`citations` (com `encrypted_*`)
    voltam intactos (`metadata["anthropic_content"]`).
  - `stop_reason="pause_turn"`: continuamos até 5× (`_MAX_PAUSE`).
  - `container` do code execution (reuso automático pelo histórico).
  - Preço: web search US$10/1000 buscas (`usage.server_tool_use`).
  - computer use: hoje NÃO é canônico na Anthropic (toolset GA
    `computer_toolset_20260801` é client-side) — usar `native_tool`.
- [ ] **OpenAI/Azure** — Responses API built-in tools
  (https://platform.openai.com/docs/guides/tools): `web_search` (filters,
  user_location, search_context_size), `file_search`, `code_interpreter`,
  `image_generation`, `computer`. Tools nativas SÓ na Responses API (chat.completions
  não tem). Conferir se `filters.blocked_domains` apareceu no SDK (hoje recusamos).
  Output items reenviados como input (`metadata["openai_output"]`).
- [ ] **Groq** — https://console.groq.com/docs/compound , /compound/built-in-tools ,
  /web-search , /browser-search , /code-execution (código: `GroqProvider`).
  - `groq/compound*`: tools embutidas via `compound_custom.tools.enabled_tools`
    (`web_search`, `visit_website`, `code_interpreter`, `wolfram_alpha`,
    `browser_automation`) + `search_settings` (`include_domains`/`exclude_domains`/
    `country`). Compound NÃO aceita function tools do usuário. Header
    `Groq-Model-Version` muda o conjunto de tools (visit_website só em versões novas).
  - gpt-oss: `{"type":"browser_search"}` (20b/120b/safeguard-20b; não combina com
    structured output) e `{"type":"code_interpreter"}` (20b/120b). Conferir a lista
    em `_OSS_BROWSER`/`_OSS_CODE`.
  - Saída: `message.executed_tools[]` (`type`, `arguments`, `output`,
    `search_results.results[]{title,url,content,score}`, `code_results`,
    `browser_results`) e `message.reasoning`. Os valores de `executed_tools[].type`
    NÃO são documentados — `_canon_executed` usa heurística por substring.
  - Preço das tools (Basic/Advanced Search, Visit Website, Code Execution/h): a
    página oficial não expôs valores legíveis; NÃO está em `tool_fees`.
- [ ] **OpenRouter** — https://openrouter.ai/docs/guides/features/plugins/web-search
  - `web_search()` → `plugins=[{"id":"web", max_results, engine, search_prompt,
    mode, include_domains, exclude_domains}]` no `extra_body`. Alternativas não
    implementadas: sufixo `:online`, server tool `openrouter:web_search`.
  - Citações: annotations `url_citation` (parse genérico em `_chat_native_outputs`).
  - Preço por engine (Exa US$0,007/req, Parallel 0,001–0,005, Perplexity 0,005) +
    extra por resultado: não modelado em `tool_fees` (varia por engine/resultado).
- [ ] **DeepSeek** — https://api-docs.deepseek.com/guides/responses_api : só
  `function` é suportado; `web_search`/`file_search`/`code_interpreter`/`mcp` são
  IGNORADOS. Por isso nem passthrough (`native_tool_passthrough = False`).
- [ ] **Mistral** — https://docs.mistral.ai/agents/connectors/websearch/ e
  Conversations API (`client.beta.conversations.start/append`, `*_async`).
  - Conectores NÃO funcionam no Chat Completions → com NativeTool a chamada vai
    por `beta.conversations.start` (`_conv_complete`). Mapa: `web_search`
    (`premium=True` → `web_search_premium`), `code_interpreter`,
    `image_generation`, `document_library` (`library_ids`).
  - Histórico → entries (`message.input`, `function.call`, `function.result`);
    `store=False` por padrão (histórico reenviado). Com `params={"store": True}` o
    id vai em `metadata["mistral_conversation_id"]` e o turno seguinte usa `append`.
  - Saída: `tool.execution` → ServerToolCall; chunks `tool_reference` → Citation;
    `tool_file` → ServerToolCall(output=file); `usage.connectors` (contagem oficial).
  - Preço (mistral.ai/pricing/api): web search US$30/1k, code execution 30/1k,
    image generation 100/1k imagens, document library US$0,01/chamada; "Premium
    news" US$50/1k — o mapeamento para `web_search_premium` não é explícito, então
    NÃO está em `tool_fees`.
- [ ] **Bedrock (Amazon Nova)** — Nova user guide "Web Grounding" (v1 e Nova 2) e
  "Code library → Built-in tool: Code Interpreter".
  - `{"systemTool":{"name":"nova_grounding"}}` (Nova Premier e Nova 2) e
    `nova_code_interpreter` (Nova 2) — `_SYSTEM_TOOLS` em `bedrock.py`. Só perfis
    `us.*`; IAM `bedrock:InvokeTool`. As server tools da Anthropic NÃO existem no Bedrock.
  - `citationsContent`: dois shapes na doc (bloco com `content`+`citations` e lista
    direta) — ambos tratados. `toolUse` com nome de system tool vira ServerToolCall.
  - Preço do grounding: "custo adicional" sem valor legível na página → sem `tool_fees`.
- [ ] **Ollama** — https://docs.ollama.com/capabilities/web-search
  - Não há execução server-side: `web_search()`/`web_fetch()` viram function tools
    executadas pelo adapter (`_web_loop`, máx. `_WEB_MAX_ROUNDS` rodadas) via
    `client.web_search/web_fetch` (Ollama Cloud, exige OLLAMA_API_KEY). Turnos de
    busca voltam no histórico por `metadata["ollama_web_turns"]`.

## Custo (tool_fees)

- `prices.json` → `tool_fees: [{tool, usd_per_1k, model?, provider?, unit?}]`;
  `unit="prompt"` cobra 1x por resposta (grounding do Gemini 2.5). `compute_cost`
  soma pela contagem em `usage["server_tool_requests"]`. Espelhar no
  `lp/public/prices.json` (idêntico). Versões antigas da lib ignoram a chave.
- Cotas grátis (Gemini: 5.000/mês no 3.x, 1.500 RPD no 2.5) NÃO são descontadas.
- Google Maps: há regra de preço, mas o adapter do Gemini ainda não conta queries
  de Maps em `server_tool_requests` (só `web_search_queries`).
- Code interpreter da OpenAI é cobrado por sessão de container (20 min) — não é
  por chamada, então não entra em `tool_fees`.

## Pontos sensíveis

- Opção que RESTRINGE e o provider não tem (ex.: `allowed_domains` no Gemini,
  `blocked_domains` na OpenAI) → `UnsupportedError`, nunca ignorar em silêncio.
  Dicas sem equivalente (`max_uses`, `user_location`) → ignoradas com log debug.
- Chamadas com tools (nativas ou não) NÃO entram no cache (`is_cacheable`).
- `parse(tools=[...])` só aceita nativas e só no Gemini (`native_tools_with_parse`).
