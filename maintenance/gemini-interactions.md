# Gemini Interactions API / agentes — o que checar

**Código:** `jangada_ai/interactions.py` (`GeminiInteractions`, `InteractionResult`,
`InteractionEvent`). Testes: `tests/test_interactions.py` (cliente falso).

Camada **específica do Gemini** sobre `client.interactions` (google-genai ≥ 2.3;
validado no 2.24.0). Não passa pelo `LLM`/`Provider` (API stateful com
`previous_interaction_id`, steps em vez de mensagens, agentes em background).

## Pesquisar SEMPRE antes de mexer (preview, muda rápido)

- [ ] **SDK** (`google.genai._gaos.types.interactions`): campos de `Interaction`
  (`id`, `status`, `steps`, `usage`, `output_text`, `errors`), `Usage`
  (`total_input_tokens`, `total_output_tokens`, `total_thought_tokens`,
  `total_cached_tokens`, `total_tool_use_tokens`, `grounding_tool_count`),
  tipos de `Step` (`model_output`, `thought`, `function_call`/`function_result`,
  `google_search_call/result`, `url_context_*`, `code_execution_*`,
  `file_search_*`, `google_maps_*`, `mcp_server_tool_*`, `retrieval_*`,
  `processing_*`, `user_input`) e eventos SSE (`interaction.created`,
  `interaction.status_update`, `step.start`/`step.delta`/`step.stop`,
  `interaction.completed`, `error`). Tipo novo de step/evento → atualizar
  `_event`/`_citations`/`_pending_function_calls`.
- [ ] **`client.aio.interactions`** existe (async) — confirmado no 2.24.0.
  `client.agents`/`client.environments` emitem *UserWarning experimental*: a
  jangada NÃO usa (só `interactions` com `agent=`).
- [ ] **Agentes** (`AgentOption`): hoje `deep-research-preview-04-2026`
  (default de `DEEP_RESEARCH_AGENT`), `deep-research-max-preview-04-2026`,
  `deep-research-pro-preview-12-2025`, `antigravity-preview-05-2026`. Preview:
  nomes com data mudam — atualizar o default quando sair GA.
- [ ] **`agent_config`**: `deep-research` (`thinking_summaries`, `visualization`,
  `collaborative_planning`, `enable_bigquery_tool`), `antigravity` (`model`,
  `max_total_tokens`). A lib repassa como veio (sem validar).
- [ ] **GenerationConfig** da Interactions API: `max_output_tokens`, `seed`,
  `stop_sequences`, `thinking_level`, `thinking_summaries`, `tool_choice`
  (`auto`/`any`/`none`/`validated` ou `{"allowed_tools": {mode, tools}}`).
  **Não tem `temperature`/`top_p`/`top_k`** no 2.24.0 → a lib ignora (log debug).
  Se aparecerem, mapear em `GeminiInteractions._body`.
- [ ] **Tools**: dicts `{"type": ...}` — `google_search` (`search_types`),
  `url_context`, `code_execution`, `file_search` (`file_search_store_names`,
  `top_k`, `metadata_filter`), `google_maps` (`latitude`, `longitude`,
  `enable_widget`), `mcp_server` (`url`, `name`, `headers`, `allowed_tools`),
  `computer_use`, `retrieval`, `function`. Mapa canônico em `_NATIVE_TYPES`/
  `_NATIVE_OPTS` (`native_to_interactions`).
- [ ] **function_result**: `{"type":"function_result","name","call_id","result":
  [{"type":"text","text":...}], "is_error"?}` — enviado como `input` com
  `previous_interaction_id`.
- [ ] **response_format**: `{"type":"text","mime_type":"application/json",
  "schema":{...}}` (alias `schema` de `schema_`).
- [ ] **Background**: doc exige `store=True` com `background=True` (a lib força
  se `store` não vier). Polling recomendado: 10 s. Terminais: `completed`,
  `failed`, `cancelled`, `incomplete`, `budget_exceeded` (+ `requires_action`).
  Retomar stream: `interactions.get(id, stream=True, last_event_id=...)`.
- [ ] **Vertex AI**: o SDK roteia `projects/{p}/locations/{l}` quando
  `vertexai=True`, mas a doc não confirma disponibilidade → validar com chave real.
- [ ] **Preço**: custo só para `model=` (via `pricing.compute_cost`); agentes
  ficam `cost=None`. Checar se `total_output_tokens` já inclui thoughts (hoje a
  lib SOMA `total_thought_tokens` — igual ao `generate_content`).
- [ ] Retenção: 55 dias (pago) / 1 dia (free). Limites de agentes gerenciados
  (1000/conta, ambientes apagados após 7 dias) — só documentação.

Fontes: https://ai.google.dev/gemini-api/docs/interactions ,
https://ai.google.dev/gemini-api/docs/get-started ,
https://ai.google.dev/gemini-api/docs/deep-research ,
https://ai.google.dev/gemini-api/docs/agents
