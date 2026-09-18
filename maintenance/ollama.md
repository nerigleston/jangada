# Ollama — o que checar

**Código:** `jangada_ai/providers/ollama.py`, `registry.py`
**Testes:** `tests/test_ollama.py` (fake + SDK real com `httpx.MockTransport`)
**Depende de:** SDK `ollama` (extra `jangada-ai[ollama]`, `ollama>=0.6`)

Provider próprio sobre a **API nativa** (`/api/chat`, `/api/embed`), NÃO a
compatibilidade OpenAI (`/v1`). Motivo: só a nativa expõe `options.num_ctx`,
`keep_alive`, `format` com JSON Schema e `think`. A compat `/v1` existe (e há
compat Anthropic também), mas não tem `tool_choice`, `num_ctx` nem thinking nativo.

## Pesquisar periodicamente

- [ ] **Schema do `/api/chat`** — https://docs.ollama.com/api/chat.md
  - request: `model`, `messages[]` (`role`, `content`, `images` base64,
    `tool_calls`, `tool_name`, `thinking`), `tools`, `format` ("json" | schema),
    `options`, `stream`, `think` (bool | "low"/"medium"/"high"/"max"),
    `keep_alive`, `logprobs`, `top_logprobs`.
  - response: `message.{content,thinking,tool_calls}`, `done`, `done_reason`,
    `prompt_eval_count`, `prompt_eval_cached_count`, `eval_count`, durações em **ns**.
  - ⚠️ ToolCall NÃO tem `id` (só `function.name`/`arguments` objeto). A jangada
    gera `"nome#i"`; se a API passar a mandar `id`, o adapter já usa (`_g(tc,"id")`).
- [ ] **Options** (`ollama._types.Options`): `num_ctx`, `num_predict`, `temperature`,
  `top_k`, `top_p`, `min_p`, `seed`, `stop`, `repeat_penalty`… — qualquer chave
  desconhecida de `extra=` vai em `options` (o servidor ignora as inválidas).
- [ ] **Versão do SDK** — https://github.com/ollama/ollama-python/releases.
  Piso `0.6.0`: `web_search`/`web_fetch`, `embed(dimensions=)`, `think` com níveis,
  `Message.tool_name` (verificado baixando 0.4.0…0.6.0).
- [ ] **`_request` do SDK (acoplamento privado!)** — o chat é enviado por
  `client._request(ChatResponse, "POST", "/api/chat", json=payload, stream=...)`.
  Motivo: `client.chat(tools=...)` revalida em `ollama.Tool`, cujo `Property` só
  tem `type/items/description/enum` → **descarta** `properties` aninhadas,
  `anyOf`, `$ref` (quebra tools com parâmetro Pydantic). A cada release do SDK:
  (1) `_request` ainda existe com essa assinatura? (2) `ollama.Tool` já aceita
  schema completo? Se sim, dá pra voltar ao `chat()` público. Os testes
  `test_sdk_real_*` pegam quebra do `_request`.
- [ ] **Erros** — https://docs.ollama.com/api/errors.md: HTTP 400/404/429/500/502,
  corpo `{"error": "..."}`; no stream NDJSON o erro vem como objeto `{"error"}`
  com HTTP 200 (SDK levanta `ResponseError(status_code=-1)` → `ServerError`).
  Conexão recusada: SDK levanta `ConnectionError` builtin → `APIConnectionError`.
- [ ] **Cloud** — https://docs.ollama.com/cloud.md: host `https://ollama.com`,
  `Authorization: Bearer $OLLAMA_API_KEY` (o SDK também lê `OLLAMA_API_KEY` do env
  sozinho). Structured outputs **não suportados na Cloud** (reconferir). Na CLI/app
  local, modelos cloud têm sufixo `:cloud`; na API direta, o nome sem sufixo.
- [ ] **Web search / fetch** — https://docs.ollama.com/capabilities/web-search.md:
  `POST https://ollama.com/api/web_search` (`query`, `max_results` 1..10, default 5
  na doc / 3 no SDK) e `/api/web_fetch` (`url` → `title`, `content`, `links`).
  Exigem chave (conta gratuita). Expostos como `provider.web_search/web_fetch`
  (+ async). Reconferir limites e preço.
- [ ] **Thinking** — https://docs.ollama.com/capabilities/thinking.md: modelos
  (qwen3, deepseek-r1/v3.1 aceitam bool e níveis; gpt-oss SÓ níveis). A doc não
  diz se `thinking` deve voltar no histórico; o SDK o mantém no loop de tools, e
  a jangada o reenvia quando há tool calls (`metadata["ollama_thinking"]`).
- [ ] **Embeddings** — https://docs.ollama.com/api/embed.md: `input` str|lista,
  `truncate` (default true), `dimensions`. Sem limite de lote documentado (a
  jangada usa 64). Modelos populares: `embeddinggemma`, `nomic-embed-text`,
  `mxbai-embed-large`, `qwen3-embedding`.
- [ ] **Contexto** — https://docs.ollama.com/context-length.md: o default de
  `num_ctx` depende da versão do servidor/VRAM (a jangada NÃO define default —
  passe `extra={"num_ctx": N}`; para agentes com web search a doc sugere ~32k).
- [ ] **Modelos populares** (https://ollama.com/search): `llama3.2`, `qwen3`,
  `gpt-oss`, `gemma3`/`gemma4`, `deepseek-r1`, `mistral`, visão: `llama3.2-vision`,
  `qwen2.5vl`, `gemma3`.

## Pontos sensíveis / gotchas

- **Sem chave por padrão**: `env_key = OLLAMA_API_KEY` é opcional; `LLM("ollama",
  "llama3.2")` funciona sem nada. Com chave, o adapter manda o header Bearer.
- **Host**: `host=` > `OLLAMA_HOST` > `http://localhost:11434`. Ter
  `OLLAMA_API_KEY` NÃO muda o host sozinho (use `host="https://ollama.com"`).
- **Preço**: modelo local = custo 0 real; `compute_cost` devolve `None` (sem
  regra em `prices.json`). Cloud tem planos por assinatura, não por token.
- **Sem transcrição/OCR/MCP server-side** (`UnsupportedError`). MCP client-side
  (`MCPClient`/`run_agent`) funciona normalmente.
