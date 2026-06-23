# MCP — o que checar (BETA nos 4 providers — atenção)

**Código:** `jangada_ai/mcp.py` (`MCPServer`/`split_mcp`); tradução em `providers/*`

## Pesquisar SEMPRE antes de mexer (muda rápido, é beta)

- [ ] **Anthropic** — Messages API, param `mcp_servers` + `MCPToolset` no `tools`.
  ⚠️ **Header beta**: hoje `anthropic-beta: mcp-client-2025-11-20` (era
  `2025-04-04`). Conferir a versão atual! https://docs.claude.com/en/docs/agents-and-tools/mcp-connector
- [ ] **OpenAI** — **Responses API** `tools=[{type:"mcp", server_url, server_label,
  require_approval, headers}]` (NÃO é `chat.completions`). https://platform.openai.com/docs/guides/tools-connectors-mcp
- [ ] **Groq** — Responses API compatível com a da OpenAI (beta). https://console.groq.com/docs/tool-use/remote-mcp
- [ ] **Gemini** — `ClientSession` (pacote `mcp`) em `config.tools`; **automatic
  function calling**. ⚠️ **só no async** (`client.aio` / `acomplete`). https://github.com/googleapis/python-genai

## Pontos sensíveis (onde dá merda)

- ⚠️ **Header beta da Anthropic muda** — usamos `extra_headers`+`extra_body`
  (robusto a versão do SDK). Reconfirmar o valor do header.
- OpenAI/Groq: caminho **Responses API** separado (input/output ≠ chat). Se o
  SDK mudar `responses.create`, ajustar `_responses_kwargs`/`_responses_completion`.
- Gemini sessão = **assíncrona**: sync levanta `UnsupportedError` (use `acomplete`).
- Modelos de MCP por provider: URL (Anthropic/OpenAI/Groq) vs sessão (Gemini) —
  cada um recusa o outro com `UnsupportedError`.

## Como validar

`tests/test_mcp.py` (shape da request por provider + Unsupported). Testar
contra um servidor MCP **real** antes de confiar (é beta).
