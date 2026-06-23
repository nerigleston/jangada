# MCP — o que checar (BETA nos 4 providers — atenção)

**Código:** `jangada_ai/mcp.py` (`MCPServer`/`split_mcp`); tradução em `providers/*`

## Dois jeitos na jangada

1. **Nativo** (`mcp_servers=`): server-side por URL (Anthropic/OpenAI/Groq) e
   sessão client-side (Gemini, async). É o MCP de cada SDK (beta).
2. **Próprio** (`MCPClient` + `run_agent`, extra `[mcp]` = pacote oficial `mcp`):
   cliente MCP da jangada (URL streamable-http ou stdio) + loop de agente que
   lista as tools e roda o ciclo via `tools=` — **funciona em qualquer provider**.
   Depende de `mcp>=1.0`; o agente usa `acomplete(None, history=..., tools=...)`
   (prompt=None = continua só do histórico).

## Pesquisar SEMPRE antes de mexer (muda rápido, é beta)

- [ ] **Pacote `mcp`** (oficial): `ClientSession`, `streamablehttp_client`,
  `stdio_client`/`StdioServerParameters`; `list_tools().tools`, `call_tool().content`.
  https://github.com/modelcontextprotocol/python-sdk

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
- ⚠️ **Groq**: o SDK nativo tem suporte **limitado** à Responses API (confirmado
  na GroqDocs/community). O jeito robusto é o client OpenAI com
  `base_url=https://api.groq.com/openai/v1`. Nosso código usa o SDK groq direto —
  testar no real; pode precisar trocar para o client OpenAI.
- ⚠️ `openai>=1.66` para a Responses API — **número exato NÃO confirmado**;
  conferir releases do `openai-python`.
- Gemini sessão = **assíncrona**: sync levanta `UnsupportedError` (use `acomplete`).
- Modelos de MCP por provider: URL (Anthropic/OpenAI/Groq) vs sessão (Gemini) —
  cada um recusa o outro com `UnsupportedError`.

## Como validar

`tests/test_mcp.py` (shape da request por provider + Unsupported). Testar
contra um servidor MCP **real** antes de confiar (é beta).

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
