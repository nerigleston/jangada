# Manutenção: prazo por tool call (`tool_timeout`)

Guia interno. Não vai para o repo público de docs.

## O que é

`Agent(..., tool_timeout=5)` (segundos). Cada tool call do loop do agente (function
tool ou MCP) tem esse prazo. Estourou, vira tool_result de erro com a mensagem
`tool <nome> excedeu o prazo de <N>s (tool_timeout) e foi interrompida` e o loop
segue. Vale em `run`, `arun` e `astream` (os dois últimos usam `_exec_async`).
Zero ou negativo levanta `ValueError` (`_check_tool_timeout`).

Origem: rotina de tendências de 2026-12-17. Referências: `Agent(tool_timeout=...)`
do Pydantic AI, que devolve `Timed out after N seconds.` ao modelo como retry
([timeouts](https://pydantic.dev/docs/ai/core-concepts/timeouts/)), e o `toolMs` do
`timeout` do `streamText` no AI SDK 7 ([settings](https://ai-sdk.dev/docs/ai-sdk-core/settings)).

## Como está implementado (agents.py)

- `_call_with_deadline(fn, prazo)` (sync, `_exec_sync`): sem prazo roda direto; com
  prazo roda numa thread daemon e faz `join(prazo)`. A thread não é morta. Exceção
  da tool é repassada como está.
- `_await_with_deadline(aw, prazo)` (async): `asyncio.wait({tarefa}, timeout=)` e
  `cancel()` no estouro. Usa `wait` e não `wait_for` para não confundir um
  `TimeoutError` da própria tool com o prazo (o Pydantic AI confunde os dois; aqui
  não). Tool sync no `arun` com prazo roda em `asyncio.to_thread` para não travar o
  loop; sem prazo continua inline (comportamento antigo).
- O estouro levanta `_ToolTimeout` (interno), capturado antes do `except Exception`.
- `run_agent` (mcp.py) ainda não tem o parâmetro. Se pedirem, mesma mecânica.

## Paridade TS

`jangada-js/src/agents.ts`: `AgentOptions.toolTimeoutMs` (ms). `withToolDeadline`
faz `Promise.race` com um timer e aborta um `AbortController`; o `signal` dele vai
no 2º argumento do `execute` (`ctx.signal`), para a tool cancelar `fetch` e afins.
Promise não é cancelável em JS: tool que ignora o `signal` continua rodando.

## O que pesquisar ao atualizar

- Se Pydantic AI/AI SDK passarem a distinguir prazo por tool (override por tool).
  Candidato: `to_tool(fn, timeout=...)`.
- Se o SDK `mcp` ganhar timeout por chamada nativo (`read_timeout_seconds` no
  `call_tool`), considerar repassar o prazo para o servidor em vez de só cancelar.
