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

## Prazo próprio por tool (`to_tool(fn, timeout=)`, 1.28.0)

Origem: rotina de tendências de 2026-12-18, no molde do `timeout=` por tool do
Pydantic AI (`Tool(..., timeout=)`, que vence o `tool_timeout` do agente,
[timeouts](https://pydantic.dev/docs/ai/core-concepts/timeouts/)).

- `Tool.timeout` (segundos, `None` = usa o do Agent). Validado em
  `tools.check_timeout` (bool, string, zero e negativo dão `ValueError`). Num dict,
  chave `"timeout"`. Em `NativeTool`, `TypeError`. O campo não vai ao provider:
  nenhum adapter lê `timeout`.
- `Agent._timeouts` (nome → prazo) e `Agent._prazo(nome)` devolvem `(prazo, origem)`;
  a origem entra na mensagem: `(tool_timeout)` ou `(timeout da tool)`.
- Pré-requisito corrigido junto: `_fns` mapeava o nome para o próprio objeto `Tool`
  quando o usuário passava um `Tool` pronto, e a chamada falhava. Agora usa
  `Tool.func`; `Tool` sem `func` vira tool_result de erro (`_sem_func`).
- MCP: o prazo próprio não se aplica (as tools MCP não passam por `to_tool`).
- TS: `Tool.timeoutMs`, `tool({ timeoutMs })`, `toTool(spec, { timeoutMs })`,
  `Tool.withTimeoutMs()`; o `Agent.exec` usa `local.timeoutMs ?? this.toolTimeoutMs`.

## O que pesquisar ao atualizar

- Prazo por run inteiro (`RunTimedOut` no Pydantic AI, `totalMs` no AI SDK).
- Se o SDK `mcp` ganhar timeout por chamada nativo (`read_timeout_seconds` no
  `call_tool`), considerar repassar o prazo para o servidor em vez de só cancelar.
