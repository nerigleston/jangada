# Prazo da execução inteira no Agent (`run_timeout` / `runTimeoutMs`)

Adicionado em 1.29.0 (Python) e 1.16.0 (TS), pela rotina de tendências de
2026-12-19.

## Referências de mercado (conferir ao mexer)

- Pydantic AI: `agent.run(..., timeout=)` por run; no estouro cancela modelo e tools
  e levanta `RunTimedOut` (subclasse de `TimeoutError`) com `all_messages()` para
  retomar; não faz fallback. Fonte:
  https://pydantic.dev/docs/ai/core-concepts/timeouts/ (lida em 2026-12-19).
- AI SDK 7: `timeout: { totalMs, stepMs, toolMs, ... }` no `streamText`/agentes.
  Fonte: https://ai-sdk.dev/docs/ai-sdk-core/settings.

Diferença assumida: a jangada não levanta exceção. Segue o padrão do `max_cost` e
do `max_iterations` (flag no resultado + `UserWarning`/`console.warn`), com
`stopped_by_timeout`/`stoppedByTimeout`.

## Como funciona (Python, `agents.py`)

- `_fim(run_timeout)` marca o instante (monotonic) no início de `run`/`arun`/`astream`
  (antes de listar as tools MCP, que também gastam tempo).
- Modelo: sync em `_sync_until` (reusa `_call_with_deadline`: thread daemon, não é
  morta, o custo da chamada abandonada se perde); async em `_async_until` (reusa
  `_await_with_deadline`: cancela a tarefa).
- Tools: `_tools_sync`/`_tools_async` envolvem cada `_exec_*` no prazo restante. O
  `_ToolTimeout` interno do `tool_timeout` é tratado dentro do `_exec_*`, então só
  o prazo da execução sobe como `_RunTimeout`. Toda tool call do passo recebe um
  resultado ("foi interrompida" / "não foi executada"), para o histórico seguir
  válido (Anthropic/OpenAI rejeitam tool_use sem tool_result).
- `astream` sem tools: cada `__anext__` passa pelo `_async_until`; no estouro fecha
  o gerador e guarda o parcial.
- Resposta parcial não vai para a `memory`.

## TS (`src/agents.ts`)

- `runDeadline(ms, signal)` cria um `AbortController` ligado ao `signal` do usuário
  e uma promise que rejeita com o símbolo `RUN_TIMEOUT`. `race()` corre cada
  chamada ao modelo e cada `exec` contra ela; o `signal` vai para o `llm.complete`
  e para o `ctx.signal` da tool (`withToolDeadline(fn, ms, parent)`).
- Abort do `signal` do usuário continua sendo erro (não vira `stoppedByTimeout`).
- No stream sem tools, `fluxo.return()` é chamado sem `await` (o gerador pode estar
  parado num `await` e o `return()` ficaria na fila).

## Prazo do time no `Squad` (1.30.0 / 1.17.0, rotina de 2026-12-20)

- `Squad(run_timeout=)` / `new Squad(agentes, { runTimeoutMs })`. O instante final
  é marcado no início do `run`/`arun`.
- Sequencial: antes de cada agente, `_SeqAcc.parar(fim)` confere teto de custo e
  prazo; o agente roda com `run_timeout = min(próprio, restante)` (cópia rasa, o
  original não muda). `stopped_by_timeout` do agente sobe para o `SquadResult`.
- Hierárquico: o gerente recebe o prazo do time (o mesmo mecanismo de cópia); cada
  `delegar_para_*` roda o membro com o restante e recusa com mensagem quando o
  prazo já acabou (`sem_prazo`). Como o membro tem prazo menor ou igual ao do
  gerente, ele em geral termina antes e o custo dele entra na conta; se o gerente
  cancelar a delegação no meio, o custo dela se perde (como a chamada ao modelo
  abandonada no `Agent`).
- TS: no hierárquico, a delegação também repassa o `ctx.signal` da tool para o
  `run` do membro, então o abort do prazo do gerente chega ao membro.

## Fora do escopo (candidatos)

- Teto de tempo no `run_agent` do MCP.
- Prazo passado por chamada (`agent.run(..., timeout=)`), como no Pydantic AI.
- Expor o prazo restante para as tools (o `ctx.remaining_time()` do Pydantic AI).
