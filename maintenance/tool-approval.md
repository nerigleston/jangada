# Manutenção: aprovação com resposta no `on_tool_call` (`ToolApproved`/`ToolDenied`)

Guia interno. Não vai para o repo público de docs.

## O que é

O `on_tool_call` do `Agent` (run/arun/astream) e do `run_agent` (mcp.py) já vetava
uma tool call ao devolver `False`. Desde a 1.31.0 (TS 1.18.0) ele também aceita:

- `ToolDenied(message)`: veta e manda `message` ao modelo como tool_result de erro.
  Sem mensagem, usa `VETO_PADRAO` ("chamada de tool vetada por on_tool_call"; no TS,
  "por onToolCall").
- `ToolApproved(override_args=None)`: aprova; com `override_args`, executa com
  esses argumentos no lugar dos do modelo. `override_args` que não é dict levanta
  `TypeError` (erro de programação do callback, não vira tool_result).

Qualquer outro retorno (`True`, `None`, string...) segue como aprovação, igual antes.

Origem: rotina de tendências de 2026-12-21. Referência: `ToolApproved(override_args=...)`
e `ToolDenied(message)` do Pydantic AI, usados lá no `DeferredToolResults` da run
"stop-the-world" ([deferred tools](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/)).
Aqui a decisão sai do callback, sem pausar a execução.

## Como está implementado

- `tools.apply_approval(call, decisao) -> (call, negada)` (Python) e
  `applyApproval(call, decisao) -> { call, denied? }` (TS). Não muta o `ToolCall`
  original: o override cria outro (`dataclasses.replace` / `new ToolCall`), com o
  mesmo `id` e `metadata`.
- `Agent._exec_sync`/`_exec_async` e o loop do `run_agent` chamam o helper logo
  depois do `on_tool_call`. O `tool_trace` guarda o pedido ORIGINAL do modelo (é o
  que o `Evaluator.trajectory` compara); o `on_tool_result` recebe a chamada
  executada. No histórico, o tool_use do assistant continua com os args do modelo.
- No TS os `overrideArgs` passam pelo `parseArgs` da tool (Zod), então args
  inválidos viram tool_result de erro. No Python passam pelo `coerce_args`.

## Fora do escopo (candidatos)

- Retomada serializável ("stop-the-world": a run termina com as aprovações
  pendentes e outra run recebe as decisões). É o item 2 do backlog.
- `needs_approval` por tool (`tool({ needsApproval })` do AI SDK).
- O `on_tool_call` das Interactions do Gemini (`interactions.py`) segue só com `False`.
