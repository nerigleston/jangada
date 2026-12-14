# Manutenção: Teto de gasto por janela (`budget.py`)

Guia interno. Não vai para o repo público de docs.

## O que é

`LLM(..., budget=Budget(max_cost, per=None|"minute"|"hour"|"day"|"week"|"month",
key=None))`. Soma o `Completion.cost` de cada chamada bem-sucedida por chave e
janela (UTC). Com o teto atingido, o runner levanta `BudgetExceededError` (fora de
`TRANSIENT`/`DEFAULT_FAILOVER`) antes do laço de candidatos, sem chamar provider.
`budget=<número>` vira `Budget(número)` sem janela.

Origem: item 6 do `tendencias.md` (2026-12-14), última parte (o `max_cost` do
`Agent`/`Squad` saiu em 1.17.0 e o circuit breaker em 1.23.0). Referência de
mercado: `max_budget` + `budget_duration` (`1d`, `30d`, `1mo`) por usuário/chave no
proxy do LiteLLM (https://docs.litellm.ai/docs/proxy/users, lido em 2026-12-14) e
budgets do Vercel AI Gateway. A jangada faz o mesmo no processo, sem gateway.

## Pontos de injeção (client.py)

- `_budget_check()` devolve a chave resolvida UMA vez por chamada; `_budget_add(comp,
  key)` soma com a mesma chave (o `ContextVar` pode mudar no meio de um stream).
- `_run`/`_arun`: check depois do cache (hit não é barrado nem conta), add logo
  depois do `_finalize` (custo calculado).
- `_run_audio`/`_arun_audio`: check no topo, add depois do `_finalize`.
- `stream`/`astream`: só check (os adapters não devolvem usage no stream de texto).
- `stream_complete`/`astream_complete`: check no topo, add no evento `done`.
- `embed` fica de fora (sem fallback, custo pequeno; decidir se entra quando alguém pedir).
- O budget é do `LLM` chamado; o `budget` dos fallbacks não é consultado (o laço
  chama `cand.provider` direto, não `cand._run`).

## Janelas

Id de janela a partir do epoch em UTC: minuto/hora/dia por divisão inteira; semana
começa na segunda (`(dias + 3) // 7`, porque 1970-01-01 foi quinta); mês por
`ano*12 + mês`. Não há fuso configurável: se alguém pedir, aceitar `tz=` e
calcular a janela no fuso.

## Paridade TS

`src/budget.ts` (`new Budget({ maxCost, per, key, clock })`, relógio em ms,
`resetsInMs()`); `LLMOptions.budget`; `BudgetExceededError` em `errors.ts`
(categoria `budget_exceeded`, que entrou no `conformance/classify.json`).

## Testes

`tests/test_budget.py` (Python) e `tests/budget.test.ts` (TS): janelas com relógio
falso, chaves, sync/async, parse, stream, stream_complete, cache e budget
compartilhado entre LLMs/clones.
