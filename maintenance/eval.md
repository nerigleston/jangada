# Manutenção — Evals (Datasets / Evaluators / Experiments)

Guia interno: o que conferir para manter a camada de avaliação em dia. Código em
`jangada_ai/eval/` (`evaluator.py`, `dataset.py`, `runner.py`, `push.py`).

## O que pesquisar nas docs oficiais

- **Não depende de SDK específico** — a feature é Python puro sobre `Completion`.
  O único ponto que toca provider é `Evaluator.judge`, que usa `LLM.parse()`
  (structured output). Logo, o que pode quebrar vem de:
  - **structured output do provider do juiz** — se o `parse()` mudar (ver
    `maintenance/structured-output.md`), o judge sente. Mantenha um modelo de
    juiz barato e confiável em `json_schema` (gpt-4o-mini, gpt-5, gemini-flash).
  - **preços** (para `costUsd`/`evalCostUsd`) — vêm de `Completion.cost`
    (`pricing.py`); seguir `maintenance/pricing.md`.

## Invariantes a preservar

- **Offline-first**: `evaluate()` funciona sem rede/credencial de backend. `push`
  é opcional e **best-effort** (`try_push` nunca levanta; só seta
  `pushed`/`push_error`).
- **Não derrubar o experimento**: `target` que falha vira run com `error`; um
  `Evaluator` que falha vira `score=None` naquele run. Nunca propagar.
- **Duck-typing sobre `Completion`**: evaluators recebem o objeto cru do `target`
  (sem importar/forçar tipo). `Evaluator.fn` aceita float/bool/`EvalResult`.
- **Paridade sync/async**: `evaluate`/`aevaluate` e `Evaluator.run`/`arun`.
- **Custo do juiz separado**: somar em `evalCostUsd` (não misturar com o custo do
  target em `costUsd`). Relevante para o pricing BYOK (a eval é o eixo de receita).
- **Schema do judge**: `_Verdict {score: float, reason: str}`. Se trocar, manter o
  campo `score`.

## Eval de trajetória (`Evaluator.trajectory`)

Adicionado na 1.22.0 (TS 1.9.0). Python puro sobre o formato do `tool_trace`
(`{"call", "result", "is_error", "server"?}`) do `Agent`/`run_agent`; se esse
formato mudar em `agents.py`/`mcp.py`, ajuste `_actual_calls`. Modos copiados dos
nomes usados no mercado (conferir se algum padrão novo surgir):

- LangChain AgentEvals `create_trajectory_match_evaluator`: `strict`,
  `unordered`, `subset`, `superset` (https://docs.langchain.com/langsmith/trajectory-evals).
- Pydantic Evals, evaluators agênticos: `in_order` sobre lista de nomes
  (https://pydantic.dev/docs/ai/evals/evaluators/agentic/).

Nota binária de propósito (a média no `evaluate` vira taxa de acerto). Args casam
parcialmente; no TS a igualdade de objeto aninhado é por `JSON.stringify` (ordem
de chave importa), no Python é `==`. Ideias que ficaram de fora: juiz LLM de
trajetória sem referência e `Dataset.from_traces()` (item 7 do backlog).

## Contrato com o backend (push)

`push_experiment` faz `POST /v1/experiments` (no `observability`) com a mesma
config da observabilidade (`JANGADA_OBSERVABILITY_API_KEY` + `_ENDPOINT`).
Payload: `{name, datasetName?, target?, aggregate, runs:[{inputs, output,
reference, traceId?, costUsd, latencyMs, error, scores:[{evaluatorKey, score}]}]}`.

Se mudar o shape no backend (`src/schemas.ts experimentSchema` e
`src/routes/evals.ts`), atualizar `build_experiment_payload` em `push.py` **na
mesma leva**. Models Prisma: `Dataset/Example/Experiment/ExperimentRun/
ExperimentScore`.

## Testes

- Unit (sem rede): `tests/test_eval.py` — fn/judge (stub), dataset, agregação,
  erro do target, custo do juiz, async, push (monkeypatch).
- Integração (backend real): `tests/integration/test_live_eval.py` — exige
  `JANGADA_OBSERVABILITY_API_KEY`.
