# Observabilidade — o que checar

**Código (SDK):** `jangada_ai/observability.py` (`Observability`/`Trace`)
**Backend:** repositório separado `llm-observability` (TS/Hono/Lambda/Prisma)

## Pesquisar/conferir periodicamente

- [ ] **Contrato do payload** entre SDK e backend (precisa casar):
  - SDK envia `POST {endpoint}/v1/ingest` `{trace:{...}, observations:[...]}`.
  - Backend valida em `src/schemas.ts` (`ingestSchema`/`observationSchema`).
  - Campos da observation: provider, model, input/output, **tools** (tool calls),
    promptTokens/completionTokens, costUsd, latencyMs, status, error, **startedAt**.
- [ ] Ao adicionar campo na observation: atualizar **os dois** (SDK `_Observation`
  + backend `observationSchema` + Prisma `Observation` + migration).

## Pontos sensíveis

- `startedAt` é enviado pelo SDK (derivado de `latency_ms`); o trace manda o
  `startedAt` da abertura. Sem isso, o backend usa `now()` (waterfall invertido).
- Falha de rede no SDK **não derruba a app** (`raise_on_error=False`).
- A `tools` da observation pode incluir `result` (via `log(tool_results=...)`).

## Como validar

`tests/test_observability.py` (montagem do lote, startedAt, tools/tool_results).
Backend: `npm run typecheck` + teste de ingestão e2e.

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
