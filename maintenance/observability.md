# Observabilidade — o que checar

**Código (SDK):** `jangada_ai/observability.py` (`Observability`/`Trace`)
**Backend:** repositório separado `llm-observability` (TS/Hono/Lambda/Prisma)

## Pesquisar/conferir periodicamente

- [ ] **Contrato do payload** entre SDK e backend (precisa casar):
  - SDK envia `POST {endpoint}/v1/ingest` `{trace:{...}, observations:[...]}`.
  - Backend valida em `src/schemas.ts` (`ingestSchema`/`observationSchema`).
  - Campos da observation: provider, model, input/output, **tools** (tool calls),
    promptTokens/completionTokens, costUsd, latencyMs, status, error, **startedAt**,
    **capabilities** (list[str]).
- [ ] Ao adicionar campo na observation: atualizar **os dois** (SDK `_Observation`
  + backend `observationSchema` + Prisma `Observation` + migration).
- [ ] **Modo automático (zero-config)**: ativado por env — `JANGADA_OBSERVABILITY`
  (truthy) + `JANGADA_OBSERVABILITY_API_KEY` (token; alias `..._TOKEN`) +
  `JANGADA_OBSERVABILITY_ENDPOINT` (opcional). Hook em `client._run`/`_arun`
  chama `observability.auto_report(...)` no sucesso (1 trace por chamada, em
  thread daemon). Capacidades vêm de `detect_capabilities(...)` nos métodos
  públicos (`complete`/`acomplete`/`parse`/`aparse`).

## Pontos sensíveis

- `startedAt` é enviado pelo SDK (derivado de `latency_ms`); o trace manda o
  `startedAt` da abertura. Sem isso, o backend usa `now()` (waterfall invertido).
- Falha de rede no SDK **não derruba a app** (`raise_on_error=False`).
- A `tools` da observation pode incluir `result` (via `log(tool_results=...)`).
- O modo automático **não agrupa** (1 trace por chamada) e **pula cache hits** e
  chamadas internas do judge de guardrails (`_guarding`). `parse()` → capability
  `structured_output`. `stream`/`transcribe`/`embed` ainda **não** auto-reportam.
- `capabilities` é normalizado no `Trace.log` (minúsculas, dedupe) e `tools` é
  derivado das tool calls. Catálogo conhecido em `observability.KNOWN_CAPABILITIES`.

## Como validar

`tests/test_observability.py` + `tests/test_observability_auto.py` (capabilities,
detecção, modo automático via env, auto-report no `complete`).
Backend: `npm run typecheck` + teste de ingestão e2e.

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
