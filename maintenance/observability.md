# Observabilidade — o que checar

**Código (SDK):** `jangada_ai/observability.py` (modo automático) + hook em
`jangada_ai/client.py` (`_run`/`_arun` e `embed`/`aembed`).
**Backend:** repositório separado `llm-observability` (TS/Hono/Lambda/Prisma).

## Arquitetura atual (só modo automático)

- **Não há mais** API manual (`Observability`/`Trace`/`log`/`flush`) — removida.
  O envio é automático, um trace por chamada, via `auto_report(...)` chamado no
  sucesso de `_run`/`_arun`.
- Ativação por ambiente: `JANGADA_OBSERVABILITY` (truthy) +
  `JANGADA_OBSERVABILITY_API_KEY` (alias `..._TOKEN`) +
  `JANGADA_OBSERVABILITY_ENDPOINT` (opcional). `auto_observability()` lê isso a
  cada chamada e devolve um `_Reporter` ou `None`.
- **Agrupar por lote**: `observability_session(...)` (context manager, usa
  `contextvars`) define um id de lote; `auto_report` usa esse id como `trace.id`
  para todas as chamadas do escopo → o backend agrupa (upsert por
  `(projectId, externalId)`).
- **Nome do trace**: com session, vem de `session(name=...)`. Sem session (ou
  session sem nome), `auto_report` cai para o método (`complete`/`parse`/... — o
  mesmo `name` da observation) para não exibir "(sem nome)" no dashboard. O nome
  da session, quando presente, prevalece.
- Capacidades: `detect_capabilities(...)` nos métodos públicos
  (`complete`/`acomplete`/`parse`/`aparse`) + normalização/derivação de "tools"
  em `_build_observation`.

## Pesquisar/conferir periodicamente

- [ ] **Contrato do payload** SDK↔backend (precisa casar):
  - SDK envia `POST {endpoint}/v1/ingest` `{trace:{id,startedAt,...}, observations:[...]}`.
  - Backend valida em `src/schemas.ts` (`ingestSchema`/`observationSchema`).
  - Campos da observation: provider, model, **input** (mensagens serializadas),
    output, **tools**, **capabilities**, promptTokens/completionTokens, costUsd,
    latencyMs, status, error, **startedAt**.
  - Em embeddings, `output` contém o lote completo de vetores (`list[list[float]]`).
  - O `input` é montado no client (`_summarize_input`) a partir das `messages`
    (lista {role, content} em texto; trunca em ~20k chars). Passado ao
    `auto_report(..., input=...)`.
- [ ] Ao adicionar campo na observation: atualizar **os dois** (SDK
  `_build_observation` + backend `observationSchema` + Prisma + migration).

## Pontos sensíveis

- `startedAt` é derivado de `latency_ms` (agora − duração); sem isso, "agora".
- Falha de rede no SDK **não derruba a app** (envio em thread daemon, erros
  silenciados).
- **Flush no encerramento**: a thread de envio é daemon (não bloqueia), mas o
  interpretador mata daemons ao sair — sem flush, o processo que encerra logo após
  a última chamada perde o último trace (POST morto no meio). `auto_report`
  rastreia as threads em voo (`_inflight`) e registra um `atexit` (`flush`, prazo
  total `FLUSH_TIMEOUT=5s`) que espera por elas. Exposto como `flush_observability()`
  para flush manual antes de um `os._exit`/`sys.exit` abrupto.
- O modo automático reporta **só no sucesso** (chamadas que falham levantam antes
  do hook — não viram observation). Cache hit e o judge de guardrails
  (`_guarding`) são pulados.
- `capabilities` é normalizado (minúsculas, dedupe) e `tools` derivado das tool
  calls. Catálogo conhecido em `observability.KNOWN_CAPABILITIES`.

## Como validar

`tests/test_observability_auto.py` (detecção, env, auto-report, agrupamento por
`observability_session`). Backend: `npm run typecheck` + teste de ingestão e2e.

---
_Última verificação: jun/2026. Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
