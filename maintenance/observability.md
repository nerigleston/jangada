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
- **Nome do trace** (precedência): (1) `session(name=...)` explícito; (2) sem
  session, o **script de entrada** via `_entry_script_name()` (basename de
  `sys.argv[0]` sem extensão; descarta `__main__`/`python`/`pytest`/`-c`/`-m` em
  `_GENERIC_ENTRYPOINTS`); (3) na falta dele, o **método** (`complete`/`parse`/…).
  Nunca "(sem nome)". Ver `_default_trace_name`.
- **Tool calls/results no input**: `_summarize_input` (client.py) serializa
  `tool_call` com nome **e args** e `tool_result` com o **conteúdo** (marca `erro`
  se `is_error`), via `_compact` (teto `_TOOL_PART_MAX=2000` por parte, além do
  `_INPUT_MAX=20000` global). Antes eram só marcadores vazios — agora dá para
  auditar de onde veio cada número afirmado pelo modelo.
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
  - Campos adicionais já emitidos por `_build_observation` (observability.py):
    **`finishReason`** (motivo de parada), **`usageSource`**/**`usageEstimated`**
    (origem do usage e se foi estimado) e — quando dentro de um `use_prompt(...)` —
    **`promptName`**/**`promptVersion`** (ver abaixo). Ao mexer, casar com o backend.
  - Em embeddings, `output` contém o lote completo de vetores (`list[list[float]]`).
  - O `input` é montado no client (`_summarize_input`) a partir das `messages`
    (lista {role, content} em texto; trunca em ~20k chars). Passado ao
    `auto_report(..., input=...)`.
- [ ] **Prompt registry ligado ao trace**: `use_prompt(name, version)` (context
  manager, `contextvars`) marca o escopo; `_build_observation` grava
  `promptName`/`promptVersion` na observation ("qual prompt gerou isso"). É o que
  `PromptVersion.use()` (prompts.py) usa. Ver `maintenance/prompts.md`.
- [ ] **Feedback**: `feedback(trace_id, value, *, name="thumbs", comment=None, api_key=None, endpoint=None)`
  (⚠️ ordem: `value` é posicional; `name` é **keyword-only** com default `"thumbs"`)
  faz `POST {endpoint}/v1/feedback` `{traceId, name, value, comment?}` (best-effort,
  não levanta). Manter o shape em sincronia com o backend.
- [ ] Ao adicionar campo na observation: atualizar **os dois** (SDK
  `_build_observation` + backend `observationSchema` + Prisma + migration).

## Pontos sensíveis

- `startedAt` é derivado de `latency_ms` (agora − duração); sem isso, "agora".
- Falha de rede no SDK **não derruba a app** (envio em background, erros silenciados).
- **Modelo de envio = fila limitada + pool de workers** (NÃO é mais "uma thread por
  chamada"). `_enqueue` põe o payload numa `queue.Queue(maxsize=QUEUE_MAXSIZE=1000)`
  e cria threads daemon sob demanda até `MAX_WORKERS=4`. Fila cheia → **descarta e
  conta** (`_dropped`, exposto por `dropped_count()`; warn no 1º e a cada 100). Estado
  em `_pending`/`_busy`/`_workers` sob um `Condition`. NÃO existe mais `_inflight`.
- **Flush no encerramento**: um handler `atexit` (registrado no 1º enqueue) chama
  `flush()`, que espera `_pending` zerar com prazo total `FLUSH_TIMEOUT=5s` (não trava
  o shutdown). Exposto como `flush_observability()` (alias de `flush` no `__init__`)
  para flush manual antes de um `os._exit`/`sys.exit` abrupto.
- O modo automático reporta **sucesso E erro**: sucesso via `auto_report(...)`;
  falha (após esgotar retry/fallback) via `auto_report_error(...)` → observation com
  `status="ERROR"` e o texto do erro no campo `error` (nunca a chave de API). Plugado
  no `client.py` (`_report_error` em `_run`/`_arun`). Cache hit e o judge de
  guardrails (`_guarding`) continuam pulados.
- **Credenciais por escopo (1.11.0)**: `observability_session(api_key=, endpoint=)`
  põe `{api_key, endpoint?}` no `ContextVar` `_current_creds`; `auto_observability()`
  e `feedback()` consultam esse escopo **antes** do ambiente (e ligam sem a flag
  `JANGADA_OBSERVABILITY`). O `_Reporter` é criado no enqueue com a chave do escopo,
  então o worker em background não depende do contexto. Testes de mistura entre
  tenants interceptam `_enqueue` (não a fila: outro teste troca `_queue` e deixa
  workers presos nela).
- `capabilities` é normalizado (minúsculas, dedupe) e `tools` derivado das tool
  calls. Catálogo conhecido em `observability.KNOWN_CAPABILITIES`.

## Como validar

`tests/test_observability_auto.py` (detecção, env, auto-report, agrupamento por
`observability_session`). Backend: `npm run typecheck` + teste de ingestão e2e.

---
_Última verificação: 2026-09-27 — corrigido DRIFT guia↔código: (a) `feedback()` tem
assinatura `feedback(trace_id, value, *, name="thumbs", comment=None)` (value posicional,
name keyword-only); (b) envio é fila limitada + pool de workers (`QUEUE_MAXSIZE`/
`MAX_WORKERS`/`_dropped`/`dropped_count()`), não mais thread-por-chamada/`_inflight`;
(c) além de `auto_report` no sucesso, há `auto_report_error` (status="ERROR") no
`client.py`. Não há mudança de código nesta rodada — só o guia estava velho._

_Verificação anterior: 2026-09-05 — guia sincronizado com o código (adicionados
`finishReason`/`usageSource`/`usageEstimated`, prompt registry `use_prompt`→
`promptName`/`promptVersion`, e `feedback()`). Reverifique modelos, endpoints,
headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
