# Manutenção — Agentes (`agents.py`)

Guia interno: o que conferir nas fontes oficiais para manter `Agent`/`Squad`
em dia. Não vai para o repo público de docs.

## Agent Card (método `Agent.card`)

O `card()` segue o vocabulário do **Agent Card** do protocolo A2A. Quando for
revisar, conferir a spec atual:

- Spec oficial: https://a2a-protocol.org/latest/specification/ (e a versão
  fixada, ex. `/v0.3.0/specification/`).
- Repo: https://github.com/a2aproject/A2A (`docs/specification.md`).

Checar mudanças em:
- **Campos obrigatórios** do Agent Card (hoje: `name`, `description`, `version`,
  `url`, `skills`). Se a spec adicionar/renomear, refletir em `card()`.
- **`capabilities`**: hoje expomos `streaming`/`pushNotifications`. A spec também
  tem `stateTransitionHistory` — avaliar incluir.
- **`skills[]`**: a spec usa `id`, `name`, `description`, `tags`,
  `inputModes`/`outputModes`. O `card()` emite `id`/`name`/`description`/`tags` por
  tool; `parameters` (JSON Schema) **NÃO** vai no card (não existe em `AgentSkill`) —
  os **nomes** dos parâmetros da tool viram `tags` da skill (`sorted(properties)`).
  Checar se a spec passou a padronizar schema de entrada da skill.
- **`defaultInputModes`/`defaultOutputModes`**: hoje `text/plain`.

## Servidor A2A (`a2a.py`, extra `jangada[a2a]`)

`a2a.py` implementa o **transporte** A2A no binding JSON-RPC: `A2AHandler`
(lógica pura) + `build_a2a_app` (Starlette). Ao revisar, conferir na spec:

- **Nomes de método** JSON-RPC: hoje `message/send` e `message/stream`. Versões
  da spec já usaram outras formas (ex.: `a2a.SendMessage` no binding gRPC/proto).
  Se o binding JSON-RPC mudar os nomes, atualizar `handle_rpc`/`_dispatch`.
- **Path de descoberta**: hoje `/.well-known/agent.json`. A spec REST mais nova
  cita `/.well-known/a2a/agent-card` — avaliar servir os dois.
- **Eventos de stream**: hoje emitimos `task` + `status-update` (com `final`).
  A spec também tem `artifact-update` (`TaskArtifactUpdateEvent`) — incluir se
  precisarmos streamar artefatos, não só status.
- **`TaskState`**: usamos `working`/`completed`. A spec tem mais estados
  (`submitted`, `failed`, `canceled`, `input-required`, `rejected`,
  `auth-required`) — mapear conforme cobrirmos esses fluxos.
- Cobrimos: `message/send`, `message/stream`, `tasks/get`, `tasks/cancel`
  (tasks ficam em `_tasks` por id, em memória).
- **NÃO** cobrimos ainda: push notifications (`tasks/pushNotificationConfig/*`),
  `tasks/resubscribe`, autenticação/`securitySchemes` e assinatura do card
  (JCS/RFC 8785). Próximos passos se o A2A virar requisito de produção.

`a2a.py` importa Starlette **só dentro de `build_a2a_app`** (invariante de import
preguiçoso). Não importar no topo.

### Multi-tenant (resolver dinâmico)

`A2AHandler` aceita `agent` (fixo) **ou** `resolver(ctx)` (resolve o `Agent` por
request a partir do contexto). `build_a2a_app` monta o contexto via
`context_factory(request)` (default `request_context`: headers + `Authorization`).
Isolamento de histórico por `tenant_key(ctx)` → a chave do store vira
`tenant\x00contextId`. A lib **não** decodifica JWT (responsabilidade da app via
`context_factory`/`resolver`). Ao mexer no card de descoberta: com `resolver` e
sem contexto, `agent_card()` devolve um card estático (sem skills) — manter assim,
pois não há agente para inspecionar na descoberta.

### Gemini + TestClient (multi event loop)

O `TestClient` do Starlette usa um **event loop novo por request**. O cliente
async do `google-genai` (`client.aio`) prende seu httpx async ao **primeiro**
loop, então um 2º request com Gemini quebra com `RuntimeError: Event loop is
closed`. **Não é bug do A2A** — em produção (uvicorn, loop único persistente) o
servidor funciona. Por isso o teste de integração de continuidade dirige o
`A2AHandler` async direto (um só loop), não via `TestClient`. Se algum dia
quisermos robustez multi-loop, o caminho é recriar o `Client` do genai quando o
loop corrente mudar (custo: perde cache do client).

## Streaming (`Agent.astream`)

Decisão de design: as tool-calls são resolvidas via `acomplete` (não-stream) e
só a **resposta final** é streamada por `llm.astream`, porque o protocolo de
stream da lib emite texto, não `tool_calls`. Se um dia os adapters expuserem
deltas de tool-call no stream (OpenAI/Anthropic já mandam), dá para streamar
também os passos intermediários — revisar quando `providers/*.stream` evoluir.

## Tools assíncronas

`_exec_async` aguarda corrotinas (`inspect.isawaitable`); `_exec_sync` recusa
tool async com erro claro. Manter os dois em paridade ao mexer no laço.

## Teto de custo (`max_cost`, 1.17.0)

`Agent(max_cost=)` e `Squad(max_cost=)` limitam o gasto por execução usando o
`Completion.cost` que o client já calcula (`pricing.compute_cost`). Regras:

- Checagem **entre passos**, depois de cada `complete`/`acomplete`: se o total
  chegou ao teto e há `tool_calls` pendentes, o loop para sem executá-las
  (`AgentResult.stopped_by_budget`). Resposta final sem tools passa mesmo acima.
- Custo `None` (modelo sem preço) não conta. Se a tabela de preços mudar de
  formato, conferir que o teto continua somando o mesmo `cost` do `AgentResult`.
- Squad sequencial: cópia rasa do agente com `max_cost=min(próprio, restante)`.
  Hierárquico: o gerente recebe `_spent_by_others` (soma das delegações) e as
  delegações com o teto esgotado viram resultado de tool com a recusa.
- O que conferir nas outras libs ao revisar: Claude Agent SDK (`maxBudgetUsd`),
  Pydantic AI (`UsageLimits`), Mastra (`CostGuardProcessor`). Se algum padronizar
  orçamento por dia/usuário, avaliar um `Budget` no `LLM` (item 6 do backlog,
  parte ainda não feita) em vez de esticar o `max_cost` do agente.

## Agent Skills (`skills.py`, 1.21.0)

Fonte do formato: https://agentskills.io/specification (lida em 2026-12-11).
Spec aberta desde 18/12/2025, doada à Agentic AI Foundation.

O que conferir ao atualizar:
- **Campos do frontmatter**: `name` (1-64, `[a-z0-9-]`, sem hífen no início/fim/
  repetido, igual ao nome da pasta), `description` (1-1024), opcionais `license`,
  `compatibility` (até 500), `metadata` (mapa texto→texto) e `allowed-tools`
  (experimental, a lib só guarda). Se a spec mudar regra ou campo, ajuste
  `Skill.__post_init__`/`from_markdown` e o `src/skills.ts` juntos.
- **Parser de YAML próprio** (sem PyYAML, para não criar dependência): cobre
  escalares, aspas, blocos `|`/`>` e um nível de mapa. Se skills reais usarem
  algo além disso (listas, âncoras), avalie aceitar PyYAML como opcional.
- **Carregamento progressivo**: catálogo no system prompt, `load_skill(name)`
  devolve o corpo + lista de arquivos, `load_skill(name, file=...)` lê um arquivo.
  Validador de referência: `skills-ref validate` (github.com/agentskills/agentskills).
- **Segurança**: só leitura de texto, dentro da pasta (resolve + `is_relative_to`
  no Python; `realpath` + prefixo no TS). Nunca executar `scripts/`; isso exigiria
  sandbox (item 17 do `tendencias.md`).
- **TS**: núcleo sem disco (`Skill.fromMarkdown` + `files`); leitura de pasta em
  `jangada-ai/node` (`loadSkills`, `skillFromDir`).

## Prazo por tool call (`tool_timeout`, 1.27.0)

`Agent(tool_timeout=)` (segundos) põe prazo em cada tool call (function e MCP);
estouro vira tool_result de erro e o loop segue. Detalhes de implementação e
paridade TS em [tool-timeout.md](tool-timeout.md). O `Squad` copia o agente com
`copy.copy`, então o prazo vai junto.

## Prazo por tool e `Tool` pronto no Agent (1.28.0)

`to_tool(fn, timeout=)` grava `Tool.timeout`; o `Agent` guarda em `_timeouts` e o
`_prazo(nome)` escolhe esse antes do `tool_timeout`. Na mesma versão o `Agent`
passou a executar um `Tool` pronto pela `func` (antes, `Agent(tools=[to_tool(f,
strict=True)])` e `Agent(tools=[tavily_search()])` falhavam com "'Tool' object is
not callable"). Detalhes em [tool-timeout.md](tool-timeout.md).

## Prazo da execução inteira (1.29.0)

`Agent(run_timeout=)` limita modelo + tools de `run`/`arun`/`astream` e devolve
`AgentResult.stopped_by_timeout`. Detalhes e paridade TS em
[run-timeout.md](run-timeout.md).

## Prazo do time (1.30.0)

`Squad(run_timeout=)` (TS: `runTimeoutMs`) limita o time inteiro e devolve
`SquadResult.stopped_by_timeout`. Cada agente roda com uma cópia rasa que recebe o
menor entre o prazo dele e o que sobrou (`Squad._with_deadline`, combinado ao teto
de custo em `Squad._limits`). Detalhes em [run-timeout.md](run-timeout.md).

## Aprovação com resposta (1.31.0)

`on_tool_call` aceita `ToolDenied(message)` e `ToolApproved(override_args=)` além de
`False`. Detalhes e decisões em `maintenance/tool-approval.md`.
