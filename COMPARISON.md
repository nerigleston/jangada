# jangada vs LangChain / LangSmith / CrewAI

Comparativo honesto do ecossistema **jangada** (a lib + a plataforma de
observability própria: backend Hono/Lambda + frontend React) contra as
referências do mercado. A ideia não é vender — é deixar claro **onde a jangada
ganha, onde perde e quando escolher cada uma**.

> **Mapa dos concorrentes** — a jangada tem um **ecossistema** (lib + plataforma
> de observability própria), então a comparação justa é contra o **ecossistema
> LangChain**, que junta os dois produtos da mesma empresa:
> - **LangChain + LangSmith** ≈ a **lib** (abstração) **+** a **observability**
>   (traces, custo, evals). LangSmith é a camada de observability/eval do LangChain.
> - **CrewAI** ≈ a **orquestração de agentes** (Flow/Graph + `run_agent` MCP).

---

## TL;DR

| Eixo | jangada (lib + observability própria) | LangChain + LangSmith | CrewAI |
|---|---|---|---|
| Foco | camada fina, trocar provider sem mudar código + observability SaaS própria (login + token) | framework amplo "tudo" + observability/eval SaaS | agentes por papéis (crews) |
| Superfície de API | pequena e estável (`Message`/`Completion`) | enorme, muda rápido | média |
| Curva de aprendizado | baixa | alta | média |
| Integrações prontas | 4 providers + essenciais | **centenas** | dezenas |
| Observability | **própria** (SaaS da jangada, login + token) | **LangSmith** — maduríssima (SaaS) | via terceiros |
| Multimodal nativo | vision, áudio, docs, detecção | via integrações | limitado |
| MCP | **cliente completo** (todos primitivos) + nativo | parcial/plugins | parcial |
| Maturidade/comunidade | nova, pequena | **gigante** | grande |
| Lock-in | baixo (SDKs oficiais por baixo) | médio (framework + SaaS) | médio |

---

# Ecossistema jangada vs Ecossistema LangChain (LangChain + LangSmith)

LangChain (framework) e LangSmith (observability/eval) são do **mesmo time** e
pensados pra andar juntos. Por isso comparo o **stack inteiro** da jangada (lib +
plataforma própria) contra os dois. Abaixo, primeiro a **lib** (vs LangChain),
depois a **observability** (vs LangSmith).

## 1. jangada (lib) vs LangChain

**O que a jangada faz melhor**
- ✅ **Abstração que não vaza.** Fora dos adapters só circula `Message`/`Completion`; o objeto nativo fica em `.raw`. LangChain expõe muito mais conceitos (Runnables, LCEL, dezenas de classes) — poderoso, porém com mais superfície pra quebrar.
- ✅ **Troca real de provider/modelo sem mudar código**, com normalização **por modelo** (gpt-5 sem `temperature`, gemini-3.x `thinking_level`, etc.). LangChain abstrai providers, mas quirks de modelo costumam vazar pro seu código.
- ✅ **Retry + fallback + erros normalizados** embutidos no core, não como add-on.
- ✅ **Custo na resposta** (`Completion.cost`) sem plataforma externa.
- ✅ **Superfície mínima e estável** — menos churn de API entre versões.
- ✅ **Imports preguiçosos**: `import jangada_ai` funciona sem nenhum SDK; você instala só o extra que usa.

**Onde o LangChain ganha**
- ❌ **Ecossistema gigante**: centenas de integrações (vector stores, loaders, ferramentas, modelos), comunidade enorme, muito exemplo/tutorial.
- ❌ **LCEL / composição** muito expressiva pra pipelines complexos.
- ❌ **Maturidade**: anos de produção, mais edge cases cobertos.
- ❌ **LangGraph** (orquestração de agentes com estado) é mais completo que Flow/Graph hoje.

**Resumo:** a jangada é a escolha de quem quer **leveza, previsibilidade e trocar de
provider sem dor**. LangChain é a escolha de quem quer **um canivete-suíço com
tudo já integrado** e topa a complexidade que vem junto.

---

## 2. Observability (plataforma da jangada) vs LangSmith

A jangada oferece a observability como **SaaS gerenciado, hospedado na própria
infra da jangada** (AWS) — o **mesmo modelo do LangSmith**. O usuário **só faz
login** (Cognito), cria uma organização/projeto, **pega o token** (`LOBS_API_KEY`)
e aponta o SDK (`Observability`/`Trace`) pro endpoint da jangada. Não precisa
subir nada: backend multi-tenant (Hono + AWS Lambda, orgs N:N, projetos, API keys
com hash) + **dashboard React** (Vite + TanStack Query + Cognito). Os **traces**
agrupam as chamadas de uma request em **observations** (o "lote").

> Ou seja: para o cliente é zero-infra, exatamente como o LangSmith. A diferença
> não é "dados na sua nuvem" — é **integração com a lib** e **simplicidade**.

**Vantagens vs LangSmith**
- ✅ **Onboarding trivial**: cria projeto no dashboard, pega o token, pluga no `.env`. Sem subir nada.
- ✅ **Integração nativa com a lib** — custo/tokens/latência já saem normalizados de cada `Completion`; o `Trace` casa 1:1 com os fluxos da jangada.
- ✅ **Modelo de dados enxuto e direto** (trace = lote → observations), fácil de entender, sem o peso conceitual do LangSmith.
- ✅ **Multi-tenant de verdade** (orgs, membros, projetos, API keys) — pensado pra ser produto.
- ✅ **Um só fornecedor** lib + observability, igual LangChain+LangSmith — só que mais leve.

**Onde o LangSmith ganha**
- ❌ **Maturidade de produto**: datasets, **avaliações/evals**, **playground**, prompt hub, comparações A/B, anotação humana — anos de features que a plataforma da jangada ainda não tem.
- ❌ **Tracing automático** de cadeias complexas; o da jangada é **explícito** (você cria o `Trace` e dá `log`).
- ❌ **Ecossistema/integração** com LangChain/LangGraph fora da caixa, e comunidade muito maior.
- ❌ **Escala e confiabilidade comprovadas** em produção por muito tempo.

**Resumo:** as duas são **SaaS hospedados pelo fornecedor** (jangada / LangChain).
A da jangada ganha em **simplicidade e integração com a própria lib**; o LangSmith
ganha em **maturidade (evals, playground, datasets) e ecossistema**. O gap mais
estratégico a fechar é **evals + playground** — é onde o LangSmith mais brilha.

---

# jangada vs CrewAI (orquestração de agentes)

## Orquestração (Flow / Graph / `run_agent` MCP) vs CrewAI

**O que a jangada oferece**
- `Flow` (sequencial) e `Graph` (condicional + paralelo, async-core), ambos agregando custo/tokens.
- `run_agent` — loop de tool calling **provider-agnóstico** sobre MCP (já validado contra servidor de produção).
- **MCP completo** (`MCPClient`): tools, resources, prompts, roots, **sampling**, elicitation, logging.

**Vantagens da jangada**
- ✅ **Agnóstica de provider** no loop de agente (mesmo código nos 4).
- ✅ **MCP de primeira classe** — conecta em qualquer servidor MCP; CrewAI tem suporte mais parcial.
- ✅ **Sem opinião pesada**: você monta o fluxo, não precisa adotar o paradigma "crew/role".

**Onde o CrewAI ganha**
- ❌ **Abstração de agentes por papéis** (agents, tasks, crews, processos hierárquicos/sequenciais) pronta — ótimo pra multi-agente colaborativo.
- ❌ **Memória, delegação entre agentes, planejamento** mais elaborados.
- ❌ **Comunidade e exemplos** de casos multi-agente.

**Resumo:** a jangada cobre o **agente single-loop com tools/MCP** muito bem e de
forma portável. CrewAI é mais forte quando você quer **vários agentes com papéis
colaborando** com abstrações prontas. Não são exatamente a mesma coisa — a
jangada é "infra de agente", o CrewAI é "framework de time de agentes".

---

## Contras gerais da jangada (sendo justo)

- **Comunidade pequena / projeto novo** — menos exemplos, menos "stackoverflow", menos plugins de terceiros.
- **Poucas integrações** comparado ao LangChain (4 providers, 2 vector stores) — de propósito (leveza), mas é uma limitação real.
- **Faltam evals/playground** na observability (o LangSmith brilha aí).
- **Orquestração multi-agente** ainda é mais simples que LangGraph/CrewAI.
- **Observability ainda sem evals/playground/datasets** (o LangSmith brilha aí).

## Vantagens gerais da jangada

- **Leveza e previsibilidade** — superfície pequena, API estável, sem dependências pesadas no core.
- **Trocar provider/modelo sem mudar código** — a tese, honrada em cada feature.
- **Multimodal + RAG + MCP + tools** numa só lib coerente.
- **Observability própria** (SaaS) — onboarding por token e integração nativa com a lib.
- **Disciplina de qualidade** — `maintenance/` (verificar na fonte) + testes de integração reais que pegam drift de modelo/preço.
- **Lock-in baixo** — SDKs oficiais por baixo; sair é fácil.

---

## Quando escolher cada um

| Você quer... | Escolha |
|---|---|
| Trocar de provider/modelo sem reescrever, com leveza | **jangada** |
| "Tudo já integrado" + observability SaaS madura (evals/playground), zero infra | **LangChain + LangSmith** |
| Observability **simples**, por token, integrada à lib jangada | **jangada (plataforma própria)** |
| Time de **vários agentes por papéis** colaborando | **CrewAI** |
| Agente single-loop **portável** com MCP de primeira classe | **jangada (`run_agent`)** |

**Conclusão honesta:** a jangada não tenta ser "o LangChain brasileiro" — ela
escolhe **fazer pouca coisa muito bem** (trocar provider sem dor, multimodal,
MCP, observability própria). Para quem valoriza **leveza, previsibilidade e
propriedade dos dados**, é uma escolha forte. Para quem precisa de **ecossistema
gigante, evals maduros ou multi-agente colaborativo pronto**, as outras ainda
lideram — e esse é o roadmap natural de evolução.
