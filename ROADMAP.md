# ROADMAP — fechando os gaps vs LangChain / LangSmith / CrewAI

Os gaps apontados no [COMPARISON.md](COMPARISON.md) **não** exigem reescrever a
jangada. A sacada: a lib **já tem as peças-chave** — `run_agent` (loop de agente),
`Graph` (wiring), `RAG` (embeddings + vector store), a **própria lib** (motor de
geração/eval) e o `template.py` (`{{ }}`). Fechar os gaps é **compor** o que existe
e adicionar o que falta como **módulo/extra opcional** — o core (`import
jangada_ai`) continua fino, sem dependência pesada.

Princípio: **não copiar a complexidade deles** (LCEL, grafos gigantes). Pegar o
valor, manter a leveza.

---

## Tema A — Exemplos, tutoriais e comunidade
**Esforço: baixo · Prioridade: ALTA (faça primeiro)**

O gap mais barato e de maior ROI. Você já tem **casos reais prontos** (extração de
nota fiscal no `aplication-test`, agente contra o egestor via MCP) — é empacotar.

- **Cookbook** (`examples/cookbook/`): receitas end-to-end rodáveis, cada uma =
  script + `.md` curto. Sugestões: extração de nota fiscal (vision+parse), chatbot
  RAG, agente MCP, fallback multi-provider, transcrição+resumo, detecção de objetos.
- **Tutoriais progressivos** (`docs/tutorials/`): "do zero ao primeiro fallback",
  "RAG em 20 linhas", "agente MCP do zero", "structured output sem dor".
- **Notebooks Colab** (1 clique) — derruba a fricção de onboarding.
- **Case studies reais**: virar o caso da nota fiscal e o do egestor em posts.
- **llms-full.txt** já existe → divulgar como onboarding assistido por IA.
- **Comunidade**: GitHub Discussions, alguns posts (dev.to/Medium), showcase no README.

> Por que é fácil: o conteúdo já existe espalhado nos teus projetos. Falta curar e publicar.

---

## Tema B — Orquestração (vs LCEL / LangGraph / CrewAI)

Tudo isso cabe num módulo opcional **`jangada_ai.agents`** (ou `orchestrate`),
construído sobre `Flow`/`Graph`/`run_agent`/`RAG`.

### B1 — Composição expressiva (vs LCEL) · médio · MÉDIA
**Não copie o LCEL** (é complexo e vai contra a tese). Em vez disso, **enriqueça o
`Flow`** com os tipos de step que faltam:
- `FnStep(fn)` — transform Python arbitrário entre chamadas (não só template).
- `MapStep` — roda o mesmo step sobre uma lista (batch).
- `ParallelStep` — steps concorrentes (o `Graph` já faz; trazer a ergonomia pro `Flow`).
- Steps **tipados**: a saída Pydantic de um passo alimenta o próximo.

Resultado: pipelines expressivos, **mas Pythônicos** (funções + `Flow`), sem DSL nova.

### B2 — Graph com estado (vs LangGraph) · médio-alto · MÉDIA
O `Graph` já tem nós, paralelo e roteamento condicional. Falta o que dá poder ao
LangGraph:
- **Estado compartilhado tipado** — um Pydantic `State` que passa por todos os nós
  com "reducers" pra acumular, em vez do `ctx` de strings de hoje.
- **Ciclos/loops** — um nó poder rotear **de volta** (essencial p/ agentes); hoje o
  `route` é só pra frente.
- **Checkpoint/resume** — persistir o estado entre nós. Casa **perfeito com o backend
  de observability** (guarda o state lá) e habilita human-in-the-loop.
- **Interrupts** — pausar pra input humano; conecta com a **elicitation do MCP** que
  você já implementou.

### B3 — Agentes por papéis + memória + delegação (vs CrewAI) · ✅ FEITO (v1)
Entregue em `jangada_ai/agents.py` (`Agent`, `Squad` sequencial/hierárquico,
`RAGMemory`, `plan`). Veja [docs/agents.md](docs/agents.md). O orquestrador se
chama **`Squad`** (não "crew" — para não remeter ao CrewAI).

**Tudo compõe peças existentes** — não precisa de infra nova:
- **`Agent`**: wrapper fino sobre `run_agent` — `Agent(llm, role, goal, tools/mcp, memory)`.
- **`Crew`/`Team`**: orquestra vários `Agent` num processo (sequencial = handoff;
  hierárquico = um "manager" que delega). Usa o **`Graph`** por baixo pro wiring.
- **Memória**: curto prazo = histórico (já tem); **longo prazo = RAG** (você JÁ tem
  embeddings + `vector_store`). Memória do agente = RAG sobre interações passadas.
- **Delegação**: o manager tem "tools" que são "perguntar ao Agent X" → vira o
  `run_agent` do sub-agente.
- **Planejamento**: um passo *planner* = uma chamada `parse()` que decompõe a meta
  numa lista de tasks (Pydantic), e a `Crew` executa.

> Insight: multi-agente = `run_agent` + `Graph` + `RAG`. As 3 peças já existem; é
> um módulo de **composição**, não de infra nova.

---

## Tema C — Observability: evals, playground, datasets
**Esforço: médio-alto · Prioridade: ALTA estratégica**

É onde o LangSmith mais brilha — e onde a **jangada está unicamente posicionada**,
porque **a própria lib é o motor de eval** (LLM-as-judge = um `parse()`; rodar um
dataset = um loop de `complete`). O LangSmith teve que construir um runner; você já tem.

**Backend** (Prisma + Hono, reusa o multi-tenant que já existe):
- **Datasets**: modelos `Dataset` + `DatasetItem` (input, expected). CRUD.
- **Evals**: `EvalRun` + `Score`. Roda o dataset por um modelo **via a lib jangada** e
  pontua com evaluators: exact-match, heurística e **LLM-as-judge** (um `LLM.parse`
  com schema nota+justificativa). Guarda scores e compara runs.
- **Prompt management / hub**: versionar templates `{{ }}` (o engine já existe).

**Frontend** (já tem Vite/React + TanStack Query):
- **Playground**: testar um prompt em **vários providers/modelos lado a lado**, com
  custo — roda pela lib (proxy no backend). Isso é **o pitch da jangada (trocar
  provider) virado em produto** — diferencial que o LangSmith não tem tão natural.
- Telas de dataset, comparação de eval runs e o prompt hub.

> Por que ganha aqui: eval + playground saem quase "de graça" reusando a lib.
> É o gap mais estratégico a fechar, e o que melhor explora a vantagem da jangada.

---

## Sequência sugerida

1. **Tema A** (exemplos/tutoriais) — rápido, destrava adoção imediata.
2. **Tema C** (evals/playground) — fecha o maior gap do LangSmith usando a lib como
   vantagem; transforma a observability em produto competitivo.
3. **Tema B** — B3 (agentes compondo `run_agent`+`RAG`+`Graph`) e B2 (estado no
   `Graph`) quando precisar de fluxos multi-agente / com estado.

**Filtro de identidade (não negociável):** cada coisa nova entra como módulo/extra
opcional; nada de dependência pesada no core. A jangada continua "faz pouca coisa
muito bem" — só que com mais alcance.
