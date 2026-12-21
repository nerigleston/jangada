# Agentes e times

A jangada traz uma camada leve de **orquestração multi-agente** — `Agent` e
`Squad` — construída sobre o que já existe (tool calling, MCP, RAG). Sem
dependência nova: é Python puro compondo a própria lib.

## Agent — um agente com papel e ferramentas

Um `Agent` é um LLM com **papel/objetivo**, opcionalmente com **tools** (funções
que ele executa) e **memória**. Ele roda o loop de tool calling sozinho até a
resposta final.

```python
from jangada_ai import LLM, Agent

def clima(cidade: str) -> str:
    "Retorna o clima de uma cidade."
    return f"ensolarado em {cidade}, 28°C"

meteoro = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="Meteorologista",
    goal="informar o clima de forma clara",
    tools=[clima],
)

res = meteoro.run("Como está o clima em Recife?")
print(res.text)          # o modelo chamou clima("Recife") e respondeu
print(res.cost, res.usage, res.iterations)
```

- `tools=` são **callables** — a função é executada localmente quando o modelo a
  chama, e o resultado volta pro modelo. Podem ser **síncronas** (`def`) ou
  **assíncronas** (`async def`): tools `async def` são aguardadas no laço de
  `arun`. No `run` (síncrono) só use tools síncronas — uma tool async vira um
  resultado de erro orientando a usar `arun`.
- Para um servidor **MCP**, passe `mcp_client=MCPClient(...)` e use **`arun`**
  (async): o agente lista as tools do servidor e as usa junto das suas.
  `mcp_allowed_tools=[...]` restringe quais tools do MCP ficam visíveis.
  `mcp_tools_cache=[...]` pula o `list_tools()` (e o round-trip) toda vez que
  `arun`/`astream` roda — liste uma vez com `await mcp_tools(mcp_client)` e
  passe aqui; sem isso, cada chamada relista as tools do zero.
  `mcp_allowed_tools` continua sendo aplicado por cima de `mcp_tools_cache`
  (filtra a lista já pronta), então dá pra listar sem filtro e restringir
  por instância de `Agent`.
- **`AgentResult.stopped_by_limit`**: `True` quando o loop parou por bater em
  `max_iterations` com `tool_calls` ainda pendentes — nesse caso `text`/
  `messages` NÃO são a resposta final do modelo, são o último passo do loop
  (um `UserWarning` também é emitido). `False` quando o modelo parou de pedir
  tool por conta própria.
- **`on_tool_call`/`on_tool_result`**: callbacks (sync no `run`; sync ou async
  no `arun`) que correm a cada tool call (function ou MCP). `on_tool_call`
  devolvendo `False` **veta** a chamada (o modelo recebe um `tool_result` de
  erro, sem a tool executar). `AgentResult.tool_trace` traz `{"call",
  "result", "is_error"}` de todas as chamadas do turno.

```python
def confirma(call):
    return call.name != "apagar_tudo"   # veta essa tool específica

agente = Agent(llm, role="Operador", tools=[apagar_tudo, listar],
               on_tool_call=confirma, on_tool_result=lambda c, r: print(c.name, r.is_error))
res = agente.run("Liste e apague tudo")
print(res.tool_trace)   # [{"call": ToolCall(...), "result": "...", "is_error": True/False}, ...]
```

```python
async with MCPClient("https://seu-mcp/mcp/") as mcp:
    agente = Agent(llm, role="Operador", mcp_client=mcp)
    print((await agente.arun("Liste os produtos")).text)
```

### Aprovar, negar com motivo ou corrigir os argumentos (`ToolApproved`/`ToolDenied`)

Além de `False`, o `on_tool_call` pode devolver:

- **`ToolDenied("motivo")`**: veta a chamada e manda o motivo ao modelo como
  `tool_result` de erro. O modelo sabe por que foi negado e pode pedir outra coisa
  ou explicar ao usuário. `False` continua valendo, com a mensagem padrão.
- **`ToolApproved(override_args={...})`**: executa a tool com outros argumentos
  (ex.: o usuário corrigiu o valor antes de aprovar). Sem `override_args`, roda com
  os argumentos do modelo, igual a devolver `True`/`None`.

Vale para function tools e tools MCP, no `run`, `arun`, `astream` e no `run_agent`
do MCP. O `tool_trace` guarda o pedido original do modelo; o `on_tool_result`
recebe a chamada executada (com os argumentos trocados). É o mesmo modelo de
`ToolApproved`/`ToolDenied` do Pydantic AI, aqui sem pausar a execução: a decisão
sai do callback (um `input()`, uma regra de negócio, uma consulta ao banco).

```python
from jangada_ai import LLM, Agent, ToolApproved, ToolDenied

LIMITE = 100.0


def transferir(valor: float, destino: str) -> str:
    """Transfere um valor (em reais) para a conta de destino."""
    return f"transferidos R$ {valor:.2f} para {destino}"


def aprovar(call):
    if call.name != "transferir":
        return True
    valor = float(call.args.get("valor", 0))
    if valor <= LIMITE:
        return True
    resposta = input(f"Transferir R$ {valor:.2f}? [s/n/novo valor] ").strip().lower()
    if resposta == "s":
        return ToolApproved()
    if resposta.replace(".", "", 1).isdigit():
        return ToolApproved(override_args={**call.args, "valor": float(resposta)})
    return ToolDenied(f"o usuário não aprovou a transferência de R$ {valor:.2f}")


llm = LLM("openai", "gpt-4o-mini")
agente = Agent(llm, role="Assistente financeiro", tools=[transferir], on_tool_call=aprovar)
res = agente.run("Transfira 250 reais para a conta 123")
print(res.text)
print(res.tool_trace[0]["call"].args, res.tool_trace[0]["result"])
```

No TypeScript: `new ToolApproved({ overrideArgs })` e `new ToolDenied("motivo")`,
devolvidos pelo `onToolCall` do `Agent` e do `runAgent`.

## Conversa multi-turno (`history=`)

`run`/`arun` aceitam um `history` de turnos anteriores (`list[Message]`) — eles
entram **antes** da nova tarefa, dando continuidade fiel ao diálogo. O
`AgentResult.messages` devolve o histórico completo daquele turno, que você pode
**persistir** (ex.: numa tabela por `conversation_id`) e reinjetar no próximo:

```python
from jangada_ai.message import Message

historico = [
    Message("user", "Quanto gastei em maio?"),
    Message("assistant", "R$ 3.200 em maio."),
]
res = await agente.arun("E no mês anterior?", history=historico)
# guarde res.messages (ou só os pares user/assistant) para o próximo turno
```

> Diferente de um *checkpointer* que serializa o estado inteiro do grafo, aqui o
> histórico é **explícito**: você decide o que persistir e reinjetar. Para
> recall semântico (e não turn-by-turn), use `RAGMemory` (abaixo) — os dois
> compõem.

## Streaming da resposta (`astream`)

`astream` emite a **resposta final** token-a-token. As tool-calls (function tools
e MCP) são resolvidas internamente antes — o protocolo de stream não expõe
`tool_calls`, então não há streaming *durante* a fase de ferramentas; quando o
agente chega à resposta final, ela sai incremental. Sem tools, streama direto.

```python
async for token in agente.astream("Resuma meus gastos do mês"):
    print(token, end="", flush=True)
```

## Agent Card (descoberta / A2A)

`card()` devolve metadados descobríveis do agente no vocabulário do **Agent Card**
do protocolo [A2A](https://a2a-protocol.org) (`name`, `description`, `version`,
`url`, `capabilities`, `skills`):

```python
sofia = Agent(llm, role="Sofia", goal="assistente financeira", tools=[buscar])
sofia.card(url="https://app.exemplo/agents/sofia", version="1.0.0")
# {"name": "Sofia", "capabilities": {"streaming": True, ...},
#  "skills": [{"id": "buscar", "description": "...", "parameters": {...}}], ...}
```

## Servidor A2A (transporte HTTP/JSON-RPC) — `jangada[a2a]`

O extra `jangada[a2a]` expõe um (ou vários) `Agent` como um **servidor A2A** de
verdade, falando o binding JSON-RPC do protocolo: descoberta do Agent Card,
`message/send` (síncrono) e `message/stream` (SSE), com **continuidade por
`contextId`** (o histórico de cada conversa é mantido e reinjetado).

```python
from jangada_ai import LLM, Agent
from jangada_ai.a2a import A2AHandler, build_a2a_app

sofia = Agent(LLM("openai", "gpt-4o-mini"), role="Sofia", goal="finanças", tools=[buscar])
app = build_a2a_app(A2AHandler(sofia, url="https://app.exemplo/a2a"))
# app é um ASGI Starlette — sirva com uvicorn:  uvicorn modulo:app
```

Rotas servidas:

| Rota | O quê |
|------|-------|
| `GET /.well-known/agent-card.json` (e o legado `/.well-known/agent.json`) | Agent Card do agente principal |
| `GET /agents` | catálogo (lista de Agent Cards) |
| `POST /` | JSON-RPC `message/send` (JSON), `message/stream` (SSE), `tasks/get`, `tasks/cancel` |
| `POST /agents/{name}` | idem, para um agente específico do catálogo |

Para um time descobrível, passe uma lista: `build_a2a_app([sofia_h, orcamento_h])`.
A **lógica do protocolo** vive em `A2AHandler` (Python puro, testável sem rede); o
servidor ASGI importa Starlette só aqui. O histórico fica em memória por padrão —
passe `A2AHandler(agent, store=meu_dict)` para plugar persistência.

### Multi-tenant: agente resolvido por request

Em vez de um agente fixo, passe um **`resolver`** que recebe o **contexto da
requisição** (headers/auth) e devolve o `Agent` certo para aquele request — útil
quando o agente é montado por tenant (ex.: tools com closure no `tenant_id` do
JWT). Com `tenant_key`, o histórico fica **isolado por tenant**.

```python
def resolver(ctx):                       # ctx = {"headers": {...}, "auth": "Bearer ..."}
    tenant = (ctx.get("auth") or "").removeprefix("Bearer ")
    return build_sofia(tenant_id=tenant)

handler = A2AHandler(resolver=resolver, name="Sofia",
                     tenant_key=lambda c: c.get("auth", ""))
app = build_a2a_app(handler)             # extrai o contexto do request por padrão
```

Tudo é opcional (o modo fixo `A2AHandler(agent)` segue igual). Os parâmetros:
`resolver` (exclui `agent`), `name` (obrigatório com `resolver`), `description`,
`tenant_key` (isola histórico), e `context_factory=` no `build_a2a_app` (como
montar o contexto a partir do `Request` — troque para validar/decodificar o JWT).
A lib **não** decodifica JWT: o contexto traz os headers crus e o `Authorization`.

## Memória de longo prazo (RAG)

`RAGMemory` dá ao agente memória persistente sobre um `RAG`: antes de responder
ele **recupera** o que é relevante; depois, **guarda** o que aconteceu.

```python
from jangada_ai import LLM, Agent, RAGMemory
from jangada_ai.rag import RAG, InMemoryVectorStore

rag = RAG(LLM("openai", "text-embedding-3-small"), InMemoryVectorStore())
agente = Agent(llm, role="Suporte", memory=RAGMemory(rag, k=3))
```

## Teto de custo (`max_cost`)

`max_cost` (em US$) limita o gasto de uma execução do agente. Depois de cada
chamada ao modelo a lib soma o custo; se o total chegou ao teto e o modelo ainda
pediu tools, o loop para **sem executá-las** e o resultado volta com
`stopped_by_budget=True` (e um `UserWarning`). Vale para `run`, `arun` e
`astream`.

```python
from jangada_ai import LLM, Agent

def buscar(termo: str) -> str:
    "Busca um termo na base interna."
    return f"3 resultados para {termo}"

agente = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="Pesquisador",
    tools=[buscar],
    max_cost=0.05,          # no máximo ~5 centavos de dólar por execução
)

res = agente.run("Levante tudo o que houver sobre jangadas")
if res.stopped_by_budget:
    print(f"parou no teto: gastou US$ {res.cost:.4f}")
else:
    print(res.text)
```

- A checagem acontece **entre passos**: o custo de uma chamada só é conhecido
  depois dela, então o total pode passar do teto pelo valor de uma chamada.
- Se a resposta final do modelo (sem tools pendentes) passar do teto, ela é
  devolvida normalmente: `stopped_by_budget` só marca quando havia trabalho
  pendente.
- Chamadas de modelo sem preço na tabela (`cost_complete=False`) não contam.
  Os preços são aproximados; use o teto como proteção contra loop caro, não
  como controle de cobrança.
- `stopped_by_limit` continua indicando `max_iterations`; os dois campos não
  ficam `True` ao mesmo tempo.

## Uma tool por passo (`parallel_tool_calls`)

Com `parallel_tool_calls=False` o agente pede ao modelo no máximo uma tool call
por passo. Use quando a ordem importa: a segunda tool precisa do resultado da
primeira, ou a tool altera dados e você quer uma ação de cada vez.

```python
from jangada_ai import LLM, Agent

def buscar_cliente(nome: str) -> str:
    "Retorna o id do cliente pelo nome."
    return "c-42"

def pedidos_do_cliente(cliente_id: str) -> str:
    "Lista os pedidos de um cliente pelo id."
    return "pedido 1001: entregue"

agente = Agent(
    LLM("anthropic", "claude-sonnet-4-6"),
    role="Atendente",
    tools=[buscar_cliente, pedidos_do_cliente],
    parallel_tool_calls=False,
)
print(agente.run("Qual o status do último pedido da Maria?").text)
```

O padrão (`None`) mantém o comportamento do provider. A tradução por provider
está em [Tools](tools.md#uma-tool-call-por-vez-parallel_tool_calls); no Gemini,
Bedrock e Ollama o parâmetro é descartado. O `run_agent` do MCP aceita o mesmo
parâmetro.

## Prazo por tool (`tool_timeout`)

`tool_timeout` (em segundos) limita quanto tempo cada tool call pode levar. Se a
tool não termina no prazo, o modelo recebe um tool_result de erro ("excedeu o
prazo") e o loop segue, como acontece com qualquer erro de tool: o modelo pode
tentar outro caminho ou responder com o que já tem. Vale para function tools e
tools de MCP, em `run`, `arun` e `astream`.

```python
import time

from jangada_ai import LLM, Agent

def consultar_estoque(sku: str) -> str:
    "Consulta o estoque de um produto no ERP."
    time.sleep(30)  # ERP fora do ar: a chamada fica pendurada
    return "12 unidades"

agente = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="Atendente",
    tools=[consultar_estoque],
    tool_timeout=5,          # cada tool call tem até 5 segundos
)

res = agente.run("Tem o SKU A-100 em estoque?")
for passo in res.tool_trace:
    print(passo["call"].name, passo["is_error"], passo["result"])
# consultar_estoque True tool consultar_estoque excedeu o prazo de 5s (tool_timeout) e foi interrompida
print(res.text)
```

- Tool async e chamada MCP são **canceladas** no estouro.
- Tool sync roda numa thread com prazo: a lib para de esperar, mas o Python não
  mata a thread, então ela termina sozinha e efeitos colaterais (gravar no banco,
  enviar e-mail) podem acontecer depois que o modelo já recebeu o erro. Para tool
  que altera dados, prefira prazo no próprio cliente HTTP/banco.
- Um `TimeoutError` levantado pela própria tool continua sendo um erro comum
  (`erro ao executar ...`), não um estouro de prazo.
- `on_tool_result` e o `tool_trace` recebem o erro (`is_error=True`).
- `None` (padrão) mantém o comportamento sem prazo. Valor zero ou negativo levanta
  `ValueError`.
- No TypeScript o parâmetro é `toolTimeoutMs`, em milissegundos, e a tool recebe
  `ctx.signal`, abortado no estouro.

### Prazo próprio de uma tool (`to_tool(fn, timeout=...)`)

Quando uma tool precisa de prazo diferente das outras (um relatório pesado, uma
consulta que deveria ser instantânea), dê a ela o próprio prazo com
`to_tool(fn, timeout=...)`, em segundos. Ele vence o `tool_timeout` do agente,
para mais ou para menos; as tools sem prazo próprio seguem com o do agente.

```python
import time

from jangada_ai import LLM, Agent
from jangada_ai.tools import to_tool

def consultar_estoque(sku: str) -> str:
    "Consulta o estoque de um produto no ERP."
    time.sleep(30)  # ERP fora do ar: a chamada fica pendurada
    return "12 unidades"

def gerar_relatorio(mes: str) -> str:
    "Gera o relatório de vendas do mês (demora cerca de 40 segundos)."
    return f"relatório de {mes}: 1.240 pedidos"

agente = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="Atendente",
    tools=[
        consultar_estoque,                          # usa o tool_timeout (5s)
        to_tool(gerar_relatorio, timeout=60),       # prazo próprio: 60s
    ],
    tool_timeout=5,
)

res = agente.run("Tem o SKU A-100 em estoque?")
for passo in res.tool_trace:
    print(passo["call"].name, passo["is_error"], passo["result"])
# consultar_estoque True tool consultar_estoque excedeu o prazo de 5s (tool_timeout) e foi interrompida
```

- A mensagem de erro diz de onde veio o prazo: `(tool_timeout)` ou
  `(timeout da tool)`.
- `to_tool(fn, timeout=...)` combina com `strict=` e `input_examples=`. Num dict,
  use a chave `"timeout"`. Zero, negativo ou não número levanta `ValueError`;
  numa tool nativa (`web_search()`...), `TypeError`.
- O prazo próprio só vale para function tools. Tools de MCP usam o `tool_timeout`.
- O `Agent` executa um `Tool` pronto (de `to_tool`, ou de `prebuilt`) pela sua
  `func`. Um `Tool` sem `func` aparece para o modelo, mas a chamada volta como
  erro ("não tem função para executar").
- No TypeScript: `tool({ ..., timeoutMs: 60_000 })` ou
  `toTool(spec, { timeoutMs: 60_000 })`, em milissegundos.

## Prazo da execução inteira (`run_timeout`)

`run_timeout` (em segundos) limita a execução inteira do agente: todas as chamadas
ao modelo e todas as tool calls de um `run`, `arun` ou `astream`. Estourou, o
agente para e devolve o que já tem, com `stopped_by_timeout=True`. Serve para
quem precisa responder dentro de um tempo fixo (um webhook, um atendimento por
chat) e prefere uma resposta parcial a ficar esperando.

```python
import asyncio

from jangada_ai import LLM, Agent

async def consultar_pedido(numero: str) -> str:
    "Consulta o status de um pedido no ERP."
    await asyncio.sleep(1)
    return f"pedido {numero}: enviado"

async def rastrear_entrega(codigo: str) -> str:
    "Consulta a transportadora (às vezes demora muito)."
    await asyncio.sleep(60)
    return "saiu para entrega"

agente = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="Atendente",
    tools=[consultar_pedido, rastrear_entrega],
    tool_timeout=20,   # cada tool call tem até 20 s
    run_timeout=25,    # a execução inteira tem até 25 s
)

async def main():
    res = await agente.arun("Onde está o pedido 123? Rastreie a entrega também.")
    if res.stopped_by_timeout:
        print("parou no prazo; passos feitos:")
        for passo in res.tool_trace:
            print(" ", passo["call"].name, passo["is_error"], passo["result"])
        # para continuar depois, sem perder o que já foi feito:
        # res2 = await agente.arun("continue", history=res.messages)
    else:
        print(res.text)

asyncio.run(main())
```

- O que vencer primeiro vale. O prazo da tool (`tool_timeout` ou
  `to_tool(fn, timeout=)`) vira tool_result de erro e o loop segue; o da execução
  encerra o loop.
- No `arun`/`astream`, a chamada ao modelo e a tool em andamento são
  **canceladas**. No `run` (sync), a chamada ao modelo roda numa thread que não é
  morta: a lib para de esperar, o custo dela não entra em `res.cost` e a thread
  termina sozinha. O mesmo vale para tool sync (veja `tool_timeout` acima).
- As tool calls do passo que não rodaram recebem um tool_result de erro ("não foi
  executada: o prazo da execução de 25s (run_timeout) acabou"); a que estava
  rodando recebe "foi interrompida". Assim `res.messages` termina num ponto válido
  e pode voltar como `history=` para retomar.
- `res.text` é o texto do último passo concluído, não a resposta final. A resposta
  parcial não vai para a `memory=`. A lib emite um `UserWarning`.
- No `astream` sem tools (streaming real), o prazo corta o stream no meio:
  `last_stream_result.text` traz o que já saiu.
- `None` (padrão) mantém o comportamento sem prazo. Zero ou negativo levanta
  `ValueError`.
- No TypeScript o parâmetro é `runTimeoutMs`, em milissegundos; o `signal` da
  chamada ao modelo e o `ctx.signal` da tool são abortados no estouro, e o
  resultado traz `stoppedByTimeout`.

## Agent Skills (`skills=`)

`skills=` dá ao agente pastas no formato [Agent Skills](https://agentskills.io/specification)
(`SKILL.md` com `name`, `description` e instruções). O modelo vê só o nome e a
descrição de cada skill e carrega as instruções com a tool `load_skill` quando
precisa.

```python
from jangada_ai import LLM, Agent

agente = Agent(LLM("openai", "gpt-4o-mini"), role="Assistente fiscal", skills="./skills")
print(agente.run("Confira esta NF-e: item com CFOP 5102.").text)
```

Formato, regras de validação e uso sem o `Agent` em [Agent Skills](skills.md).

## Squad — vários agentes colaborando

`Squad` orquestra um time de agentes. Dois processos:

### Sequencial (handoff)

Cada agente roda em ordem e recebe, por padrão, **apenas a saída do agente
anterior** como contexto (não o transcript acumulado):

```python
from jangada_ai import LLM, Agent, Squad

llm = LLM("openai", "gpt-4o-mini")
pesquisador = Agent(llm, role="Pesquisador", goal="levantar fatos")
escritor    = Agent(llm, role="Escritor", goal="escrever um texto claro")

squad = Squad([pesquisador, escritor])
res = squad.run("Escreva um parágrafo sobre jangadas nordestinas.")
print(res.text)            # saída do último agente
print(res.outputs)         # {"Pesquisador": "...", "Escritor": "..."}
```

**Semântica do contexto** (`context=`):

- **`"last"`** (padrão): cada agente recebe só a saída imediatamente anterior. O
  input por salto é ~constante — o custo da cadeia cresce **O(N)**, não O(N²).
- **`"full"`**: cada agente recebe o **transcript acumulado** (todas as saídas
  anteriores, rotuladas por papel). Mais contexto, custo **O(N²)** em cadeias longas.

```python
Squad([pesquisador, escritor], context="full")   # transcript inteiro a cada salto
```

**Observabilidade por agente**: `res.steps` traz uma entrada por agente com
`(role, usage, cost, cost_complete, dt)` — dá para ver o input/custo/latência
crescer (ou não) a cada salto sem desmontar o `Squad` na mão.

### Hierárquico (delegação)

Um agente **gerente** recebe ferramentas `delegar_para_<papel>` geradas
automaticamente a partir dos membros e decide a quem delegar cada subtarefa:

```python
gerente = Agent(llm, role="Gerente", goal="coordenar o time")
squad = Squad([pesquisador, escritor], manager=gerente)
res = squad.run("Produza um resumo sobre o tema X.")
```

Tanto `run` quanto `arun` agregam `usage`/`cost` de todo o time.

### Teto de custo do time

`Squad(max_cost=...)` aplica um teto ao time inteiro, por execução:

```python
from jangada_ai import LLM, Agent, Squad

llm = LLM("openai", "gpt-4o-mini")
pesquisador = Agent(llm, role="Pesquisador", goal="levantar fatos")
escritor = Agent(llm, role="Escritor", goal="escrever um texto claro")

squad = Squad([pesquisador, escritor], max_cost=0.10)
res = squad.run("Escreva um parágrafo sobre jangadas nordestinas.")
print(res.cost, res.stopped_by_budget)
```

- **Sequencial**: cada agente roda com o que sobrou do teto (o menor entre o
  `max_cost` dele e o restante do time). Se o teto acabar, os agentes seguintes
  não rodam e `res.outputs` traz só quem rodou.
- **Hierárquico**: o gerente conta o próprio gasto mais o das delegações. Uma
  delegação pedida com o teto esgotado é recusada (o gerente recebe a recusa
  como resultado da tool e pode responder com o que já tem).
- `SquadResult.stopped_by_budget=True` indica que o teto interrompeu o time.
  Os `Agent` originais não são alterados (a lib usa uma cópia rasa com o teto
  restante).

### Prazo do time (`run_timeout`)

`Squad(run_timeout=...)` (em segundos) limita o tempo do time inteiro, por
execução. Cada agente roda com o prazo que sobrou e para como descrito em
[Prazo da execução inteira](#prazo-da-execução-inteira-run_timeout): devolve o que
já tem.

```python
from jangada_ai import LLM, Agent, Squad

llm = LLM("openai", "gpt-4o-mini")
pesquisador = Agent(llm, role="Pesquisador", goal="levantar fatos")
escritor = Agent(llm, role="Escritor", goal="escrever um texto claro")

squad = Squad([pesquisador, escritor], run_timeout=30)
res = squad.run("Escreva um parágrafo sobre jangadas nordestinas.")
if res.stopped_by_timeout:
    print("parou no prazo; quem rodou:", list(res.outputs))
print(res.text)
```

- **Sequencial**: cada agente roda com o menor entre o `run_timeout` dele e o que
  sobrou do time. Se o prazo acabar, os agentes seguintes não rodam e
  `res.outputs` traz só quem rodou.
- **Hierárquico**: o gerente roda com o prazo do time e cada delegação com o que
  sobrou. Uma delegação pedida com o prazo esgotado é recusada (o gerente recebe a
  recusa como resultado da tool).
- `SquadResult.stopped_by_timeout=True` indica que o prazo interrompeu o time.
  Os `Agent` originais não são alterados (cópia rasa com o prazo restante).
- Combina com `max_cost`: o que acabar primeiro para o time. No `arun`, o que está
  em andamento é cancelado; no `run` (sync), a lib para de esperar e a thread
  termina sozinha, como no `Agent`.
- `None` (padrão) = sem prazo. Zero ou negativo levanta `ValueError`.
- No TypeScript: `new Squad(agentes, { runTimeoutMs: 30_000 })` e
  `res.stoppedByTimeout`.

## Planejamento

`plan()` decompõe um objetivo numa lista ordenada de tarefas (structured output):

```python
from jangada_ai import plan

for tarefa in plan(llm, "Lançar uma newsletter sobre IA", max_tasks=5):
    print("-", tarefa)
```

## O que mudou na 1.9.0

- **Squad hierárquico de verdade assíncrono.** No `Squad.arun`, a tool de
  delegação é `async` e chama `await membro.arun()` — o event loop não trava e o
  membro mantém `mcp_client` e tools async. O gerente é uma **cópia** do agente
  original, então `on_tool_call` (veto), `on_tool_result`, MCP e memória valem
  também no modo hierárquico.
- **Custo e rastro dos membros.** `SquadResult.usage`/`cost` somam o gerente **e**
  os membros delegados (`cost_complete` só é `True` se todos tiverem preço);
  `outputs` traz a saída de cada membro e `steps` uma entrada por delegação.
  Papéis repetidos viram chaves únicas (`Revisor`, `Revisor#2`).
- **Nomes das tools de delegação** são transliterados (acentos saem), deduplicados
  com sufixo (`_2`, `_3`) e truncados em 64 caracteres.
- **`Agent.astream(prompt, chunk_size=24)`**: sem tools faz streaming real do
  provider; com tools resolve o loop com `acomplete` e emite o texto final em
  pedaços (sem gerar a resposta duas vezes). Ao terminar, `agent.last_stream_result`
  traz o `AgentResult` (usage, cost, `tool_trace`, `stopped_by_limit`).
- **Tools nativas misturadas.** `Agent(llm, tools=[web_search(), minha_funcao])`
  funciona: a tool nativa roda no provider e aparece no `tool_trace` com
  `"server": True` (veja [Tools nativas](native-tools.md)).
- **MCP: allowlist aplicada na execução.** Uma tool MCP que não foi oferecida ao
  modelo (fora de `mcp_allowed_tools`) **não é executada** — volta como
  `tool_result` de erro, mesmo que o modelo invente o nome.
- **Parâmetro `BaseModel` em tools** recebe a instância validada do modelo
  (`jangada_ai.coerce_args`).
- **`plan()`** levanta `ValueError` claro se a resposta vier sem `parsed`;
  `RAGMemory` loga falhas (logger `jangada_ai`) em vez de engoli-las e não grava
  turnos que pararam por limite.

### A2A (card e servidor)

`Agent.card()` segue a spec A2A ≥ 0.3: traz `protocolVersion` (padrão `"0.3.0"`) e
`preferredTransport="JSONRPC"`, aceita `security_schemes=`/`security=`, e os
parâmetros das tools viram `tags` (o campo `skills[].parameters`, fora da spec,
saiu). O `A2AHandler` serve o card em **`/.well-known/agent-card.json`** (e mantém
`/.well-known/agent.json`), limita memória com `max_tasks`/`task_ttl` e
`max_contexts`/`context_ttl` (padrão 1000 itens / 1 h), isola `tasks/get|cancel`
por tenant, devolve `-32002` ao cancelar task já terminada, `-32700`/`-32600`/
`-32602` para JSON inválido/corpo inválido/pergunta vazia, e não expõe a mensagem
da exceção no `-32603` (o detalhe vai para o log).

```python
from jangada_ai import Agent, LLM, Squad, web_search

pesquisador = Agent(LLM("anthropic", "claude-sonnet-5"), role="Pesquisador",
                    tools=[web_search(max_uses=3)])
redator = Agent(LLM("openai", "gpt-5-mini"), role="Redator")
gerente = Agent(LLM("openai", "gpt-5"), role="Gerente")

res = await Squad([pesquisador, redator], manager=gerente).arun("Resuma as novidades do Python 3.14")
print(res.text, res.cost, res.outputs.keys(), len(res.steps))
```

## Como se relaciona com o resto

Não há mágica nem infra nova: `Agent` é o loop de tool calling (como o
[`run_agent`](mcp.md)); a memória é o [RAG](rag.md); o `Squad` hierárquico usa
delegação por tools ([Tools](tools.md)). Você pode trocar o provider de qualquer
agente sem mudar mais nada — a tese da jangada vale também aqui.
