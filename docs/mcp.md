# MCP (Model Context Protocol)

Conecte servidores MCP às chamadas via `mcp_servers=[...]`. **Todos os providers
suportam MCP**, mas de formas diferentes — e a jangada usa o jeito nativo de cada
SDK.

## Dois modelos (importante)

- **Remoto (URL)** — `MCPServer(url=...)`: o **provider** conecta no servidor MCP
  e executa as tools (server-side). Você não roda nada. → **Anthropic, OpenAI, Groq**.
- **Client-side (sessão)** — você passa uma `ClientSession` do pacote `mcp`: o
  **SDK** chama as tools localmente (automatic function calling). → **Gemini**.

| Provider | Modelo | Como | Observação |
|----------|--------|------|------------|
| Anthropic | remoto (URL) | Messages API (`mcp_servers` + `MCPToolset`, header beta) | **beta** (`mcp-client-2025-11-20`) |
| OpenAI | remoto (URL) | **Responses API** (`tools=[{type:"mcp"}]`) | usa a Responses API, não `chat.completions` |
| Groq | remoto (URL) | Responses API (compatível com a OpenAI) | beta — a jangada usa o **client OpenAI no `base_url` do Groq** por baixo (precisa do pacote `openai` instalado) |
| Gemini | client-side (sessão) | `tools=[session]` (automatic function calling) | **só no async** (`acomplete`) — a sessão é assíncrona |

## Remoto (Anthropic / OpenAI / Groq)

```python
from jangada_ai import LLM, MCPServer

llm = LLM("anthropic", "claude-opus-4-8")   # ou ("openai", "gpt-4o"), ("groq", ...)
comp = llm.complete(
    "Liste as issues abertas do repositório.",
    mcp_servers=[MCPServer(
        url="https://mcp.exemplo.com/sse",
        name="github",
        authorization_token="TOKEN",     # opcional (OAuth/Bearer)
        allowed_tools=["list_issues"],   # opcional (restringe as tools)
    )],
)
print(comp.text)   # o provider já executou as tools do MCP
```

## Client-side (Gemini, async)

No Gemini, `MCPServer(url=...)` também funciona — mas só em **`acomplete`**: a
jangada abre um `MCPClient` próprio por baixo e entrega ao SDK como sessão
client-side (é o único jeito que o Gemini suporta). Precisa do extra `[mcp]`.

```python
from jangada_ai import LLM, MCPServer

llm = LLM("gemini", "gemini-2.5-flash")
comp = await llm.acomplete(
    "Liste as issues abertas.",
    mcp_servers=[MCPServer(url="https://mcp.exemplo.com/mcp/", name="github",
                           authorization_token="TOKEN")],
)
```

> No `complete()` (sync) isso continua levantando `UnsupportedError` — o Gemini
> não tem como abrir uma sessão assíncrona fora de `acomplete`. `allowed_tools`/
> `require_approval` do `MCPServer` também levantam `UnsupportedError` nesse
> caminho (em vez de serem ignorados em silêncio) — o SDK do Gemini lista e
> executa as tools sozinho, sem hook de filtro/aprovação; para restringir tools
> no Gemini, use o `MCPClient`/`run_agent` próprio da jangada (abaixo), que tem
> `allowed_tools=`.

A sessão MCP é assíncrona (montada manualmente), então use **`acomplete`**:

```python
from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters
from jangada_ai import LLM

llm = LLM("gemini", "gemini-2.5-flash")
params = StdioServerParameters(command="npx", args=["-y", "@exemplo/mcp"])

async with stdio_client(params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        comp = await llm.acomplete("Use a ferramenta X", mcp_servers=[session])
        print(comp.text)
```

> No Gemini, `complete()` (sync) com sessão levanta `UnsupportedError` pedindo
> `acomplete()`. Passar uma `MCPServer(url=...)` no Gemini também levanta — ele é
> client-side. E passar uma sessão no Anthropic/OpenAI/Groq levanta — eles são
> remotos por URL.

## Cliente MCP próprio + agente (portável, qualquer provider)

A jangada traz seu **próprio cliente MCP** (`MCPClient`) e um **loop de agente**
(`run_agent`) que conecta no servidor, lista as tools, e roda o ciclo
(modelo pede → executa → reenvia) **sozinho** — em **qualquer provider** (usa
`tools=`, suportado nos 4), independente do MCP nativo de cada SDK.

```bash
pip install "jangada-ai[mcp]"   # cliente MCP (pacote oficial `mcp`)
```

```python
from jangada_ai import LLM
from jangada_ai.mcp import MCPClient, run_agent

llm = LLM("openai", "gpt-4o-mini")   # ou anthropic/groq/gemini

async with MCPClient("https://meu-mcp/mcp/") as mcp:      # ou command=/args= (stdio)
    ans = await run_agent(llm, "Role uns dados", client=mcp)
    print(ans.text)
```

Por baixo: `await mcp.list_tools()` vira `tools=[...]`, e cada `tool_call` do
modelo é executado com `await mcp.call_tool(...)` e reenviado via
`Message.tool_results(...)` — o mesmo [tool calling](tools.md) de sempre, no
automático. Quer controle total? Use `MCPClient` + `tools=` na mão.

- **`isError` do resultado da tool** vira `is_error=True` no `tool_result` —
  o modelo sabe que a tool falhou (diferente de uma exceção de rede/protocolo,
  que já virava erro antes).
- **`list_tools`/`list_resources`/`list_prompts`** seguem o `nextCursor`
  sozinhos até esgotar as páginas — servidores com muitas tools não ficam
  incompletos. Param se um servidor com bug repetir o mesmo cursor, e têm um
  limite defensivo de 10.000 páginas para o caso (mais raro) de cursores que
  nunca se repetem, mas também nunca esgotam — batendo nesse limite SEM
  esgotar o cursor emite um `UserWarning` (a lista pode estar incompleta;
  nunca trunca em silêncio).
- **Limite de iterações**: se `run_agent` bater em `max_iterations` com
  `tool_calls` ainda pendentes, ele emite um `UserWarning` (`Completion`
  devolvido não é necessariamente a resposta final). No `Agent.run`/`arun`
  (abaixo), o mesmo caso também marca `AgentResult.stopped_by_limit = True`.
- **Erro de conexão** (`MCPClient.__aenter__`, ex.: token inválido, servidor
  fora do ar) vira um `APIConnectionError` da própria lib com a causa real
  (ex.: `HTTP 403`/`HTTP 400`), em vez do erro cru do transporte
  (`ExceptionGroup`/`CancelledError` do `anyio`) — mesmo quando a causa real só
  aparece ao FECHAR a conexão (não na abertura), caso real de servidor que
  recusa a conexão HTTP.

### Transporte, autenticação e timeout

```python
async with MCPClient(
    "https://meu-mcp/sse",     # URL terminando em /sse -> detecta SSE sozinho
    # transport="sse",         # ou force explicitamente ("sse" | "streamable-http")
    auth_token="TOKEN",        # vira header Authorization: Bearer TOKEN
    timeout=30,                # segundos, repassado ao transporte HTTP
) as mcp:
    ...
```

### Conexão de vida longa (`connect`/`aclose`/`reconnect`, `keep_alive`, `ping`)

Fora do `async with` — útil para abrir no startup da aplicação e fechar no
shutdown:

```python
mcp = MCPClient("https://meu-mcp/mcp/", auth_token="TOKEN")
await mcp.connect()          # idempotente: chamar de novo já conectado é no-op
...
await mcp.ping()             # health check (session/ping)
...
await mcp.reconnect()        # fecha e reabre (ex.: percebeu a conexão caída)
...
await mcp.aclose()           # no shutdown
```

Com `keep_alive=True`, o `MCPClient` conecta **sozinho** na 1ª chamada (sem
precisar de `connect()`/`async with`) e reconecta **uma vez**, sozinho, se uma
chamada falhar com algo que parece conexão caída — não repete em erro de
LÓGICA da tool (ex.: argumento inválido), o que dobraria um efeito colateral
de verdade:

```python
mcp = MCPClient("https://meu-mcp/mcp/", auth_token="TOKEN", keep_alive=True)
tools = await mcp.list_tools()   # conecta sozinho aqui
```

> Seguro para uso concorrente: se várias chamadas percebem a conexão caída ao
> mesmo tempo (ex.: um servidor concorrente atendendo requests em paralelo),
> só a primeira reconecta de verdade — as outras esperam e reaproveitam a
> sessão nova, em vez de disparar reconexões por cima umas das outras. Se a
> reconexão em si falhar (servidor fora do ar), as chamadas que esperavam
> reusam o MESMO erro por um cooldown curto, em vez de cada uma esperar seu
> próprio timeout de conexão do zero.

## Primitivos completos do MCP (no `MCPClient`)

Além de **tools**, o `MCPClient` cobre o resto do protocolo:

```python
async with MCPClient("https://meu-mcp/mcp/") as mcp:
    # Resources — dados/contexto que o server expõe
    recursos = await mcp.list_resources()
    texto    = await mcp.resource_text("file:///guia.md")

    # Prompts — templates reutilizáveis do server -> vira list[Message]
    msgs = await mcp.prompt_messages("revisar", {"texto": "..."})
    resp = await llm.acomplete(None, history=msgs)
```

E os **recursos de cliente** (o server chama o cliente de volta), configurados no
construtor:

```python
from jangada_ai import LLM

async with MCPClient(
    command="python", args=["server.py"],
    roots=["./workspace"],                       # escopo de filesystem (file://)
    sampling_llm=LLM("openai", "gpt-4o-mini"),   # o server pede geração ao SEU LLM
    elicitation_callback=meu_handler,            # o server pede input ao usuário
    logging_callback=meu_logger,                 # logs do server
) as mcp:
    ...
```

- **Roots**: o server pergunta quais diretórios pode usar; o cliente responde a lista.
- **Sampling**: o server pede uma geração de LLM (`sampling/createMessage`) e a
  jangada executa com o seu `LLM` — o server fica model-independent e **você**
  controla custo/permissões.
- **Elicitation / Logging**: você passa um callback (`async`) que o SDK chama.

| Primitivo | Métodos / config |
|---|---|
| Tools | `list_tools` / `call_tool` |
| Resources | `list_resources` / `read_resource` / `resource_text` |
| Prompts | `list_prompts` / `get_prompt` / `prompt_messages` |
| Roots | `roots=[...]` |
| Sampling | `sampling_llm=LLM(...)` |
| Elicitation | `elicitation_callback=...` |
| Logging | `logging_callback=...` / `set_logging_level(...)` |

## `run_agent`: histórico, callbacks, allowlist e retorno enriquecido

```python
from jangada_ai.message import Message

def veta_apagar(call):
    return call.name != "apagar_arquivo"   # False = veta a chamada

async with MCPClient("https://meu-mcp/mcp/") as mcp:
    ans = await run_agent(
        llm, "Liste e depois apague os temporários", client=mcp,
        history=[Message("user", "oi"), Message("assistant", "olá!")],  # turnos anteriores
        allowed_tools=["listar_arquivos", "apagar_arquivo"],  # restringe as tools visíveis
        on_tool_call=veta_apagar,        # (sync ou async) False = veta a chamada
        on_tool_result=lambda c, r: print(c.name, r.is_error),
    )
    print(ans.text, ans.iterations, ans.stopped_by_limit)
    print(ans.tool_trace)          # [{"call", "result", "is_error"}, ...] de TODAS as rodadas
    print(ans.usage_total, ans.cost_total, ans.cost_complete)   # agregados do loop inteiro
```

- `history=` injeta turnos anteriores antes da tarefa; `prompt=None` continua
  só do histórico (sem adicionar mensagem de usuário vazia).
- `allowed_tools=` filtra pelo nome antes do modelo ver as tools (também
  disponível em `mcp_tools(client, allowed_tools=[...])` direto).
- `tools=` pula o `list_tools()` (e o round-trip) quando você já listou antes
  — liste uma vez com `await mcp_tools(client, ...)` e reuse entre chamadas
  (ex.: um chatbot chamando `run_agent` por mensagem); `allowed_tools=`
  continua sendo aplicado por cima de `tools=` (filtra a lista já pronta),
  então dá pra listar tudo sem filtro e restringir por chamada.
- `on_tool_call(call)`/`on_tool_result(call, result)` (sync ou async) correm a
  cada tool call; `on_tool_call` devolvendo `False` **veta** a chamada (o
  modelo recebe um `tool_result` de erro, sem a tool executar).
- O `Completion` devolvido ganha atributos extras — compatível com sempre,
  `usage`/`cost` continuam sendo só os da ÚLTIMA chamada ao LLM:

| Atributo extra | O quê |
|---|---|
| `tool_trace` | lista de `{"call", "result", "is_error"}` de TODAS as tool calls do loop |
| `iterations` | quantas rodadas o loop deu |
| `stopped_by_limit` | `True` se parou por bater em `max_iterations` (mesmo caso do `UserWarning`) |
| `usage_total`/`cost_total`/`cost_complete` | agregados de TODAS as chamadas ao LLM no loop |

Em `Agent`/`Squad` (ver [Agentes e times](agents.md)), o mesmo aparece como
`mcp_allowed_tools=`, `on_tool_call=`/`on_tool_result=` no construtor, e
`AgentResult.tool_trace`.

## Ser um servidor MCP (expor suas tools/Agent)

Além de **consumir** MCP (acima), o jangada pode **ser** um servidor MCP — expor
suas funções/`Agent` para clientes (Claude Desktop, Cursor, outro agente)
chamarem. É construído sobre o `Server` **low-level** do SDK (o protocolo), não
sobre o FastMCP — e reaproveita o `tools.py` (o schema sai da assinatura da função).

```python
from jangada_ai import serve_mcp

def somar(a: float, b: float) -> float:
    "Soma dois números."
    return a + b

serve_mcp("minha-calc", tools=[somar])          # transporte stdio (Claude Desktop/Cursor)
```

Expor um **Agent** inteiro (vira a tool `ask`):

```python
from jangada_ai import Agent, LLM, serve_mcp
agente = Agent(LLM("openai", "gpt-4o-mini"), role="suporte", tools=[somar])
serve_mcp("suporte", agent=agente)
```

### Nome e ícone do servidor

`title`, `version`, `website_url` e `icons` vão no `serverInfo` do handshake. Clientes
como o Claude usam isso para o nome e o ícone do conector:

```python
serve_mcp(
    "minha-calc", tools=[somar],
    title="Minha Calculadora", version="1.0.0", website_url="https://exemplo.com",
    icons=[{"src": "https://exemplo.com/icone.png", "mimeType": "image/png", "sizes": ["96x96"]}],
)
```

`icons` aceita URLs (`str`) ou dicts no formato do protocolo. Com o `mcp` 1.x, `title`
é ignorado com um aviso (o servidor do 1.x não tem esse campo).

### Permissões por requisição (`tool_filter`)

Num servidor HTTP com vários usuários, `tool_filter=` decide a cada requisição quais
tools aparecem. É uma função sem argumentos que devolve os nomes liberados (ou `None`
para todas); normalmente lê um `ContextVar` posto pelo seu middleware de autenticação:

```python
from contextvars import ContextVar

liberadas: ContextVar[set[str] | None] = ContextVar("liberadas", default=None)
app = build_mcp_app("erp", tools=[...], stateless=True, tool_filter=liberadas.get)
# no middleware: liberadas.set({"listar_vendas", "listar_produtos"}) antes de chamar o app
```

A tool fora da lista some do `tools/list` e responde como desconhecida no `tools/call`.

Com `code_mode`, `search`/`get_schema`/`execute` continuam visíveis e o filtro vale
dentro deles: o `search` não acha, o `get_schema` não descreve e o `call_tool` do
sandbox recusa. Com `CodeMode(discovery=False)`, o catálogo na descrição do `execute`
também sai filtrado (desde a 1.14.2). Use `stateless=True` para que cada requisição
rode no próprio contexto.

Do mesmo jeito, `tool_description=` ajusta a descrição de cada tool por requisição
(ex.: instruções do tenant). Recebe `(nome, descrição)` e devolve a descrição a mostrar,
ou `None` para manter a original; vale no `tools/list` e no `search`/`get_schema`:

```python
instrucoes: ContextVar[dict[str, str]] = ContextVar("instrucoes", default={})

def descrever(nome: str, desc: str) -> str | None:
    extra = instrucoes.get().get(nome)
    return f"{desc}\n\nInstruções desta empresa: {extra}" if extra else None

app = build_mcp_app("erp", tools=[...], stateless=True, tool_filter=liberadas.get,
                    tool_description=descrever)
```

### Quem chamou (`current_user`, `request_headers`)

Num servidor por HTTP, a ferramenta pode saber **quem está chamando** sem mudar a
assinatura dela. `request_headers()` devolve os headers da chamada atual (nomes em
minúsculas) e `current_user()` lê a identidade que o gateway do jangada Cloud manda:

```python
from jangada_ai import build_mcp_app, current_user

def meus_pedidos() -> list[dict]:
    """Lista os pedidos de quem está chamando."""
    usuario = current_user()        # None no stdio, no modo Token ou fora do jangada Cloud
    if usuario is None:
        return []
    return buscar_pedidos(usuario.email)

app = build_mcp_app("loja", tools=[meus_pedidos], stateless=True)
```

`current_user()` devolve um `CurrentUser(id, email, name, claims)`:

| Campo | Vem de | Quando existe |
|---|---|---|
| `id`, `email`, `name` | `x-jangada-user-id`, `-email`, `-name` | modos **Login do jangada** e **OAuth externo** |
| `claims` | `x-jangada-claims` (JSON em base64url) | modo **OAuth externo**: o `jangada_claims` que o seu servidor OAuth devolveu (empresa, permissões, credenciais) |

Funciona em ferramentas síncronas e assíncronas, no `tool_filter` e no
`tool_description` — dá para liberar ferramentas por usuário sem middleware próprio:

```python
def liberadas():
    u = current_user()
    return None if u and u.email.endswith("@minhaempresa.com") else ["consultar_status"]

app = build_mcp_app("erp", tools=[...], stateless=True, tool_filter=liberadas)
```

⚠️ Os headers `x-jangada-*` só são confiáveis atrás do gateway do jangada Cloud, que
remove os que vêm do cliente antes de repassar. Num servidor exposto direto na
internet, qualquer um pode mandá-los: lá, use `request_headers()` só para o que o
seu próprio middleware de autenticação já validou.

No transporte stdio não há HTTP: `request_headers()` devolve `{}` e `current_user()`,
`None`.

### Humano no circuito: tools que alteram dados

Marque as tools com `annotations` (do protocolo MCP) para o cliente saber o que altera
dados; Claude e ChatGPT pedem confirmação ao usuário antes dessas chamadas:

```python
from jangada_ai.tools import Tool, to_tool

apagar = to_tool(apagar_pedido)
apagar.annotations = {"readOnlyHint": False, "destructiveHint": True}
```

Com Code Mode, uma tool chamada **dentro** do `execute` não passa por essa confirmação
(o usuário aprova o `execute` uma vez). Deixe as tools que alteram dados fora do sandbox
com `direct=`; elas aparecem como tools comuns e cada chamada é aprovada:

```python
CodeMode(direct=["apagar_pedido", "criar_pedido"], execute_annotations={"readOnlyHint": True})
```

### Por HTTP (streamable-http)

```python
serve_mcp("minha-calc", tools=[somar], transport="streamable-http", port=8000)
```

Ou monte o app ASGI no seu servidor (FastAPI/Starlette):

```python
from jangada_ai import build_mcp_app
app = build_mcp_app("minha-calc", tools=[somar], path="/mcp")   # Starlette ASGI
```

Requer o extra `jangada-ai[mcp]`; para HTTP, também `starlette` + um servidor ASGI
(`uvicorn`). O **stdio** é o transporte usado por Claude Desktop/Cursor.

> `serve_mcp`/`build_mcp_app`/`build_mcp_server` = **lado servidor**. O `MCPClient`
> (acima) é o **lado cliente**. São complementares.

**Exemplo pronto:** [`jangada-docs-mcp`](https://github.com/nerigleston/jangada-docs-mcp)
é um servidor MCP (feito com `serve_mcp`) que expõe toda a documentação do jangada
ao seu editor — rode sem clonar: `uvx --from git+https://github.com/nerigleston/jangada-docs-mcp jangada-docs-mcp`.

### Code Mode (catálogos grandes)

Com muitas ferramentas, listar todas a cada conversa enche o contexto do modelo, e
encadear chamadas custa uma ida e volta (e os resultados intermediários) por passo.
`code_mode=True` troca o catálogo por **três meta-ferramentas**, no mesmo padrão do
Code Mode da Cloudflare/FastMCP:

| Ferramenta | O que faz |
|-----------|-----------|
| `search(query, limit, detail)` | Acha tools por texto (BM25 sobre nome + descrição). |
| `get_schema(tool_names, detail)` | Parâmetros das tools escolhidas (`brief`/`detailed`/`full`). |
| `execute(code)` | Roda Python num **sandbox** que chama as tools via `await call_tool(nome, params)`. |

```python
from jangada_ai import CodeMode, serve_mcp

serve_mcp("loja", tools=[buscar_cliente, listar_pedidos, cancelar_pedido], code_mode=True)

# limites do sandbox / sem etapa de descoberta (catálogo vai na descrição do execute)
serve_mcp("loja", tools=[...], code_mode=CodeMode(limits={"max_feed_duration_secs": 10}))
serve_mcp("loja", tools=[...], code_mode=CodeMode(discovery=False))
```

O cliente pode então filtrar e agregar **dentro** do servidor numa ida só:

```python
c = await call_tool("buscar_cliente", {"cliente_id": 7})
peds = await call_tool("listar_pedidos", {"cliente_id": 7})
print("pedidos:", len(peds))
return {"cliente": c["nome"], "total": sum(p["valor"] for p in peds)}
```

- **Sandbox:** [Monty](https://github.com/pydantic/monty) (`pydantic-monty`), um
  interpretador Python em Rust isolado em subprocesso — **sem** filesystem, rede ou
  variáveis de ambiente; só alcança as suas tools pelo `call_tool`. Limites padrão:
  30 s e 100 MB por `execute` (`limits=` aceita as chaves do Monty, ex.
  `max_feed_duration_secs`, `max_memory`, `max_recursion_depth`). `asyncio.gather`
  roda chamadas em paralelo.
- **Retorno:** o valor do `return` (ou da última expressão) + o que foi `print`ado.
  Erro no código (exceção, timeout, sintaxe) volta como resultado de erro com o
  traceback; erro de uma tool pode ser tratado com `try/except` dentro do código.
- Tools sync continuam rodando numa thread; retornos Pydantic/`Completion` viram
  dict/texto. Vale também em `build_mcp_server`/`build_mcp_app` (`code_mode=`).
- Extra **`jangada-ai[code-mode]`** (= `mcp` + `pydantic-monty`).
- Compensa com **muitas tools** ou fluxos que encadeiam várias chamadas; com 3–4
  tools simples, o modo normal costuma ser mais direto.

## O que mudou na 1.9.0

- **Compatível com `mcp` 1.x e 2.x.** O extra `[mcp]` agora aceita `mcp>=1.0,<3`;
  cliente, servidor, SSE, streamable-HTTP e stdio foram validados de ponta a ponta
  nas duas versões.
- **Retry só no que é seguro repetir.** Com `keep_alive=True`, a reconexão
  automática repete sozinha apenas operações sem efeito colateral (`list_*`,
  `read_resource`, `get_prompt`, `ping`). `call_tool` só é repetido quando a
  requisição comprovadamente **não saiu** (falha de conexão); em timeout de
  leitura ele reconecta para as próximas chamadas mas **não** repete a atual (evita
  criar um pedido em dobro). Para repetir mesmo assim: `MCPClient(..., retry_tools=True)`.
  Erros 401/403 (e demais 4xx, exceto 408/429) não disparam reconexão.
- **`timeout=` vale para a sessão inteira**, inclusive no stdio — uma tool travada
  no servidor não pendura mais o cliente para sempre.
- **Allowlist aplicada na execução.** `run_agent(..., allowed_tools=[...])` (e o
  `Agent` com `mcp_allowed_tools`) só executa tools que foram de fato oferecidas ao
  modelo; qualquer outro nome volta como `tool_result` de erro, sem executar.
- **SSE detectado pelo caminho da URL** (`/sse?token=...` funciona).
- **Sampling com aprovação.** `MCPClient(..., sampling_llm=llm, on_sampling_request=fn)`:
  `fn(request)` (sync ou async) devolvendo `False` recusa o pedido do servidor. O
  `stopReason` reflete o motivo real (`maxTokens`, `endTurn`, `toolUse`) e
  `prompt_messages` preserva imagens.
- **Segredos fora do `repr`.** Token e headers não aparecem mais em `repr(MCPClient)`
  nem em `repr(MCPServer)`.

### Servidor: autenticação e proteção contra DNS rebinding

```python
from jangada_ai import serve_mcp

serve_mcp(
    "minhas-tools", tools=[consultar_pedido],
    transport="streamable-http", host="0.0.0.0", port=8000,
    auth_token="segredo",                      # exige Authorization: Bearer segredo (401 sem ele)
    allowed_hosts=["mcp.minhaempresa.com"],     # proteção contra DNS rebinding
    allowed_origins=["https://app.minhaempresa.com"],
)
```

`build_mcp_app(...)` aceita os mesmos `auth_token`/`allowed_hosts`/
`allowed_origins`/`security_settings`. Tools **síncronas** (e agente síncrono) rodam
numa thread, sem bloquear as outras sessões. Se o `agent=` exposto tiver `memory`,
a lib avisa: a memória é compartilhada entre todos os clientes.

## Exemplo

- [`examples/mcp_example.py`](https://raw.githubusercontent.com/nerigleston/jangada/master/examples/mcp_example.py) — cliente MCP.
- [`examples/mcp_server_example.py`](https://raw.githubusercontent.com/nerigleston/jangada/master/examples/mcp_server_example.py) — **servidor** MCP (stdio).
- [`examples/mcp_code_mode_example.py`](https://raw.githubusercontent.com/nerigleston/jangada/master/examples/mcp_code_mode_example.py) — servidor em **Code Mode** (`search`/`get_schema`/`execute`).
