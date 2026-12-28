# Changelog

Todas as mudanças relevantes deste projeto são documentadas aqui.

O formato segue o [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/)
e o projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/)
(com as ressalvas da fase `0.x` — veja [docs/semver.md](docs/semver.md)).

## [Unreleased]

## [1.31.2] - 2026-12-28

### Corrigido
- **Profile de thinking do Gemini cobre o `gemini-helium`** (GA 2026-12-18): o
  Helium é da geração Gemini 4 e usa `thinking_level` (como argon/carbon/neon/
  hydrogen), mas o ID não traz o prefixo de versão (`gemini-helium`, não
  `gemini-4-helium`), então escapava do regex `gemini-(?:[3-9]|[1-9]\d)` e o
  `thinking_budget` cru vazava para a API (400) em vez de ser convertido para
  `thinking_level`. O regex agora casa também os codinomes de elemento sem
  prefixo de versão. Mesma classe do fix do Gemini 4 Argon (v1.9.4) e do
  gpt-6-sol. Fonte: ai.google.dev/gemini-api/docs/thinking.

> Nota de ordenação: a v1.31.1 está reservada pelo PR aberto #160 (fix do
> `parse()` da Anthropic em Opus 5.6 / Sonnet 5.6). Mergeie #160 antes deste, ou
> reconcilie a numeração na ordem de merge.

## [1.31.0] - 2026-12-21

### Adicionado
- **Aprovação com resposta no `on_tool_call`**: além de `False`, o callback do
  `Agent` (run/arun/astream) e do `run_agent` do MCP pode devolver
  `ToolDenied("motivo")`, que veta a chamada e manda o motivo ao modelo como
  tool_result de erro, ou `ToolApproved(override_args={...})`, que executa a tool
  com outros argumentos. O `tool_trace` guarda o pedido original; o
  `on_tool_result` recebe a chamada executada. `False`/`True`/`None` seguem como
  antes. No TS: `new ToolDenied(msg)`/`new ToolApproved({ overrideArgs })` no
  `onToolCall` (1.18.0).

## [1.30.0] - 2026-12-20

### Adicionado
- **Prazo do time no Squad**: `Squad([...], run_timeout=30)` (segundos) limita o
  time inteiro, por execução. Cada agente roda com o menor entre o próprio
  `run_timeout` e o que sobrou do time; no modo sequencial os agentes seguintes não
  rodam quando o prazo acaba, no hierárquico o gerente roda com o prazo do time e
  uma delegação pedida com o prazo esgotado é recusada.
  `SquadResult.stopped_by_timeout=True` indica a parada. No TS:
  `new Squad(agentes, { runTimeoutMs })` e `stoppedByTimeout` (1.17.0).

## [1.29.0] - 2026-12-19

### Adicionado
- **Prazo da execução inteira no Agent**: `Agent(..., run_timeout=25)` (segundos)
  limita chamadas ao modelo e tool calls de `run`/`arun`/`astream`. Estourou, o
  agente para e devolve o que já tem com `AgentResult.stopped_by_timeout=True`. No
  async, a chamada ao modelo e a tool em andamento são canceladas; as tool calls
  que faltavam recebem tool_result de erro, então `res.messages` pode voltar como
  `history=` para retomar. No `astream` sem tools, o stream é cortado no meio. No
  TS: `new Agent(llm, { runTimeoutMs })` e `stoppedByTimeout` (1.16.0).

## [1.28.0] - 2026-12-18

### Adicionado
- **Prazo próprio por tool**: `to_tool(fn, timeout=60)` (segundos) dá a uma tool um
  prazo que vence o `tool_timeout` do `Agent`, para mais ou para menos. A mensagem
  de erro diz de onde veio o prazo (`tool_timeout` ou `timeout da tool`). Num dict,
  chave `"timeout"`. No TS: `tool({ timeoutMs })` e `toTool(spec, { timeoutMs })` (1.15.0).

### Corrigido
- O `Agent` agora executa um `Tool` pronto pela `func`. Antes,
  `Agent(tools=[to_tool(f, strict=True)])` e `Agent(tools=[tavily_search()])`
  devolviam "'Tool' object is not callable" ao modelo. Um `Tool` sem `func` volta
  como tool_result de erro com mensagem clara.

## [1.27.0] - 2026-12-17

### Adicionado
- **Prazo por tool call no Agent**: `Agent(..., tool_timeout=5)` (segundos). Se uma
  tool (function ou MCP) não termina no prazo, o modelo recebe um tool_result de
  erro ("excedeu o prazo") e o loop segue. Tool async e chamada MCP são canceladas;
  tool sync roda numa thread com prazo (a thread não é morta). Um `TimeoutError` da
  própria tool continua sendo erro comum. Vale em `run`, `arun` e `astream`. No TS:
  `new Agent(llm, { toolTimeoutMs })`, com `ctx.signal` abortado no estouro (1.14.0).

## [1.26.0] - 2026-12-16

### Adicionado
- **Prazo entre pedaços do stream**: `LLM(..., chunk_timeout=10)` (segundos). Em
  `stream`, `astream`, `stream_complete` e `astream_complete`, se depois do primeiro
  pedaço o próximo não chega no prazo, o stream é encerrado com
  `errors.APITimeoutError` para quem consome. Sem retry nem fallback (o texto já
  saiu). Conta no circuit breaker. O prazo de um fallback com valor próprio vence;
  sem ele, herda o do principal. Complementa o `first_token_timeout`. No TS:
  `new LLM(p, m, { chunkTimeoutMs })` (1.13.0).

## [1.25.0] - 2026-12-15

### Adicionado
- **Prazo para o primeiro token no stream**: `LLM(..., first_token_timeout=3)`
  (segundos). Em `stream`, `astream`, `stream_complete` e `astream_complete`, se o
  primeiro pedaço não chega no prazo, a tentativa vira `errors.APITimeoutError` e
  segue o retry/fallback de sempre, antes de qualquer texto sair. O prazo de um
  fallback com valor próprio vence; sem ele, herda o do principal. Conta no circuit
  breaker. No TS: `new LLM(p, m, { firstTokenTimeoutMs })` (1.12.0).

## [1.24.0] - 2026-12-14

### Adicionado
- **Teto de gasto por janela**: `LLM(..., budget=Budget(max_cost=5.0, per="day"))`
  soma o `Completion.cost` de cada chamada e, com o teto atingido, levanta o novo
  `errors.BudgetExceededError` sem chamar o provider. Janelas `"minute"`, `"hour"`,
  `"day"`, `"week"` e `"month"` em UTC (ou `None`, sem zerar). `key=` separa o
  gasto por usuário/tenant (função sem argumentos, ex.: `ContextVar.get`).
  `budget=<número>` vira `Budget(número)`. Vale em complete/parse/stream_complete/
  transcribe, sync e async; `stream`/`astream` são barrados mas não somam (sem
  usage). Fora do retry e do failover. No TS: `new LLM(p, m, { budget })` (1.11.0).

## [1.23.0] - 2026-12-13

### Adicionado
- **Circuit breaker no fallback**: `LLM(..., circuit_breaker=CircuitBreaker(failures=3,
  cooldown=30))`. Depois de `failures` falhas seguidas de um candidato (contadas
  depois dos retries), as chamadas pulam esse candidato por `cooldown` segundos e
  vão direto ao próximo; passado o cooldown, uma chamada testa de novo (sucesso
  fecha, falha reabre). Contam os erros de `count_on` (padrão `errors.TRANSIENT`).
  Com todos os candidatos abertos, levanta o novo `errors.CircuitOpenError` sem
  chamar o provider. Estado por chave `"provider:name"`, compartilhável entre `LLM`s;
  `circuit_breaker=True` usa os padrões. Vale em complete/parse/stream/
  stream_complete/transcribe, sync e async. No TS: `new LLM(p, m, { circuitBreaker })`
  (1.10.0).

## [1.22.0] - 2026-12-12

### Adicionado
- **Eval de trajetória**: `Evaluator.trajectory(key="trajetoria", expected=None,
  mode="strict")` compara as tools que o agente chamou (`AgentResult.tool_trace`,
  o `tool_trace` do `run_agent` ou `Completion.tool_calls`) com a trajetória
  esperada. `expected` é uma lista de nomes ou de `{"name", "args"}` (args casam
  parcialmente); sem ele, usa o `reference` do exemplo. Modos `strict`,
  `unordered`, `in_order`, `superset` e `subset`. Nota 1.0 ou 0.0, com esperado e
  chamado no `comment` quando falha. Sem rede; funciona em `evaluate` e
  `aevaluate`. No TS: `Evaluator.trajectory(key, { expected, mode })` (1.9.0).

## [1.21.0] - 2026-12-11

### Adicionado
- **Agent Skills** (`SKILL.md`, spec aberta de agentskills.io): `Agent(skills=...)`
  aceita um caminho, uma lista de caminhos ou objetos `Skill`. O nome e a
  descrição de cada skill entram no system prompt e o agente ganha a tool
  `load_skill(name, file="")`, que devolve as instruções do `SKILL.md`, a lista de
  arquivos da pasta e, com `file`, o conteúdo de um arquivo. A lib só lê
  arquivos de texto de dentro da pasta da skill (caminho que sai dela é
  recusado) e nunca executa scripts. Novo módulo `jangada_ai.skills` com
  `Skill` (`from_dir`, `from_markdown`, `list_files`, `read_file`),
  `load_skills`, `skills_prompt` e `skill_tool`. Frontmatter lido por um parser
  mínimo, sem dependência nova. Ver `docs/skills.md`.

## [1.20.0] - 2026-12-10

### Adicionado
- **Exemplos de entrada por ferramenta**: `to_tool(spec, input_examples=[...])`,
  o campo `Tool.input_examples` e a chave `"input_examples"` em tools definidas
  por dict. Cada exemplo é um dict de argumentos que mostra ao modelo como
  chamar a tool. Tradução: campo nativo `input_examples` na Anthropic (GA, sem
  header beta); nos demais providers (OpenAI, Azure, OpenRouter, Groq, DeepSeek,
  OmniRoute, Mistral, Gemini, Vertex, Bedrock, Ollama) os exemplos vão no fim da
  `description`, um JSON por linha. Formato inválido levanta `TypeError`. Sem
  exemplos, nada muda. Doc em `docs/tools.md`.

## [1.19.0] - 2026-12-09

### Adicionado
- **Strict tool use por ferramenta**: `to_tool(spec, strict=True)`, o campo
  `Tool.strict` e a chave `"strict"` em tools definidas por dict. Com `True` o
  provider garante que os argumentos da tool call seguem o JSON Schema
  (decodificação restrita). A lib ajusta o schema ao que cada API exige
  (`additionalProperties: false` em todo objeto; na OpenAI e na Mistral todas as
  propriedades em `required`). Tradução: `strict` na tool da Anthropic,
  `function.strict` na OpenAI, Azure e OpenRouter (chat.completions) e `strict`
  na Responses API, `function.strict` na Mistral (chat e Conversations);
  descartado no Groq, DeepSeek, OmniRoute, Gemini, Vertex, Bedrock e Ollama.
  `None` (padrão) não envia nada. Doc em `docs/tools.md`.

## [1.18.0] - 2026-12-08

### Adicionado
- **`parallel_tool_calls=`** em `complete`, `acomplete`, `stream_complete`,
  `astream_complete`, `Agent(...)` e `run_agent(...)`. Com `False` o modelo pede
  no máximo uma tool call por resposta, útil quando uma tool depende do resultado
  da outra. `None` (padrão) não envia nada e mantém o comportamento do provider.
  Tradução: `parallel_tool_calls` na OpenAI e compatíveis (chat.completions e
  Responses API), Groq e Mistral (`chat.complete`);
  `tool_choice.disable_parallel_tool_use` na Anthropic; descartado no Gemini,
  Vertex, Bedrock, Ollama e na Conversations API da Mistral. Sem `tools`, é
  ignorado. Doc em `docs/tools.md` e `docs/agents.md`.

## [1.17.0] - 2026-12-07

### Adicionado
- **Teto de custo no `Agent` e no `Squad`** (`max_cost=`, em US$). Depois de
  cada chamada ao modelo a lib soma o custo; se o total chegou ao teto e o modelo
  ainda pediu tools, o loop para sem executá-las e devolve
  `AgentResult.stopped_by_budget=True` (com `UserWarning`). Vale para `run`,
  `arun` e `astream`. No `Squad`, o teto é do time: no modo sequencial cada
  agente roda com o que sobrou e os seguintes não rodam se acabar; no
  hierárquico o gerente conta o próprio gasto mais o das delegações e delegação
  pedida com o teto esgotado é recusada (`SquadResult.stopped_by_budget`).
  Chamadas sem preço conhecido não contam. Doc em `docs/agents.md`.

## [1.16.0] - 2026-12-06

### Adicionado
- **`PIIGuard`**: guardrail de dados pessoais (LGPD). Detecta CPF e CNPJ
  (inclusive o alfanumérico, com dígitos verificadores), e-mail e telefone
  brasileiro, e no modo `"redact"` (padrão) troca por `[CPF]`, `[EMAIL]`... antes
  de enviar ao provider; `mode="block"` recusa. Vale para mensagens do usuário e
  resultados de tool (inclusive no loop do `Agent`) e, com `check="output"`, para
  a resposta. `patterns=` aceita regex extras. Sem LLM e sem dependência nova.
  Doc em `docs/guardrails.md`.
- **`GuardResult(messages=..., completion=...)`**: um guardrail customizado pode
  reescrever as mensagens enviadas ou a resposta em vez de só barrar.

## [1.15.0] - 2026-11-28

### Adicionado
- **Provider `omniroute`**: conecta a jangada a um gateway OmniRoute/JangadaRouter
  hospedado por você. Usa o SDK `openai` (extra `[openai]`). Endereço por
  `base_url=`, `OMNIROUTE_BASE_URL` ou o padrão `http://localhost:20128/v1`; chave
  `OMNIROUTE_API_KEY`, opcional com `REQUIRE_API_KEY=false` no router. O `model` é
  um id do catálogo do router (`provider/modelo`, alias ou combo). Texto, stream
  com usage, `parse` (json_schema com fallback para JSON mode), tools, vision,
  embeddings e transcrição. Doc em `docs/llm-omniroute.md`.

## [1.14.4] - 2026-11-24

### Corrigido
- **`parse()` da Anthropic quebrava no Claude Fable 5.2 e Mythos 5.2** (GA
  2026-11-09). Esses modelos herdam o breaking change da família Claude 5.x:
  forced tool use (`tool_choice` do tipo `"tool"`/`"any"`) retorna 400
  `invalid_request_error`. Como o structured output força a tool `extract`,
  `parse()`/`aparse()` estourava 400. O regex `_NO_FORCED_TOOLS` cobria só
  `fable-5.1`/`mythos-5.1` — ampliado para `fable-5.[12]`/`mythos-5.[12]`, caindo
  para `tool_choice="auto"` + strict tool use (a migração recomendada
  oficialmente), igual ao tratamento de Opus 5.5 / Sonnet 5.5. `complete()` com
  `tool_choice` forçado nesses modelos levanta `UnsupportedError` (não 400 cru).
  Fonte: platform.claude.com/docs/en/models/fable-5-2/migration-guide.

### Alterado
- **Catálogo de preços embutido ressincronizado com o servido** (`updated_at`
  2026-11-19): Claude Fable/Mythos 5.2, Gemini 4 Carbon/Hydrogen/Neon, Gemini Omni
  1.2 Flash, GPT-6.1 Terra, GPT-6.2 Astra/Sol, GPT-6 Cyber, GPT-5.5 Cyber, Qwen4-Max,
  Muse Ember e o novo preço do Mistral Large 4. Quem usa o auto-refresh já recebia
  esses valores sem atualizar a lib.

## [1.14.3] - 2026-11-14

### Alterado
- **Code Mode diz quando uma tool é `direct`.** Chamar uma tool `direct` com
  `call_tool` dentro do `execute` (ou pedir o `get_schema` dela) respondia
  "ferramenta desconhecida", e o modelo concluía que a tool não existia ou que a
  permissão não tinha sido salva. Agora a resposta diz que ela é uma ferramenta direta e
  deve ser chamada fora do `execute`. Quem o `tool_filter` não deixa ver continua
  recebendo "ferramenta desconhecida". Mesma mudança no port JS (`callTool`).

## [1.14.2] - 2026-11-13

### Corrigido
- **Code Mode sem discovery mostrava tools bloqueadas pelo `tool_filter`.** Com
  `CodeMode(discovery=False)` o catálogo vai na descrição do `execute`, e ela era
  montada uma vez, com todas as tools. Num servidor com permissão por usuário, quem não
  tinha acesso a uma tool via a descrição dela (a chamada já era recusada pelo
  `call_tool`). Agora o catálogo é montado a cada `tools/list` com o `tool_filter` e o
  `tool_description` da requisição, igual ao `search`/`get_schema`. Mesma correção no
  port JS (`jangada-ai` 1.1.2 no npm, `discovery: false`).

## [1.14.1] - 2026-11-07

### Corrigido
- **Agent: tool que devolve dict/list ia como repr do Python.** `Agent.run`/`arun`
  faziam `str(saida)` antes de `call.result`, então o modelo recebia
  `{'sku': 'A1', 'ativo': True}` (não é JSON). Agora dict, list e tuple vão como JSON,
  igual ao loop de tools do `LLM` e ao caminho MCP. No port JS o mesmo ponto mandava
  `"[object Object]"`.

## [1.14.0] - 2026-11-07

### Adicionado
- **Observability envia os tokens detalhados.** A observation ganha os campos opcionais
  `reasoningTokens`, `cacheReadTokens`, `cacheWriteTokens` e `serverToolRequests` (de
  `usage`). O painel passa a recalcular o custo no servidor com o catálogo atual e a
  mostrar reasoning e cache em separado. Motivo: cliente via no painel metade do custo
  cobrado pelo Google (thinking do Gemini). `promptTokens`, `completionTokens` e
  `costUsd` seguem iguais.

### Corrigido
- **Corrida no refresh de preços.** Na 1ª chamada de um processo novo, `compute_cost`
  disparava o refresh em background e calculava com a tabela embutida antes de a thread
  terminar, mesmo havendo cache válido em `~/.cache/jangada/prices.json`. Modelo que só
  existe no catálogo remoto saía com `cost=None` (ou casava uma regra genérica errada).
  Agora o cache em disco é aplicado de forma síncrona antes do 1º cálculo (mesmo
  vencido), e a rede só roda em background quando o cache está vencido ou ausente.
  Threads concorrentes na 1ª chamada esperam essa leitura. `JANGADA_NO_PRICE_REFRESH`
  desliga as duas etapas.

## [1.13.2] — 2026-11-03

### Corrigido
- **Cliente async preso a um event loop fechado.** O cliente async do SDK (httpx/aiohttp)
  ficava guardado no provider e preso ao loop da 1ª requisição. Usar o mesmo `LLM` em
  dois `asyncio.run` seguidos, ou chamar `Graph.run` de novo, falhava com
  `RuntimeError: Event loop is closed`. Agora, quando o loop muda e o anterior já
  fechou, a lib refaz os clientes que ela mesma criou (inclusive o `client.aio` do
  Gemini, o client da Mistral e o cliente da Responses API do Groq/Azure). Cliente
  injetado pelo usuário não é trocado. Achado ao revisar o exemplo de `Graph` da doc.

### Documentação
- `flows`: exemplos de `Flow` com o builder `.step()` (a doc mostrava `Flow([Step(...)])`,
  que não existe) e de `Graph` com `node`/`route`/`parallel` de verdade.
- `rag`: tabela de embeddings inclui Mistral, Ollama, Azure OpenAI e OpenRouter.
- `guardrails`: `check_history` na tabela de parâmetros do `ScopeGuard`.

## [1.13.1] — 2026-11-03

### Corrigido
- **`GeminiInteractions.run` com tools**: o `function_result` ia como lista de partes
  (`[{"type": "text", ...}]`), que a API trata como resposta multimodal e o
  `gemini-2.5-flash` recusa com 400 ("Multimodal function responses are not
  supported for this model"). Agora vai como texto simples. Achado no teste ao vivo
  do port JS (`jangada-ai` no npm), que tinha o mesmo defeito.

## [1.13.0] — 2026-11-02

### Adicionado
- **Quem chamou, dentro das ferramentas de um servidor MCP**: `request_headers()` devolve
  os headers HTTP da chamada atual e `current_user()` devolve um
  `CurrentUser(id, email, name, claims)` lido dos headers `x-jangada-user-*` e
  `x-jangada-claims` que o gateway do jangada Cloud manda (modos "Login do jangada" e
  "OAuth externo"). Vale em tools sync e async, no `tool_filter` e no
  `tool_description`, com o SDK `mcp` 1.x e 2.x, com ou sem sessão. `None`/`{}` no stdio.
  Exemplo: `examples/mcp_current_user_example.py`; testes em
  `tests/test_mcp_request_context.py`.

## [1.12.0] — 2026-11-01

### Adicionado
- **`stream_complete()` / `astream_complete()`**: streaming para agentes com tools —
  eventos `StreamEvent("text")` enquanto o modelo escreve e um `StreamEvent("done")`
  com a `Completion` igual à de `complete` (`tool_calls`, `usage`, `cost`,
  `finish_reason`). Streaming real em Anthropic (`messages.stream` +
  `get_final_message`) e em OpenAI/Azure/DeepSeek (stream cru remontado pelo
  `ChatCompletionStreamState` do SDK, sem exigir tools `strict`); nos demais, a chamada
  normal entregue como um único pedaço — nunca perde custo nem tool call. Retry e
  fallback antes do 1º evento; observabilidade com a capability `streaming`.
  `Provider.stream_events`/`astream_events` com padrão na base. Exemplo:
  `examples/stream_complete_example.py`; testes em `tests/test_stream_complete.py`.

## [1.11.0] — 2026-10-31

### Adicionado
- **Observabilidade multi-tenant**: `observability_session(api_key=..., endpoint=...)`
  troca as credenciais só dentro do `with` (via `ContextVar`) — uma chave de projeto
  por empresa no mesmo processo, sem mexer em `os.environ`. Com `api_key` no escopo a
  observabilidade liga mesmo sem `JANGADA_OBSERVABILITY=true`; threads/tasks
  concorrentes não se misturam e um `with` interno herda a chave do externo.
  `feedback()` ganhou `api_key=`/`endpoint=` e usa as credenciais do escopo.
  Exemplo: `examples/observability_multitenant_example.py`. Testes sync e async em
  `tests/test_observability_auto.py`.

## [1.10.5] — 2026-10-28

### Adicionado
- **`tool_description=` em `serve_mcp`/`build_mcp_server`/`build_mcp_app`** (e em
  `CodeMode.wrap`): função `(nome, descrição) -> descrição | None` chamada a cada
  requisição para cada tool mostrada — no `tools/list` (inclusive `execute` e as tools
  `direct`) e, no Code Mode, no `search` e no `get_schema`. Serve para instruções por
  usuário/tenant (ex.: regras da empresa para uma tool), lidas de um `ContextVar` posto
  pelo middleware, como no `tool_filter`. `None` mantém a descrição original.
  Teste: `test_tool_description_por_requisicao`.

## [1.10.4] — 2026-10-28

### Adicionado
- **Anotações MCP nas tools**: `Tool.annotations` (`readOnlyHint`, `destructiveHint`,
  `idempotentHint`, `openWorldHint`, `title`) vai no `tools/list`. Clientes como Claude
  e ChatGPT usam isso para pedir confirmação ao usuário antes de uma tool que altera dados.
- **`CodeMode(direct=[...])`**: tools que ficam fora do sandbox, como tools comuns ao lado
  de `search`/`get_schema`/`execute`. O `execute` não as chama e o `search` não as lista,
  então cada chamada passa pela aprovação do cliente (humano no circuito), o que não
  acontece com chamadas dentro de um `execute` já aprovado. O `tool_filter` vale para elas.
- **`CodeMode(execute_annotations=...)`** para anotar o `execute` (ex.: só leitura quando
  tudo que ficou no sandbox só lê). `search` e `get_schema` saem com `readOnlyHint: true`.
  Teste: `test_code_mode_direct_fica_fora_do_sandbox_com_anotacoes`.

## [1.10.3] — 2026-10-28

### Adicionado
- **`tool_filter=` em `serve_mcp`/`build_mcp_server`/`build_mcp_app`**: função sem
  argumentos chamada a cada requisição que devolve os nomes das tools liberadas (ou
  `None` para todas). Serve para permissões por usuário/tenant num servidor HTTP
  compartilhado: o middleware põe as permissões num `ContextVar` e o filtro as lê.
  A tool fora da lista some do `tools/list` e responde como desconhecida no
  `tools/call`. No Code Mode as meta-ferramentas continuam visíveis e o filtro vale
  dentro delas (`search`, `get_schema` e o `call_tool` do sandbox).
  `CodeMode.wrap` ganhou o mesmo `tool_filter=` (keyword, opcional).
  Testes: `test_build_mcp_app_tool_filter_por_requisicao`,
  `test_tool_filter_esconde_e_bloqueia_no_sandbox`.

## [1.10.2] — 2026-10-27

### Adicionado
- **Identidade do servidor MCP** em `serve_mcp`/`build_mcp_server`/`build_mcp_app`:
  `title=`, `version=`, `website_url=` e `icons=` vão no `serverInfo` do `initialize`,
  que é de onde clientes como o Claude tiram o nome e o **ícone do conector**.
  `icons` aceita URLs ou dicts no formato do protocolo (`{"src", "mimeType", "sizes"}`).
  O que o `mcp` instalado não suportar é ignorado com um `UserWarning`, sem derrubar o
  servidor: o `mcp` 1.x não tem `title`. Validado com `mcp` 1.28 e 2.3.
  Teste: `test_build_mcp_server_identidade_no_server_info`.

## [1.10.1] — 2026-10-27

### Corrigido
- **`build_mcp_app` reutilizável entre ciclos de lifespan.** O app criava um único
  `StreamableHTTPSessionManager`, cujo `run()` só aceita uma chamada por instância;
  quando o lifespan roda de novo (Mangum na AWS Lambda dispara startup+shutdown a
  cada invocação de um container quente), a segunda chamada falhava com
  `LifespanFailure`. Agora cada ciclo de lifespan cria o seu manager — um app pronto
  (inclusive envolvido por rotas próprias, como OAuth) pode ser servido pelo Mangum
  sem ser remontado a cada chamada. Teste: `test_build_mcp_app_lifespan_reentrante`.

## [1.10.0] — 2026-10-27

### Adicionado
- **Code Mode no servidor MCP** (`serve_mcp`/`build_mcp_server`/`build_mcp_app`,
  parâmetro `code_mode=True` ou `CodeMode(...)`). Em vez de expor cada ferramenta,
  o servidor expõe só `search` (busca BM25 por nome/descrição), `get_schema`
  (parâmetros em `brief`/`detailed`/`full`) e `execute` (Python que chama as tools
  via `await call_tool(nome, params)`). Mesmo padrão do Code Mode da
  Cloudflare/FastMCP: o contexto não cresce com o catálogo e várias chamadas
  encadeadas cabem numa ida só. O código roda no sandbox **Monty**
  (`pydantic-monty`), sem filesystem/rede/env, com limites padrão de 30 s e 100 MB
  (`limits=`). `CodeMode(discovery=False)` põe o catálogo na descrição do
  `execute`. Novo extra **`jangada-ai[code-mode]`**. Docs: `docs/mcp.md`
  (seção "Code Mode"); exemplo: `examples/mcp_code_mode_example.py`. Validado com
  `mcp` 1.x e 2.x (e2e por stdio com o `MCPClient`).

### Alterado
- `jangada_ai/prices.json` (fallback offline) ressincronizado com o catálogo da LP
  (`claude-haiku-5.5`, `claude-sonnet-5.5`, `gpt-6.1-sol`).

## [1.9.4] — 2026-10-15

Compatibilidade com o **Gemini 4 Argon** (model id `gemini-4-argon`), que atingiu
**GA em 2026-10-13**. Mesma família de contrato do Gemini 3.x: usa `thinking_level`
(LOW/MEDIUM/HIGH) e **rejeita `thinking_budget` com 400**, além de ignorar/recusar
sampling (`temperature`/`top_p`/`top_k`).

> Numeração: a v1.9.3 está reservada pelo PR aberto da compatibilidade com o
> Claude Sonnet 5.5 (forced tool use); por isso este release é 1.9.4. Se aquele PR
> for descartado, renumerar para 1.9.3 no merge.

### Corrigido
- **`thinking_budget` no Gemini 4 Argon vazava cru e dava 400.** O profile que
  converte `thinking_budget` → `thinking_level` casava só `gemini-3`; o
  `gemini-4-argon` escapava e recebia o `thinking_budget` cru (HTTP 400 na API) —
  mesma classe de regressão do `gpt-6-sol` que escapava do profile `gpt-5`. A regex
  do profile de thinking do Gemini agora abrange `gemini-3` em diante
  (`gemini-(?:[3-9]|[1-9]\d)`), preservando o invariante "trocar de modelo sem mudar
  código". O Gemini 2.5 segue em sua própria regra (`thinking_budget` nativo). Fontes:
  ai.google.dev/gemini-api/docs/thinking e .../docs/latest-model. Testes:
  `tests/test_adapters.py::test_profile_gemini4_argon_herda_regra_do_3x` (+ o
  `test_profile_gemini25_nao_e_capturado_pela_regra_3mais`).

### Preços (`prices.json` da LP; snapshot embutido ressincronizado)
- **NOVO** `gemini-4-argon` **$2/$10** (cache read $0.10), preço introdutório vigente
  até 30/11/2026 — **dobra para $4/$20 em 01/12/2026** (reavaliar na virada). Sem
  entrada, caía em `cost=None` (nenhum pattern `gemini-4` no catálogo).

## [1.9.3] — 2026-09-30

Compatibilidade com o **Claude Sonnet 5.5** (`claude-sonnet-5-5`), lançado em
2026-09-28, que herda o mesmo breaking change do Opus 5.5: **forced tool use não
é mais aceito**.

### Corrigido
- **`parse()`/`aparse()` no Sonnet 5.5 dava 400.** O structured output da Anthropic
  força uma tool (`tool_choice={"type":"tool"}`); o Sonnet 5.5 rejeita forced tool
  use (`tool_choice` `"tool"`/`"any"` → 400 `invalid_request_error`), como já
  acontecia no Opus 5.5 / Fable 5.1 / Mythos 5.1. O regex `_NO_FORCED_TOOLS` não
  cobria `sonnet-5-5`. Agora esse modelo também usa `tool_choice="auto"` + **strict
  tool use** no `parse` — a migração recomendada oficialmente. Fonte:
  platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5.
- **`complete(tools=…, tool_choice=…)` com escolha forçada no Sonnet 5.5**
  (`"required"`/`"any"`/nome de tool) agora levanta `UnsupportedError` claro em vez
  de deixar a API devolver um 400 cru.

### Preços
- **Nenhuma mudança.** O Sonnet 5.5 custa **$2/$10** (idêntico ao Sonnet 5) e já é
  coberto pelo pattern genérico `claude-sonnet-5` no `prices.json`. O cache
  (read $0.20 = 10% do input; 5m write $2.50 = 1.25×) sai correto pelo
  multiplicador de família `claude` (`_CACHE_MULT` = 0.1×/1.25×) — sem entrada
  explícita, diferente do Opus 5.5 (cache read 5%) e Fable/Mythos 5.1 (2.5%).

## [1.9.2] — 2026-09-23

Compatibilidade com o **Claude Opus 5.5** (e **Fable 5.1** / **Mythos 5.1**), lançados em
2026-09-22, que trazem um breaking change: **forced tool use não é mais aceito**.

### Corrigido
- **`parse()`/`aparse()` no Opus 5.5 / Fable 5.1 / Mythos 5.1 dava 400.** O structured output
  da Anthropic força uma tool (`tool_choice={"type":"tool"}`); esses modelos
  rejeitam forced tool use (`tool_choice` `"tool"`/`"any"` → 400
  `invalid_request_error`). Agora, nesses modelos, o `parse` usa
  `tool_choice="auto"` + **strict tool use** (`strict: true` + `additionalProperties:
  false` no schema) — a migração recomendada oficialmente. Os demais modelos Claude
  seguem no tool-forcing de sempre. Fonte:
  platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5.
- **`complete(tools=…, tool_choice=…)` com escolha forçada no Opus 5.5 / Fable 5.1 / Mythos 5.1**
  (`"required"`/`"any"`/nome de tool) agora levanta `UnsupportedError` claro em vez
  de deixar a API devolver um 400 cru.

### Preços (`prices.json` da LP; snapshot embutido ressincronizado)
- **NOVO** `claude-opus-5-5` **$4/$20** (o genérico `claude-opus` cobrava $5/$25).
- **NOVO** `gpt-6-sol` **$2/$10** e `gpt-6-luna` **$0.10/$0.50** (antes caíam em
  `cost=None`). `gpt-6-astra` $10/$50 já estava no catálogo.

## [1.9.1] — 2026-09-23

Correções achadas usando a lib no Jangada Studio, com modelos novos da OpenAI.

### Corrigido
- **`gpt-6-*` (e qualquer `gpt-N` a partir do 5) recebiam `max_tokens`** e a API
  devolvia 400 ("Use 'max_completion_tokens' instead"). A regra de perfil do
  gpt-5 agora cobre a família inteira (`gpt-5.x`, `gpt-6-*`…), mantendo de fora
  as variantes `*-chat-*`.
- **Modelos que recusam function tools no chat.completions** (ex.:
  `gpt-5.6-luna`: "Function tools with reasoning_effort are not supported …
  use /v1/responses") agora funcionam: na primeira recusa a OpenAI/Azure troca
  para a Responses API e lembra do modelo, e as próximas chamadas com `tools=`
  já vão direto (sync e async). Groq e demais sem Responses API não mudam.

## [1.9.0] — 2026-09-18

Release de auditoria completa do código (≈90 achados corrigidos) + três
features novas: **tools nativas** (web search, code execution, url context,
file search, maps…) com API única entre providers, **provider Ollama** e a
**Interactions/Agents API do Gemini** (Deep Research).

### ⚠️ Mudanças de comportamento (leia antes de atualizar)
- **`fetch_url`/`http_request` (prebuilt) bloqueiam rede interna por padrão**
  (loopback, privada, link-local — ex.: `169.254.169.254` —, `file://`), também
  em redirects, e limitam o corpo a 5 MB. Para serviço interno:
  `allow_private=True` ou `JANGADA_HTTP_ALLOW_PRIVATE=1`.
- **`run_agent` e `Agent` só executam tools MCP realmente oferecidas ao modelo**
  (`allowed_tools` agora vale na execução, não só na listagem).
- **OpenAI/Azure com qualquer tool nativa → Responses API** (não chat.completions).
- **`.env` acima da raiz do projeto (ou do HOME) não é mais auto-carregado.**
- **Cache**: hit devolve uma **cópia** com `cost=0.0` e `cached=True`; a chave
  inclui o schema do `parse`; o `SemanticCache` separa por system/histórico/imagens.
- **`ScopeGuard`** checa só a fala nova do usuário (`check_history=False` por padrão).
- **Custo mais fiel**: tokens de cache e de thinking agora são contados
  (`input_tokens` = total com cache; Gemini `output_tokens` inclui thoughts) e
  precificados; casamento de modelo em `pricing` ganhou fronteira (ex.:
  `claude-opus-4` volta a 15/75; versão sem regra devolve `None` em vez de herdar
  preço errado).
- **Gemini**: `ToolCall.id` passa a ser o `id` da API (ou `"nome#i"`), não o nome
  da função; prompt bloqueado por safety → `BadRequestError` (sem retry/fallback).
- **`Graph(max_steps=50)`**; nomes reservados (`system`, `params`, `tools`…) em
  nós/steps/variáveis → `ValueError`; `then()/route()` em nó paralelo → erro.
- **A2A**: `tasks/cancel` de task terminal → `-32002`; `-32603` não expõe `str(e)`;
  `Agent.card()` sem `skills[].parameters` (vão como `tags`), com `protocolVersion`.
- **pgvector** acima de 2000 dims indexa via `halfvec` (pgvector ≥ 0.7); `add()`
  devolve a contagem realmente inserida.
- **RAG**: prompt default com contexto delimitado (`<contexto>`) e instrução
  anti-injection; no híbrido, `min_score` refere-se à similaridade vetorial.
- **MCP `call_tool`** não repete sozinho em timeout de leitura (evita efeito
  colateral duplicado) — opt-in `retry_tools=True`.

### Added
- **Tools nativas / server-side** (`jangada_ai.native_tools`): `web_search`,
  `web_fetch`/`url_context`, `code_execution`, `file_search`, `google_maps`,
  `computer_use`, `image_generation` e o escape hatch `native_tool(provider, spec)`
  (repassa o objeto/dict nativo do SDK). Misturáveis com function tools em
  `tools=[...]`. Saída normalizada: `Completion.citations`,
  `Completion.server_tool_calls`, `usage["server_tool_requests"]`; blocos nativos
  que a API exige de volta (Anthropic `encrypted_content`, Gemini
  `tool_call`/`tool_response` + `thought_signature`, output items da OpenAI) são
  preservados em `Message.metadata` e reenviados intactos. Anthropic continua
  `pause_turn` sozinho. Matriz: Gemini/Vertex, Anthropic, OpenAI/Azure
  (Responses), Groq (`groq/compound*` e `browser_search`/`code_interpreter` no
  gpt-oss), OpenRouter (plugin `web`), Mistral (Conversations API: web search,
  code interpreter, image generation, document library), Bedrock (Nova
  `nova_grounding`/`nova_code_interpreter`) e Ollama (web search/fetch executados
  pelo adapter; exige `OLLAMA_API_KEY`). DeepSeek não tem tools nativas.
- **Custo de server tools**: `compute_cost(..., provider=)` soma a taxa por chamada
  (`tool_fees` no catálogo; `register_tool_fee`/`tool_fee_for`) — ex.: web search
  Anthropic/OpenAI US$10/1k, Gemini 3.x US$14/1k queries. Entra em `Completion.cost`.
- **Provider `ollama`** (extra `jangada-ai[ollama]`, API nativa): local e Ollama
  Cloud, `num_ctx`/`keep_alive`/`think` via `extra=`, `format`=JSON Schema no
  `parse`, tools com schema aninhado, vision, embeddings em lote,
  `provider.web_search`/`web_fetch`.
- **`GeminiInteractions`** (`jangada_ai.interactions`): Interactions API —
  `create`/`stream`/`get`/`cancel`/`wait`, loop de function calling (`run`),
  `deep_research()` em background com polling. Exige `google-genai>=2.3`. Preview.
- `LLM.close()`/`aclose()` + context manager; `Provider.close()`/`aclose()`.
- `profile_model=` (ex.: Azure: deployment com regras do modelo base); aliases de
  perfil `vertex→gemini`, `azure→openai`; regra da série o1/o3/o4.
- `Flow.arun`; API async do RAG (`aadd_texts`, `aadd_document`, `asearch`,
  `aask`…), `Reranker.arerank`, `aexpand_queries`/`acompress_results`,
  `PromptVersion.apull`/`apush`.
- `REMOVE` (sentinela para remover param em `with_params`), `coerce_args`,
  `Completion.cached`, `provider.last_stream` (usage/finish do stream).
- Observabilidade: `auto_report_error` (chamadas que falharam viram observation
  `ERROR`), `started_at` real, fila limitada com `dropped_count()`.
- Arquivos: PDF em `mode="vision"` renderizado por página (`pypdfium2`, agora no
  extra `files`), detecção de formato por conteúdo, CSV cp1252/latin-1.
- MCP: `on_sampling_request`, `retry_tools`; `serve_mcp`/`build_mcp_app` com
  `auth_token`, `allowed_hosts`/`allowed_origins` (DNS rebinding); A2A com
  limites/TTL e `/.well-known/agent-card.json`.
- `validar_cnpj`/`consultar_cnpj` aceitam o **CNPJ alfanumérico** (vigente desde
  jul/2026).
- CI: `tests/test_sdk_contracts.py` (contrato com os SDKs reais), matriz com
  todos os SDKs no gate de publicação e workflow diário `sdk-latest.yml`.

### Fixed
- **Anthropic com `anthropic>=1.0`**: `temperature`/`top_p`/`top_k` davam
  `TypeError` (o SDK removeu da assinatura) — agora vão por `extra_body`.
- **Guardrails pulados em chamadas concorrentes** (`asyncio.gather`/threads) —
  flag de reentrância virou `ContextVar`.
- **Squad hierárquico**: bloqueava o event loop no `arun`, perdia veto de tool
  (`on_tool_call`) e MCP do gerente e não somava custo dos membros.
- **RAG híbrido no pgvector/Mongo duplicava resultados** (RRF por `id()`);
  `parent_document`/`compress` corrompiam o índice em memória.
- **Gemini**: parâmetro de tool chamado `title` sumia do schema.
- **Streams**: chunk com `choices=[]` (Azure) quebrava; streams agora fecham ao
  abandonar; Bedrock `astream` classifica erro no meio do stream.
- Respostas vazias/recusas (`choices=[]`, sem `tool_use`, `parsed=None`) viravam
  `IndexError`/`StopIteration` crus — agora erros normalizados com failover.
- `LengthFinishReasonError` → `TruncatedError`; schema strict completa `required`.
- `int | None` em tools no Python 3.10–3.13; parâmetro `BaseModel` em tools.
- `transcribe(debug=True)`, `detect` (dimensões validadas antes da chamada paga),
  `calculator` (expoente sem limite travava), `max_retries<0`, template com
  `{{ _privado }}`, parser de `.env` (`export`, comentário inline, BOM).
- Preços: Opus 4/4.1, `gpt-5-pro`, `o3-mini` etc. pegavam preço de outra variante;
  refresh remoto valida payload (https, tamanho, ReDoS) e não acumula regras.
- Cache: evicção limpa o vector store; erro no cache não derruba a chamada.
- MCP: reconexão travada após falha no `aclose()`, timeout ignorado no stdio,
  detecção de SSE com query string; compatível com **mcp 2.x**.

### Changed
- Pins: `mcp>=1.0,<3`, `google-genai>=1.21`, novo extra `ollama>=0.6`,
  `pypdfium2` no extra `files`; `all` inclui `ollama`, `mcp` e `pypdfium2`.
  Classifier Python 3.14.
- Embeddings OpenAI/Azure/OpenRouter (lotes de 256) e Mistral (128) fatiados.
- Snapshot de preços embutido ressincronizado com a LP.

## [1.8.8] — 2026-09-17

### Fixed
- **`MCPClient._conectar_com_cooldown`: 2ª regressão no cooldown — o
  timestamp cacheado era de ANTES da tentativa, não de quando ela falhou.**
  Se `connect()`/`reconnect()` demorasse mais que o próprio
  `_RECONEXAO_COOLDOWN_S` (caso real: tentativa de ~30s vs cooldown de 5s), o
  cache já nascia "expirado" pro próximo da fila, que tentava de novo (e
  esperava os mesmos ~30s) em vez de reaproveitar o erro. Reproduzido: 5
  chamadas simultâneas com tentativa de 0,6s e cooldown de 0,1s geravam 5
  tentativas em vez de 1. Corrigido: o timestamp agora é capturado depois de
  `fn()` falhar, não antes de chamá-lo.

## [1.8.7] — 2026-09-17

### Fixed
- **`MCPClient(keep_alive=True)`: regressão no fix de cooldown da 1.8.6 —
  `AttributeError` em vez de `APIConnectionError` quando a reconexão falhava
  de verdade.** `reconnect()` chama `aclose()` (zera `self._session`) ANTES
  de `connect()` falhar. As chamadas que só esperavam a vez no lock
  comparavam `self._session` (agora `None`) contra a sessão antiga que elas
  mesmas usaram — a comparação dava `False`, então caíam direto no
  `getattr(self._session, metodo)` com `_session=None` em vez de passar pelo
  `_conectar_com_cooldown` (que repropagaria o erro certo). Reproduzido: 5
  chamadas simultâneas com o servidor fora do ar geravam 1
  `APIConnectionError` + 4 `AttributeError`. Agora a condição também cobre
  `self._session is None`.

## [1.8.6] — 2026-09-17

### Fixed
- **`MCPClient` com `keep_alive=True`: double-check do lock comparava com a
  sessão errada.** A referência da sessão que falhou era lida DENTRO do
  `except` (depois da falha), não antes da chamada — se outra chamada
  concorrente já tivesse reconectado nesse meio-tempo, a comparação lia o
  `self._session` já trocado e concluía errado que "ninguém reconectou
  ainda", reconectando de novo por cima de uma sessão já boa. Agora a sessão
  usada é capturada ANTES do `try`.
- **`MCPClient` com `keep_alive=True`: reconexão em fila quando o servidor
  está fora do ar.** Cada chamada esperando a vez no lock tentava reconectar
  de novo, cada uma esperando o timeout completo (5 chamadas × 30s = ~150s
  pra 5ª falhar). Agora tem um cooldown curto (5s): dentro dele, a próxima
  chamada repropaga o MESMO erro em vez de tentar de novo.
- **`run_agent(tools=, allowed_tools=)`/`Agent(mcp_tools_cache=,
  mcp_allowed_tools=)` ignoravam o filtro em silêncio** quando a lista de
  tools já vinha pronta — mesma classe de bug corrigida no caminho do Gemini
  (1.8.4), mas aqui a correção é aplicar o filtro (é possível), não levantar
  erro.
- **Gemini: resposta vazia intermitente com tools tratada como resposta
  final.** Confirmado por um usuário (não é bug da jangada, é o próprio
  Gemini: ~8% das chamadas com tools devolvem `parts=None`/`finish_reason=
  STOP`/0 tokens de saída). Agora levanta `ServerError`, que já entra no
  retry-com-backoff e no fallback existentes.

## [1.8.5] — 2026-09-17

### Fixed
- **`MCPClient._paginated`: o limite defensivo de 10.000 páginas da 1.8.4
  truncava a lista em SILÊNCIO ao ser atingido** — exatamente o bug original
  de paginação (pré-1.8.3), só que disfarçado atrás do limite novo. Agora
  bater no limite sem esgotar o `nextCursor` emite um `UserWarning`.
- **`MCPClient` com `keep_alive=True`: reconexão concorrente sem lock.**
  Várias chamadas concorrentes que percebiam a conexão caída ao mesmo tempo
  disparavam reconnects concorrentes (cada um fechando/reabrindo a conexão por
  cima do outro). Agora um `asyncio.Lock` + double-check garante que só a
  primeira chamada reconecta de verdade; as demais esperam e reaproveitam a
  sessão nova.

### Added
- **`run_agent(..., tools=)`**: pula o `list_tools()` do MCP (e o round-trip)
  quando a lista já foi listada antes — evita relistar as tools em toda
  chamada (ex.: um chatbot chamando `run_agent` por mensagem).
- **`Agent(..., mcp_tools_cache=)`**: mesma ideia para `Agent.arun`/`astream`.

## [1.8.4] — 2026-09-17

### Fixed
- **`MCPClient.__aenter__`: a conversão de erro de conexão da 1.8.3 não
  cobria o caso relatado originalmente.** Num servidor que recusa a conexão
  HTTP (400/403) via streamable-http, a causa real (`HTTPStatusError`) só
  aparece ao FECHAR o task group do transporte — dentro do próprio
  `await self._stack.aclose()`, chamado dentro do `except`. Sem `try/except`
  nesse `aclose()`, a exceção que ELE levantava escapava crua (pulava a
  conversão), e o `exc` original era só um `CancelledError` "puro" das tasks
  irmãs — a 1.8.3 só cobria o caso em que a causa real já vinha agrupada no
  `exc` ORIGINAL (via SSE). Agora, se o `aclose()` levantar, é a exceção QUE
  ELE levantou que decide a conversão. Reportado pelo mesmo usuário que
  reportou os 4 bugs da 1.8.3, ao validar a correção.
- **`allowed_tools`/`require_approval` do `MCPServer` eram ignorados em
  silêncio no caminho novo do Gemini** (abaixo) — no Anthropic/OpenAI/Groq
  esses campos realmente filtram/gateiam; ignorá-los em silêncio faria o
  MESMO `MCPServer` se comportar diferente por provider. Agora levanta
  `UnsupportedError` em vez de seguir calado.
- **`MCPClient._paginated`: cursor repetido não era o único jeito de travar** —
  um servidor que sempre devolve um cursor DIFERENTE (nunca repete, nunca
  esgota) ainda rodaria pra sempre. Adicionado limite defensivo de páginas
  (`_MAX_PAGINAS_MCP = 10_000`), além da checagem de cursor repetido.

### Added
- **`MCPClient`: transporte SSE** — detecta `/sse` na URL (ou `transport="sse"`
  explícito) e usa `mcp.client.sse.sse_client` (comum em servidores FastMCP).
- **`MCPClient(auth_token=, timeout=)`** — `auth_token` vira header
  `Authorization: Bearer ...` (sem sobrescrever um header explícito);
  `timeout` é repassado ao transporte HTTP.
- **`MCPClient`: conexão reaproveitável** — `connect()`/`aclose()`/`reconnect()`
  explícitos (fora do `async with`) e `keep_alive=True` (conecta sozinho na 1ª
  chamada; reconecta UMA vez se uma chamada falhar com algo que parece conexão
  caída — não repete em erro de lógica da tool). `ping()` para health check.
- **`allowed_tools`** em `mcp_tools()`/`run_agent()`/`Agent(mcp_allowed_tools=)`
  — filtra as tools do MCP pelo nome antes do modelo vê-las.
- **`run_agent`/`Agent.run`/`Agent.arun`**: `history=` (turnos anteriores,
  `prompt=None` continua só do histórico); `on_tool_call`/`on_tool_result`
  (sync ou async; `on_tool_call` devolvendo `False` veta a chamada);
  `Completion`/`AgentResult` devolvidos ganham `tool_trace`, `iterations`
  (já existia em `AgentResult`), `stopped_by_limit` (idem), e em `run_agent`
  também `usage_total`/`cost_total`/`cost_complete` agregados do loop inteiro.
- **Gemini + `MCPServer(url=...)` no `acomplete`** — em vez de levantar
  `UnsupportedError` sempre, abre um `MCPClient` próprio (escopado à chamada) e
  entrega a sessão ao `automatic_function_calling` do SDK. Precisa do extra
  `[mcp]`. Se o `MCPServer` tiver `allowed_tools`/`require_approval` (que o SDK
  do Gemini não tem como honrar nesse caminho), levanta `UnsupportedError` em
  vez de ignorar em silêncio. No `complete()` (sync) continua `UnsupportedError`.
- **`make_sampling_callback`**: agora honra `temperature`/`stopSequences` do
  pedido de sampling, e mensagens com imagem (`ImageContent` → `ImagePart`),
  não só texto.
- **`tool_result_text`** (renomeado de `_result_text`, agora público) e
  **`mcp_tools`** exportados em `jangada_ai.__init__`.
- **`MCPClient._paginated`**: para se o servidor repetir o mesmo `nextCursor`
  (bug do servidor), em vez de travar num loop infinito.

## [1.8.3] — 2026-09-17

### Fixed
- **`run_agent`/`Agent` (MCP): 4 bugs reais** encontrados numa revisão externa
  do código-fonte da 1.8.2 (agradecemos o report detalhado!):
  - `isError=True` do resultado de uma tool MCP (chamada bem-sucedida, mas a
    tool reportou falha) era tratado como sucesso — o modelo nunca sabia que
    a tool falhou. Agora vira `is_error=True` no tool_result, em
    `run_agent` **e** `Agent._exec_async`.
  - `MCPClient.list_tools`/`list_resources`/`list_prompts` ignoravam
    `nextCursor` — servidores com muitas tools/resources/prompts (paginados)
    devolviam só a 1ª página, em silêncio. Agora seguem o cursor até esgotar.
  - Bater em `max_iterations` com `tool_calls` ainda pendentes devolvia a
    resposta parcial sem nenhum sinal de que não era a final. `run_agent`
    agora emite `UserWarning`; `Agent.run`/`arun` também marcam o novo campo
    **`AgentResult.stopped_by_limit`**.
  - `MCPClient.__aenter__` não tinha `try/except` — uma falha real de conexão
    (ex.: HTTP 403 de token inválido) chega envelopada num `ExceptionGroup` do
    `anyio` ao lado de um `CancelledError` das tasks irmãs, e escapava crua
    (já visto derrubando o startup de um FastAPI). Agora converte para
    `APIConnectionError` com a causa real (`status_code`/mensagem); um
    `CancelledError` "puro" (cancelamento legítimo, sem causa agrupada)
    continua sendo repropagado sem alteração.

## [1.8.2] — 2026-09-16

### Fixed
- **Gemini: `function_response` mandava `role="tool"`, que nunca existiu na API
  do Gemini** (só aceita `role="user"`/`"model"` em `Content`). Passava
  despercebido em modelos com validação de role frouxa (`gemini-3-flash-preview`)
  e estourava `400 INVALID_ARGUMENT` ("Role 'tool' is not supported") em
  modelos com validação estrita (`gemini-3.8-flash`) — qualquer `Agent`/
  `MCPClient`/tool calling que fizesse uma segunda rodada quebrava. Corrigido
  em `_contents()` (`providers/gemini.py`) para `role="user"` (mesmo
  tratamento que o Anthropic já dava). Reportado por um usuário da lib —
  obrigado! Teste de regressão em `tests/test_tools.py`.

## [1.8.1] — 2026-09-07

### Changed
- **Metadados do pacote**: `Homepage` passa a apontar para
  [jangada.dev.br](https://jangada.dev.br) em vez do repositório, que já era o
  `Repository`, e entra `Documentation` para
  [docs.jangada.dev.br](https://docs.jangada.dev.br). Também entra um link
  `Maintainer`. São os links que o PyPI exibe na lateral da página do pacote.
- **README**: crédito de manutenção no rodapé.

Release apenas de metadados e documentação: nenhuma mudança de código, API ou
comportamento.

## [1.8.0] — 2026-09-07

### Added
- **`jangada_ai.prebuilt.br`**: conectores de serviços brasileiros para
  `tools=[...]`, **dep-free e sem chave** (nenhuma env, nenhum cadastro).
  Validação de CPF/CNPJ (`validar_cpf`/`validar_cnpj`/`validar_documento`,
  `cpf_valido`/`cnpj_valido`, `formatar_cpf`/`formatar_cnpj` — algoritmo puro de
  dígito verificador, sem rede) e dados públicos via
  [BrasilAPI](https://brasilapi.com.br) (sem autenticação): `consultar_cep`,
  `consultar_cnpj` (cadastro na Receita), `consultar_banco`, `feriados_nacionais`,
  `consultar_ddd`, `taxas_juros` (SELIC/CDI/IPCA). Reexportado no topo de
  `jangada_ai.prebuilt`. Shapes de resposta da BrasilAPI validados ao vivo
  (`cep/v2`, `cnpj/v1`, `banks/v1`, `feriados/v1`, `ddd/v1`, `taxas/v1`).

## [1.7.0] — 2026-08-24

### Added
- **Provider DeepSeek** (`provider="deepseek"`, extra `[openai]`): reusa o
  adapter `_OpenAICompatible` com `base_url` próprio — mesma receita do
  OpenRouter (só o SDK `openai` apontando pra outra URL/chave). Modelos
  `deepseek-v4-flash` (rápido/barato), `deepseek-v4-pro` (raciocínio) e
  `deepseek-v4-flash-vision-exp` (vision). Modo `thinking` (raciocínio) via
  `extra=` — o adapter empacota em `extra_body` automaticamente, já que o
  campo não faz parte do schema típado do SDK oficial da OpenAI. Sem JSON
  Schema estrito (a API não tem modo baseado em schema — `parse`/`aparse` vão
  direto pro JSON Object mode), sem MCP server-side (Responses API do
  DeepSeek só tem `function`/`web_search`) e sem transcrição de áudio — os
  três levantam `UnsupportedError` em vez de falhar silenciosamente. Doc
  (`docs/llm-deepseek.md`), exemplo (`examples/deepseek_example.py`) e smoke
  test de integração (`tests/integration/test_live_new_providers.py`).

## [1.6.4] — 2026-08-21

### Fixed
- **Extra `[mcp]` pinado em `mcp<2`.** `mcp = ["mcp>=1.0"]` não tinha teto —
  o `mcp` 2.0 removeu `Server.list_tools`, usado em
  `jangada_ai/mcp_server.py:build_mcp_server`, e quebrava `build_mcp_app` no
  handshake com `AttributeError`. Servidores hospedados que resolviam a
  versão mais recente do `mcp` na hora do build (ex.: imagem Docker sem
  requirements.txt travado) paravam de funcionar sem nenhuma mudança de
  código do usuário.

## [1.6.0] — 2026-07-19

Robustez e observabilidade na orquestração multi-agente (fruto de uma POC de
fan-out) + correção do `__version__`. Sem breaking change — os padrões preservam
o comportamento atual.

### Added
- **`Graph.parallel(on_error=...)`.** `"raise"` (padrão) mantém o comportamento
  atual; `"skip"` faz um ramo que falha ficar ausente do join (string vazia no
  contexto) e ir para `GraphResult.failures` — o fan-out entrega o parcial em vez
  de perder o trabalho já pago dos outros ramos.
- **`Graph.parallel(max_concurrency=N)`.** Semáforo: no máximo N ramos simultâneos.
  Evita rate limit quando há muitos ramos.
- **`Graph.parallel(summarize=...)`.** `True` (instrução padrão) ou `str` — cada
  ramo resume a própria saída antes do join, cortando o input do join (que lê todos
  os ramos e cresce O(N)). A chamada de resumo entra no `usage`/`cost`.
- **`GraphResult.durations`** (`{nó/ramo: segundos}`) e **`GraphResult.failures`**
  (`{ramo: erro}`). `durations` permite medir `max(ramos)` vs `t_join` direto.
- **`SquadResult.steps`** (`list[SquadStep]` com `role, usage, cost, cost_complete,
  dt` por agente) — observabilidade por salto sem desmontar o `Squad` na mão.
- **`Squad(context="last"|"full")`.** Documenta e torna escolhível a semântica do
  handoff: `"last"` (padrão) passa só a saída anterior (custo O(N)); `"full"` passa
  o transcript acumulado (O(N²)).

### Fixed
- **`__version__` dessincronizado.** `jangada_ai.__version__` reportava `1.4.5` na
  1.5.0 (o bump do `pyproject.toml` não era espelhado no literal do `__init__.py`).
  Agora `__version__` deriva do metadata do pacote instalado (fonte única =
  `pyproject.toml`), com fallback pro literal ao rodar do source. Teste trava a
  paridade (`tests/test_version.py`).

## [1.5.0] — 2026-07-19

Observabilidade de custo mais honesta. Sem breaking change — `.cost` continua
`float` e o comportamento em ordem correta é idêntico.

### Added
- **Sinal de custo parcial (`cost_complete`) em `FlowResult`/`GraphResult`/`SquadResult`
  e `AgentResult`.** Quando um nó/passo/agente usa um modelo fora da tabela de preços,
  `compute_cost` devolve `None` (honesto), mas os agregadores somavam `c.cost or 0.0` e
  **escondiam** isso — reportando um total que parecia completo mas omitia os nós
  não-precificados. Agora `.cost` segue a soma do que é conhecido (sem breaking em
  `f"{res.cost:.6f}"`) e `.cost_complete` fica `False` quando algum custo é desconhecido,
  sinalizando que o total é **parcial**.
- **Aviso de catálogo de preços fora de ordem (`pricing.load_prices`).** A precedência é
  por ordem (o registro prepende → genérico deve vir ANTES, específico DEPOIS). Um
  catálogo invertido fazia o preço genérico ser cobrado no lugar do específico
  **silenciosamente** (ex.: `glm-4.7` no lugar de `glm-4.7-flash`). `load_prices` agora
  detecta a inversão no lote carregado e emite um `UserWarning`. Não afeta catálogos em
  ordem correta nem sobreposição entre catálogos (embutido↔remoto).

## [1.4.5] — 2026-07-18

Limite de geração padrão mais folgado em todos os modelos.

### Changed
- **Limite de saída padrão mais alto.** `LLM` agora usa `max_tokens=8192` por
  padrão em todos os providers, incluindo o fallback obrigatório da Anthropic.
  O valor continua configurável na construção do cliente ou por chamada.

## [1.4.4] — 2026-07-18

Observabilidade de embeddings com o resultado vetorial completo.

### Added
- **Vetores na observabilidade de embeddings.** As observations geradas por
  `LLM.embed()` e `LLM.aembed()` agora registram em `output` o array completo de
  vetores retornado pelo provider, preservando o formato de lote mesmo quando a
  entrada contém um único texto.

## [1.4.3] — 2026-07-18

Indexação incremental idempotente e transacional no pgvector.

### Added
- **`PgVectorStore.sync_chunks`.** `RAG.sync_document()`/`sync_texts()` agora
  funcionam com PostgreSQL/pgvector: consultam hashes existentes, embeddam apenas
  chunks novos, atualizam metadata/posição dos preservados e removem os ausentes.
- **Migração automática do schema.** A tabela recebe a coluna `hash`, backfill
  baseado no conteúdo, saneamento de duplicatas e índice único parcial por
  `(document_id, hash)`. Registros sem `document_id` são preservados.
- **Concorrência e atomicidade.** Cada sincronização usa uma transação e
  `pg_advisory_xact_lock` derivado do `document_id`; falhas de embedding ou banco
  não substituem parcialmente a versão anterior.

### Changed
- **Contrato incremental do store.** `VectorStore.sync_chunks()` fornece uma
  implementação genérica e `update_existing()` mantém campos mutáveis sem gerar
  novos embeddings. O `InMemoryVectorStore` também passa a atualizar metadata e
  posição em reenvios idênticos.

## [1.4.2] — 2026-07-18

Contagem e custo confiáveis para embeddings Gemini sem `usage_metadata`.

### Fixed
- **Tokens de embedding Gemini.** Quando `embed_content()` não devolve
  `usage_metadata.prompt_token_count`, a Jangada chama `count_tokens()` com o
  mesmo modelo e lote. Se a contagem também falhar, usa como último fallback a
  aproximação local de 4 caracteres por token. O embedding nunca falha por causa
  da telemetria.
- **Custo pelo catálogo central.** A contagem obtida alimenta `compute_cost()`;
  o preço continua vindo do catálogo `jangada.dev.br/prices.json`, sem valor
  hardcoded no adapter.

### Added
- **Origem da contagem.** Observations de embedding podem incluir `usageSource`
  (`provider`, `count_tokens` ou `estimated`) e `usageEstimated`, distinguindo
  contagem real de aproximação local.

## [1.4.1] — 2026-07-18

Observabilidade automática para embeddings e catálogo de preços atualizado.
Sem breaking change.

### Added
- **Observabilidade em `LLM.embed`/`aembed`.** Chamadas de embedding agora geram
  observations com latência, tokens de entrada, custo estimado e capability
  `embeddings`. Dentro de `observability_session`, passam a compor o trace do
  lote — inclusive fluxos de ingestão RAG como `rag.documents.ingest`.
- **Uso de embeddings preservado pelos adapters.** OpenAI, Azure, OpenRouter,
  Gemini/Vertex e Mistral mantêm os metadados de tokens da resposta nativa sem
  alterar o contrato público: o retorno continua compatível com `list`.

### Changed
- **Preço do `gemini-embedding-2`.** Adicionado ao catálogo por US$ 0,20 por
  1 milhão de tokens de texto; o snapshot empacotado foi sincronizado com o
  catálogo canônico da landing page em 2026-07-18.
- **Versão interna alinhada.** `jangada_ai.__version__` e o metadado do pacote
  agora reportam a mesma versão.

## [1.4.0] — 2026-07-18

Controle do tamanho de lote nos embeddings do Gemini. Sem breaking change —
o padrão (100) preserva o comportamento atual.

### Added
- **`batch_size` em `LLM.embed`/`aembed` (1..100, padrão 100).** Define quantos
  textos vão por requisição de embedding. Como a API do Gemini aceita no máximo
  100 por `BatchEmbedContents`, listas maiores são fatiadas nesse tamanho; agora
  dá para reduzir o lote (ex.: `batch_size=50`) para payloads menores. Valores
  fora de 1..100 (ou não-inteiros) levantam `ValueError` antes de chamar a API.
  Específico do Gemini — OpenAI/Azure/OpenRouter não têm esse limite e ignoram o
  parâmetro (mesma semântica de `task`).

## [1.3.2] — 2026-07-18

Correção no batch de embeddings do Gemini. Sem breaking change — transparente e
retrocompatível.

### Fixed
- **Gemini — limite de 100 textos por `BatchEmbedContents`.** A API do Gemini
  aceita no máximo 100 textos por requisição de embedding; indexar mais que isso
  de uma vez falhava com `400 INVALID_ARGUMENT`
  (`at most 100 requests can be in one batch`). `GeminiProvider.embed`/`aembed`
  agora fatiam a entrada em lotes de até 100 e concatenam os resultados,
  preservando ordem e quantidade. OpenAI não tem esse limite e segue inalterado.

## [1.3.1] — 2026-07-13

Correção de function calling multi-turno no Gemini 3.x. Sem breaking change —
o fix é transparente e retrocompatível.

### Fixed
- **Gemini 3.x — `thought_signature` em tool calling multi-turno.** O Gemini
  3.x anexa um `thought_signature` opaco a cada function call e o exige de volta,
  inalterado, ao reenviar o histórico numa rodada seguinte. A normalização
  (`Completion.tool_calls` → `ToolCallPart` → `Part`) descartava esse campo,
  quebrando `Agent`/`MCPClient` (e qualquer uso de `tools=`) em multi-turno com
  `400 INVALID_ARGUMENT` a partir da 2ª rodada. `gemini-2.5` não é afetado. O
  adapter Gemini agora extrai o signature das *parts* do candidate e o reanexa na
  `Part` de saída ao remontar o histórico (fallback para `resp.function_calls`
  quando não há parts).

### Added
- **`metadata: dict` em `ToolCall`/`ToolCallPart`.** Saco opaco de dados
  específicos do provider que a lib apenas **preserva** (não interpreta);
  `Completion.assistant_message()` o propaga. É o que carrega o
  `thought_signature` do Gemini entre as rodadas, mas serve a qualquer provider
  que precise sobreviver dados através do round-trip do histórico.

### Notes
- Gap conhecido (não priorizado): o adapter **Anthropic** não preserva blocos
  `thinking` da mesma forma — mudança maior, registrada para depois.

## [1.3.0] — 2026-07-09

Parâmetros `Literal` viram `enum` no schema das tools; ferramenta Tavily
alinhada à API atual; snapshot de preços ressincronizado.

### Added
- **`Literal` → `enum` no schema de tools.** Parâmetros de função anotados com
  `Literal["a", "b"]` agora geram um `enum` no JSON Schema, então o modelo passa
  a ver apenas os valores permitidos (antes viravam um `string` livre). Vale para
  qualquer tool (função Python). Cobre literais de string e inteiros homogêneos.
- **Tavily: novas opções.** `tavily_search` expõe `topic="finance"` e
  `search_depth="fast"`/`"ultra-fast"`, acompanhando a API atual do Tavily.

### Changed
- **Snapshot de preços embutido** (`jangada_ai/prices.json`) ressincronizado com
  o canônico (`jangada.dev.br/prices.json`): inclui os modelos adicionados desde
  o último release (grok, nova, cohere, qwen, deepseek, glm, etc.) e a correção de
  `nova-premier` (2.5/12.5). É só o fallback offline — em runtime a lib já buscava
  o preço servido.

## [1.2.2] — 2026-07-03

Mensagens de dependência faltante agora apontam para o extra do jangada.

### Fixed
- **Hints de instalação.** Quando faltava uma dependência opcional, a lib
  sugeria instalar o SDK cru (`pip install anthropic`, `pip install openai`,
  etc.) em vez do extra do jangada. Agora todas as mensagens apontam para o
  extra correto (`pip install "jangada-ai[anthropic]"`, `[openai]`, `[groq]`,
  `[gemini]`, `[mistral]`, `[bedrock]`, `[files]`, `[rerank]`, `[a2a]`,
  `[mcp]`). Também padronizados os imports preguiçosos de `rerank`, `a2a` e
  `mcp_server`, que soltavam `ModuleNotFoundError` cru sem hint.

## [1.2.1] — 2026-07-02

Manutenção diária. Correção no allowlist de MCP remoto da Anthropic.

### Fixed
- **MCP remoto Anthropic — allowlist de tools.** No header beta
  `mcp-client-2025-11-20`, o `mcp_toolset` não aceita mais o campo `allowed_tools`
  (resquício do shape antigo `2025-04-04`). Com `MCPServer(allowed_tools=[...])`, o
  filtro era ignorado e **todas** as tools do servidor ficavam expostas. Agora o
  adapter emite o shape atual (`default_config: {enabled: false}` +
  `configs: {<tool>: {enabled: true}}`), respeitando a allowlist. O caminho OpenAI
  (Responses API) já usava o campo `allowed_tools` correto — não afetado.

### Changed
- Snapshot embutido de preços (`jangada_ai/prices.json`) ressincronizado com o
  canônico (`jangada.dev.br/prices.json`): correção do `mistral-medium-3`
  (0.40/2.00; o 1.50/7.50 era o Medium 3.5, agora entrada própria) e novo
  `gpt-5.4-nano` (0.20/1.25). Preços são estimativa, não billing.

## [1.2.0] — 2026-06-29

Novo provider **Mistral** (SDK oficial `mistralai`) e nova capacidade **OCR /
Document AI**.

### Added
- **Provider `mistral`** (`jangada-ai[mistral]`): texto, vision, streaming,
  structured output (helper nativo `chat.parse`), function calling e embeddings
  (`mistral-embed`). MCP server-side não é suportado (use client-side ou
  Anthropic/OpenAI/Groq). Env `MISTRAL_API_KEY`.
- **OCR / Document AI** — nova capacidade opcional `LLM.ocr()`/`aocr()`
  (`mistral-ocr-latest`): PDF/imagem → markdown por página, bounding boxes e
  imagens extraídas. Novos tipos `OCRResult`/`OCRPage`/`OCRImage`. `source` aceita
  URL, caminho, bytes, `ImagePart` ou dict `document` da API.
- **Transcrição (Voxtral)**: `transcribe()`/`atranscribe()` no provider Mistral.
- Preços Mistral no `prices.json` (large/medium/small/ministral/codestral/embed).
## [1.1.2] — 2026-06-28

Manutenção: modelo de rerank do Voyage atualizado para o atual. Sem mudança de API.

### Changed
- `Reranker.voyage()` agora usa `rerank-2.5` por padrão (era `rerank-2`). O
  `rerank-2.5` é o sucessor direto recomendado pela Voyage (mesma API e mesmo
  preço por token, com janela de 32K e maior acurácia). Quem fixava `model=` não é
  afetado. Docs (`docs/rag.md`) e `jangada-doc` (PT/EN) atualizados.

### Notes
- `Reranker.cohere()` mantém `rerank-v3.5` (estável). A Cohere lançou o `rerank-v4.0`
  (variantes `-pro`/`-fast`); a escolha de variante fica como decisão futura — ver
  `maintenance/embeddings-rag.md`.

## [1.1.1] — 2026-06-28

Preço passa a morar **só no JSON** — fonte única. Sem mudança de API/comportamento.

### Changed
- `pricing.py` **deixa de hardcodar** a tabela de preços. O fallback offline agora é
  o `jangada_ai/prices.json` **empacotado no wheel**, carregado no import via
  `_load_embedded_prices()`. Para atualizar preço/modelo, edita-se o JSON
  (`lp/public/prices.json`, servido em `jangada.dev.br`), nunca o `.py`. O snapshot
  embutido é uma cópia ressincronizada a cada release de código.

### Notes
- Comportamento idêntico: mesmos preços, mesma resolução (genérico→específico). O
  auto-refresh/`refresh_prices` seguem iguais; o remoto sobrepõe o embutido.

## [1.1.0] — 2026-06-28

Preços dinâmicos: a tabela de custo deixa de ficar presa ao wheel. A tabela
embutida continua como **fallback offline**, mas agora se atualiza sozinha — sem
`pip install -U` e sem código no app.

### Added
- **Auto-refresh automático** (padrão): na primeira vez que um custo é calculado
  (logo abaixo de cada chamada de provider, em `compute_cost`), a lib dispara **em
  background** um refresh do catálogo de preços publicado, cacheado por **1 dia**.
  O `import` nunca toca a rede e a chamada não trava (thread daemon, 1x por
  processo). Desligue com a env `JANGADA_NO_PRICE_REFRESH=1`.
- `refresh_prices(url=None, *, ttl=86400, timeout=5, force=False)` — controle
  **manual/síncrono**: baixa o `prices.json` (default
  `https://jangada.dev.br/prices.json`, override por env `JANGADA_PRICES_URL`),
  cacheia em `~/.cache/jangada/prices.json` (TTL 24h) e sobrepõe a tabela embutida.
  Resiliente (rede → cache → embutido), nunca levanta.
- `export_prices()` / `load_prices(dict)` — serializa/aplica a tabela no formato do
  `prices.json` (usado para gerar o catálogo publicado e testar sem rede).
- Exemplo `examples/pricing_refresh_example.py`.

### Notes
- Custos seguem **estimativa aproximada, não billing**.
- A tabela embutida continua sendo a fonte do `export_prices()`; o `prices.json`
  servido na landing é um artefato gerado (não editar à mão).

## [1.0.2] — 2026-06-28

Manutenção da tabela de preços (`pricing.py`). Apenas dados aproximados de custo —
nenhuma mudança de API ou comportamento.

### Added
- Preços dos modelos do Groq `gpt-oss-20b` (`0.075/0.30`) e `gpt-oss-120b`
  (`0.15/0.60`) USD por 1M tokens. São os substitutos que o Groq recomenda para os
  modelos `llama-3.1-8b-instant`/`llama-3.3-70b-versatile` (depreciados no free/dev
  tier em 17/06/2026) e a lib já os referenciava no fallback de structured output,
  mas caíam em `cost=None`. Custos aproximados — não billing.

### Notes
- Os modelos `llama-3.1-8b-instant` e `llama-3.3-70b-versatile` foram **depreciados**
  pelo Groq (free/dev tier) mas **continuam funcionando** (sem data de shutdown
  confirmada). Seus preços foram mantidos; apenas adicionamos um aviso no `pricing.py`.
- Confirmado sem mudança: header beta do MCP da Anthropic segue `mcp-client-2025-11-20`.

## [1.0.1] — 2026-06-28

Manutenção da tabela de preços (`pricing.py`). Apenas dados aproximados de custo —
nenhuma mudança de API ou comportamento. Verificado nas páginas oficiais dos providers.

### Fixed
- **`gemini-3.1-flash-lite`**: preço corrigido de `0.10/0.40` (que era, por engano, o
  do `gemini-2.5-flash-lite`) para **`0.25/1.50`** USD por 1M tokens (input/output).

### Added
- Preços de modelos novos antes sem entrada (caíam em `cost=None`):
  `claude-fable-5` (10/50), `gemini-3.1-pro` (2/12), `gpt-5.4` (2.50/15),
  `gpt-5.4-mini` (0.75/4.50) e `gpt-5.5` (5/30). Custos aproximados — não billing.

## [1.0.0] — 2026-06-27

Primeira release estável. A partir daqui a API pública (ver `__all__` e
[docs/estabilidade.md](docs/estabilidade.md)) segue SemVer pleno: nada quebra em
minor sem `DeprecationWarning` ao menos 1 minor antes (ver [docs/semver.md](docs/semver.md)).

### Added
- **Provider AWS Bedrock** (`provider="bedrock"`, extra `[bedrock]`): Converse API
  via `boto3` (`bedrock-runtime`) — texto, streaming, vision, tools e structured
  output (tool-forcing). Paridade sync/async via `asyncio.to_thread`.
- **Provider Azure OpenAI** (`provider="azure"`, extra `[openai]`): reusa o adapter
  `_OpenAICompatible` com o cliente `AzureOpenAI`. O `model` é o nome do deployment;
  config via `AZURE_OPENAI_ENDPOINT`/`AZURE_OPENAI_API_KEY`/`OPENAI_API_VERSION`.
- **Provider Vertex AI** (`provider="vertex"`, extra `[gemini]`): Gemini no Google
  Cloud via `google-genai` em modo Vertex (`vertexai=True`, ADC + project/location).
  Herda todo o adapter do Gemini.
- Docs por provider (`docs/llm-azure.md`, `docs/llm-bedrock.md`, `docs/llm-vertex.md`),
  exemplos runnable e smoke tests de integração (`@pytest.mark.integration`).
- `CHANGELOG.md`, política de versionamento/deprecação (`docs/semver.md`) e mapa de
  estabilidade da API pública (`docs/estabilidade.md`).
- `__all__` explícito em `jangada_ai/__init__.py` (API pública estável).

### Changed
- `errors.classify()` normaliza erros do `botocore`/`boto3` (status HTTP em
  `response['ResponseMetadata']`) para a hierarquia única — Bedrock entra no
  retry/fallback como os demais.
- CI (`publish.yml`): o job `test` roda em matriz Python 3.10/3.11/3.12/3.13.


## [0.36.0] — 2026-06-27

### Added
- Coerção de `Completion.parsed` a partir do texto quando o SDK devolve `None`.

### Fixed
- JSON fora do schema em `parse()` agora levanta `OutputValidationError` e entra
  no failover (tenta o próximo modelo) em vez de estourar um erro cru.

## [0.35.0] — 2026-06

### Added
- Servidor MCP nativo: `serve_mcp`/`build_mcp_server`/`build_mcp_app` expõem suas
  funções/`Agent` como servidor MCP (stdio ou streamable-http).

## [0.34.0] — 2026-06

### Added
- RAG: semantic chunking, estratégias de busca (`multi_query`/`parent_document`/
  `compress`) e indexação incremental (`sync_document`/`sync_texts`, dedup por hash).

## [0.33.0] — 2026-06

### Added
- RAG: reranking (`Reranker.cohere`/`voyage`/`fn`, `RAG(reranker=...)`).

## [0.32.x] — 2026-06

### Added
- Prompt registry opt-in (`PromptVersion.pull/push`, `.use()` liga ao trace).
- Camada de evals (`Evaluator`/`Dataset`/`evaluate`, `push=`).
- `feedback()` de produção (👍/👎 via API key).

### Fixed
- `push` não envia campos `null` (o backend rejeitava).

[Unreleased]: https://github.com/nerigleston/jangada/compare/v1.6.0...HEAD
[1.6.0]: https://github.com/nerigleston/jangada/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/nerigleston/jangada/compare/v1.4.5...v1.5.0
[1.4.0]: https://github.com/nerigleston/jangada/compare/v1.3.2...v1.4.0
[1.3.2]: https://github.com/nerigleston/jangada/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/nerigleston/jangada/compare/v1.3.0...v1.3.1
