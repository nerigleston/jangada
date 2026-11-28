# CLAUDE.md

Guia para o Claude Code trabalhar neste repositório. Leia antes de editar.

## O que é

`jangada` é uma camada fina e adaptável sobre os SDKs oficiais de LLM
(Anthropic, OpenAI, Groq, Gemini). Objetivo: **trocar provider/model/api_key
sem mudar o resto do código**, com templates `{{ }}`, fluxos encadeados,
structured output (Pydantic), vision, async e fallback por erro.

Princípio central: a complexidade de cada SDK fica isolada em um *adapter*;
o resto da lib só conhece os tipos normalizados (`Message`, `Completion`).

## 🔧 Antes de atualizar uma feature: leia `maintenance/`

`maintenance/` tem um `.md` por funcionalidade com **o que pesquisar nas docs
oficiais** para mantê-la em dia (modelos, endpoints, headers beta, preços mudam
sempre). Consulte o arquivo da feature (e use o Context7 MCP para o SDK) **antes**
de mexer — não confie na memória para nomes de modelo/shapes/preços. É guia
interno (não vai para o repo público de docs).

## ⚠️ Documentação pública vive em DOIS lugares — mantenha em sincronia

Este repositório (**privado**) tem o código + a fonte da documentação em `docs/`,
`llms.txt` e `llms-full.txt`. Há um repositório **público separado**,
`nerigleston/jangada-docs` (branch `main`), que espelha SÓ a documentação —
é o que os links do PyPI/README apontam e o que LLMs consomem.

**Sempre que mudar qualquer `docs/*.md` ou `llms.txt` aqui, replique no repo
público.** Não edite `jangada-docs` à mão: rode `bash scripts/sync-docs.sh`,
que copia os docs, reaponta os links (`jangada/master` → `jangada-docs/main`),
remove links para arquivos de código privado, regenera `llms-full.txt` e dá push.
O `llms-full.txt` é **gerado** — nunca o edite à mão; ajuste os `docs/*.md` e
regenere.

## Arquitetura

```
jangada_ai/
  message.py            # Message, Completion, TextPart, ImagePart, Image, AudioPart, Audio (tipos normalizados)
  files.py              # Document/to_part: extrai TEXTO de docx/pdf/csv/xlsx (vision só opt-in)
  detect.py             # detect_objects: bounding boxes (vision + structured), leitor de dimensões sem deps
  tools.py              # Tool/to_tool: function calling (schema de função/Pydantic/dict); split_tools separa nativas
  native_tools.py       # tools NATIVAS/server-side canônicas (web_search, code_execution, url_context, file_search...) + native_tool(provider, spec)
  interactions.py       # GeminiInteractions: Interactions/Agents API do Gemini (Deep Research, background+polling) — camada específica
  prebuilt/             # ferramentas prontas (tavily_search, ...)
  mcp.py                # MCPServer/split_mcp (remoto) + MCPClient/run_agent (cliente próprio: tools/resources/prompts/roots/sampling)
  mcp_server.py         # serve_mcp/build_mcp_server/build_mcp_app: a jangada COMO servidor MCP (Server low-level); tool_filter/tool_description por requisição
  mcp_code_mode.py      # CodeMode: code_mode= do servidor → search/get_schema/execute + sandbox Monty (extra [code-mode]); direct= deixa tools fora do sandbox
  agents.py             # Agent/Squad (orquestração multi-agente) + RAGMemory + plan — compõe run_agent/Graph/RAG
  guardrails.py         # ScopeGuard/Guardrail: escopo (blocklist + judge LLM), input/output, recusa via Completion
  rag/                  # RAG opcional (jangada[rag]): chunk, embed, vector_store(pgvector/mongo), híbrido (BM25+vetorial+RRF, alpha)
  observability.py      # auto-report por chamada (sessão/flush) + use_prompt/feedback
  template.py           # motor {{ }} (regex, acesso por ponto, strict)
  errors.py             # hierarquia de erro normalizada + classify()
  client.py             # LLM: API pública (complete/parse/stream + async + retry + fallback + debug)
  pricing.py            # tabela de preços (aprox.) + compute_cost (custo na response)
  profiles.py           # normalização de params por modelo (quirks gpt-5, gemini-3.x...)
  debug.py              # Debugger: trace passo a passo da cadeia, por agente
  flow.py               # Flow/Step/FlowResult (encadeamento sequencial)
  graph.py              # Graph: roteamento condicional + paralelo (async-core)
  env.py                # detecção de .env (não-destrutiva, na importação)
  providers/
    base.py             # ABC Provider: complete/acomplete/parse/aparse/stream/astream
    anthropic.py        # adapter Claude (structured = tool-forcing)
    openai_compat.py    # adapters OpenAI, Groq, OpenRouter, Azure OpenAI, DeepSeek e OmniRoute (chat.completions)
    gemini.py           # adapter Gemini + Vertex AI (vertexai=True; async via client.aio)
    bedrock.py          # adapter AWS Bedrock (boto3 Converse API; async via asyncio.to_thread)
    mistral.py          # adapter Mistral (SDK oficial mistralai; OCR + Voxtral transcribe)
    ollama.py           # adapter Ollama NATIVO (SDK ollama; local/Cloud; num_ctx/keep_alive/think; web_search/web_fetch)
    registry.py         # get_provider/register com loaders preguiçosos
```

Fluxo de uma chamada: `LLM.complete()` → renderiza template → monta
`list[Message]` → `_run()` percorre `[self, *fallbacks]` → chama
`provider.complete(messages)` → o adapter traduz para o SDK nativo, executa,
e devolve `Completion`. Erros do SDK passam por `errors.classify()` e viram
`LLMError` normalizado, que a política de fallback usa para decidir failover.

## Invariantes — NÃO QUEBRE

- **Imports preguiçosos.** `import jangada_ai` deve funcionar sem nenhum SDK
  instalado. Os SDKs só podem ser importados dentro de `_build_client` /
  `_build_async_client` ou dentro dos métodos do adapter (nunca no topo do módulo).
- **Tipos normalizados na fronteira.** Fora dos adapters, só circula
  `Message`/`Completion`. Não vaze objetos nativos de SDK (eles ficam em
  `Completion.raw`).
- **Tradução de erro sempre.** Toda chamada de SDK fica em `try/except` e
  re-levanta via `classify(e, self.name)`. Nunca deixe erro nativo escapar.
- **Paridade sync/async.** Todo método tem versão `a*` equivalente. Ao mudar
  um, mude o outro.
- **Params canônicos.** O `LLM` aceita params de geração comuns como nomes
  canônicos (`temperature`, `max_tokens`, `top_p`, `top_k`, `stop`, `seed`).
  Cada adapter implementa `_translate()` para o nome nativo e descarta os não
  suportados (ex.: OpenAI não tem `top_k`; Anthropic não tem `seed`; Gemini usa
  `max_output_tokens`/`stop_sequences`). Params específicos vão via `extra=`.
  Ordem no adapter: `_translate()` (canônico→nativo) → `apply_profile()` (quirks
  de modelo). NÃO inverta essa ordem.
- **Retry antes de fallback.** Por candidato, o cliente tenta `max_retries+1`
  vezes com backoff (`backoff_on`, padrão `errors.TRANSIENT`) antes de cair pro
  próximo candidato (`retry_on`). NotFoundError não repete, mas faz fallback.
- **Custo na response.** O cliente chama `pricing.compute_cost()` após cada
  sucesso e seta `Completion.cost`. `FlowResult`/`GraphResult` agregam
  `usage`/`cost`. Preços são aproximados — não trate como fonte de billing.
- **Default de failover** (`errors.DEFAULT_FAILOVER`): rate limit, timeout,
  connection, 5xx, 404. NÃO inclua auth nem bad_request por padrão.
- **Contrato de usage.** `input_tokens` = TOTAL de input (inclui cache);
  opcionais `cache_read_tokens`/`cache_write_tokens` (subconjuntos do input),
  `reasoning_tokens` (subconjunto de `output_tokens`, só informativo),
  `server_tool_requests`. `compute_cost` precifica cache e nunca cobra reasoning 2×.
- **Contratos de SDK testados.** `tests/test_sdk_contracts.py` introspecta os SDKs
  reais; o CI roda com todos os extras na versão mais recente (`sdk-latest.yml`).
  Mockar o cliente NÃO pega quebra de assinatura — ao usar um parâmetro novo de
  SDK, adicione-o ali.
- **Normalização por modelo.** Os adapters chamam `profiles.apply_profile()`
  ao montar o payload, para tratar quirks específicas de modelo (ex.: gpt-5
  não aceita `temperature` e usa `max_completion_tokens`; gemini-3.x descarta
  sampling e usa `thinking_level`). Ao suportar um modelo novo com contrato
  diferente, adicione uma regra em `profiles.py` em vez de espalhar `if`s nos
  adapters. Function calling multi-turn no Gemini 3.x exige preservar thought
  signatures (não é problema de param — é integridade do histórico).

## Como adicionar um provider

1. Crie `providers/<nome>.py` com classe que herda de `Provider` e implementa
   os 6 métodos + `_build_client`/`_build_async_client`.
2. Defina `name` e `env_key`.
3. Importe o SDK só dentro dos métodos.
4. Registre em `registry.py` com um loader preguiçoso.
5. Adicione o extra em `pyproject.toml`.

Se o provider falar o dialeto `chat.completions` da OpenAI, herde de
`_OpenAICompatible` e só ajuste `sdk_module`/`sync_class`/`async_class`/
`supports_parse_helper` (veja `GroqProvider`).

## Mapa de structured output (por provider)

- OpenAI: `chat.completions.parse(response_format=Modelo)` → `.message.parsed`.
- Groq: `response_format={"type":"json_schema",...}` + `model_validate_json`.
  **Fallback automático**: modelo sem `json_schema` (ex.: `llama-3.3-70b`) detecta
  o 400 e cai para **JSON Object mode** (`{"type":"json_object"}` + schema na
  instrução) → `parse()` funciona em qualquer modelo. Os que suportam json_schema:
  `openai/gpt-oss-*`, `llama-4-scout`.
- Gemini: `config.response_schema=Modelo` → `resp.parsed`.
- Anthropic: tool-forcing (`tool_choice` fixo) → valida `tool_use.input`.

## Tools (function calling)

Baixo nível: `complete(tools=[...], tool_choice=...)`. `tools.py` normaliza
função/Pydantic/dict em `Tool`. O modelo devolve `Completion.tool_calls`
(`ToolCall(id,name,args)`); o usuário executa e reenvia via
`comp.assistant_message()` + `Message.tool_results(call.result(saida))`. Tipos
novos na fronteira: `ToolCallPart` (assistant) e `ToolResultPart` (role `tool`).

Tradução por adapter: OpenAI/Groq (`tools`/`tool_calls`, results como role
`tool`); Anthropic (`tool_use`/`tool_result`, results numa msg `user`);
Gemini (`function_declarations`/`function_call`, results em `Content(role=tool)`,
sem id → o nome vira o id). Ferramentas prontas ficam em `prebuilt/`.

## MCP (Model Context Protocol)

`mcp_servers=[...]` em `complete`/`acomplete`. `mcp.py` tem `MCPServer` (remoto
por URL) e `split_mcp` (separa URLs de sessões). Dois modelos, conforme o SDK:
**remoto/server-side** por URL (Anthropic via Messages API `mcp_servers`+
`MCPToolset` em extra_body/header beta; OpenAI/Groq via **Responses API**
`tools=[{type:mcp}]` — caminho separado do `chat.completions`) e **client-side
por sessão** (Gemini: `ClientSession` em `config.tools`, **só no async**
`acomplete` — a sessão é assíncrona). Cada adapter levanta `UnsupportedError`
para o modelo que não suporta (sessão no Anthropic/OpenAI/Groq; URL no Gemini;
sessão no Gemini sync). ⚠️ **Bug real corrigido em 1.8.2**: `_contents()` mandava
`function_response` do Gemini com `role="tool"` — a API do Gemini **nunca** teve
esse role nativo (só `user`/`model`; era um copy-paste do padrão OpenAI/Anthropic).
Passava despercebido em modelos com validação frouxa (`gemini-3-flash-preview`) e
estourava 400 `INVALID_ARGUMENT` em modelos com validação estrita
(`gemini-3.8-flash`). Resultado de ferramenta vai como `role="user"` (mesmo
tratamento do Anthropic). Reportado por um usuário da lib — ver `tests/test_tools.py::TestGeminiTools::test_tool_result_vira_role_user_nao_tool`.

**Cliente próprio + agente** (`MCPClient`/`run_agent`, extra `[mcp]` = pacote
oficial `mcp`): conecta por URL (streamable-http **ou SSE**, detectado por
`/sse` na URL ou `transport=`) ou stdio e cobre **todos os primitivos** — tools
(`list_tools`/`call_tool`), **resources** (`list_resources`/`read_resource`/
`resource_text`), **prompts** (`list_prompts`/`get_prompt`/`prompt_messages`→
`list[Message]`) e os **recursos de cliente** (o server chama de volta) via
callbacks do `ClientSession`: **roots** (`roots=[...]`), **sampling**
(`sampling_llm=LLM(...)` — o server pede geração ao SEU LLM, com
`temperature`/`stopSequences`/imagem honrados), **elicitation** e **logging**.
`auth_token=`/`timeout=` no construtor; `connect()`/`aclose()`/`reconnect()`
para conexão de vida longa fora do `async with`, ou `keep_alive=True` (conecta
sozinho, reconecta 1x em erro que PARECE conexão caída). `run_agent(llm,
prompt, client=mcp, history=, allowed_tools=, on_tool_call=, on_tool_result=)`
roda o loop de tool calling (provider-agnóstico, usa `acomplete(None,
history=..., tools=...)`) e devolve um `Completion` enriquecido
(`tool_trace`/`iterations`/`stopped_by_limit`/`usage_total`/`cost_total`). Para
`parse`/`complete` continuarem só do histórico, `prompt=None` não injeta msg
vazia. No Gemini, `MCPServer(url=...)` também funciona (só em `acomplete`): a
jangada abre um `MCPClient` próprio por baixo, escopado à chamada — client-side
é o único jeito que o SDK dele suporta.

**Lado servidor** (`mcp_server.py` + `mcp_code_mode.py`): `serve_mcp` (stdio ou
HTTP), `build_mcp_server` (o `Server` low-level) e `build_mcp_app` (Starlette
ASGI, streamable-HTTP). Os três aceitam os mesmos parâmetros e repassam para o
`build_mcp_server` — **parâmetro novo entra nos três** (e nas duas chamadas internas).
Usuário real: o `egestormcp` (`/Volumes/SSD_EXT/www/egestor-mcp`), que roda no painel
do jangada-cloud-mcp. O que cada versão trouxe e por quê:
- **1.10.1** — `build_mcp_app` cria um `StreamableHTTPSessionManager` **por ciclo de
  lifespan** (o `run()` dele só aceita uma chamada; o Mangum na Lambda dispara
  startup+shutdown a cada invocação). `test_build_mcp_app_lifespan_reentrante`.
- **1.10.2** — `title`/`version`/`website_url`/`icons` no `serverInfo` (`_identidade`
  filtra pelo que o `Server` instalado aceita: o `mcp` 1.x não tem `title`).
- **1.10.3** — `tool_filter=`: função sem argumentos, chamada **a cada requisição**,
  que devolve os nomes liberados (`None` = todos). Permissão por usuário num servidor
  HTTP compartilhado: o middleware do app põe o perfil num `ContextVar` (só funciona
  com `stateless=True`, em que cada requisição roda no próprio contexto).
- **1.10.4** — `Tool.annotations` (`readOnlyHint`/`destructiveHint`/...) vai no
  `tools/list`; Claude e ChatGPT pedem confirmação ao usuário pelas que alteram dados.
  `CodeMode(direct=[...])`: essas tools ficam **fora do sandbox**, como tools comuns —
  é o que dá humano no circuito, porque chamadas dentro de um `execute` já aprovado
  não passam por confirmação. `CodeMode(execute_annotations=...)`; `search`/`get_schema`
  saem como só leitura. O `tool_filter` vale para as `direct` (as meta ficam sempre).
- **1.10.5** — `tool_description=`: `(nome, descrição) -> descrição | None` por
  requisição, no `tools/list` e no `search`/`get_schema` (instruções por tenant).
- **1.13.0** — `request_headers()`/`current_user()`: headers da chamada HTTP atual
  dentro das tools (e do `tool_filter`/`tool_description`), postos num `ContextVar` pelo
  **handler** do MCP a partir de `request_context.request` (1.x) / `ctx.request` (2.x).
  No handler, não no ASGI, para valer com sessão. `current_user()` lê os
  `x-jangada-*` do gateway do jangada Cloud (só confiáveis atrás dele).
Invariantes do Code Mode: o filtro/descrição agem **dentro** das meta-ferramentas
(`_visiveis()` em `CodeMode.wrap`), e o `call_tool` do sandbox só chama o que está
visível. Elicitation não serve para confirmação num servidor stateless com
`json_response=True` (não há canal para o servidor perguntar ao cliente no meio da
chamada) — por isso o caminho é anotação + `direct`.

O `build_mcp_app` **não** traz OAuth nem CORS: quem usa OAuth (o egestormcp) monta
o próprio middleware em volta do app. O que o ChatGPT exige disso, aprendido ao
conectá-lo ao egestormcp (out/2026): responder o preflight `OPTIONS` do `/mcp`
**sem pedir token** e expor `WWW-Authenticate` no CORS (a tela "Add custom MCP server"
roda no navegador); servir o metadata do recurso (RFC 9728) **no host do MCP**, porque
ele não segue o `resource_metadata` do 401 como o Claude faz; e, no CIMD, aceitar o
documento dele, que prefere `private_key_jwt` mas lista `none`. O `auth_token=` do
`_bearer_guard` também devolve 401 no `OPTIONS`: se um dia um cliente de navegador
precisar dele, o preflight tem de passar antes da checagem.

## Agentes e times (agents.py)

Camada de orquestração multi-agente **composta** sobre o resto da lib (não há
infra nova). Python puro — só usa `Message`/`Completion`/`to_tool`.

- `Agent`: LLM + papel/objetivo + `tools=` (callables, executados localmente) e/ou
  `mcp_client=` (só no `arun` async) + `memory=` opcional. `run`/`arun` rodam o
  loop de tool calling até a resposta final (mesma mecânica do `run_agent`).
- `Squad`: orquestra vários `Agent`. **Sequencial** (handoff: saída de um vira
  contexto do próximo) ou **hierárquico** (`manager=` recebe tools
  `delegar_para_<papel>` geradas dos membros e delega). Agrega `usage`/`cost`.
- `RAGMemory(rag)`: memória de longo prazo (recall=busca, remember=indexa) — reusa
  o módulo `rag/` (duck-typed, sem import obrigatório). `plan(llm, goal)`: decompõe
  um objetivo em tarefas via structured output (`parse`).
- **NÃO** é "crew" (evite o termo — remete ao CrewAI): o orquestrador é `Squad`.

## Guardrails de escopo (guardrails.py)

Camada de composição (Python puro) que mantém a LLM num domínio e barra falas.
`LLM(..., guardrails=[ScopeGuard(...)])`. O `client` chama os guards em dois
pontos: **input** (em `_guard_input`/`_aguard_input`, no topo de `_run`/`_arun`
e no `stream`/`astream`) e **output** (em `_guard_output`/`_aguard_output`, no
retorno de sucesso de `_run`/`_arun` — stream não tem output guard). Ao barrar,
**curto-circuita** com um `Completion` de recusa (`raw={"guardrail": motivo}`,
`cost=None`); `raise_on_block=True` levanta `GuardrailError` (fora do failover,
é política). `ScopeGuard` = blocklist (regex, grátis) + classificador `judge=LLM`
(structured output via `parse`). **Reentrância**: a flag `LLM._guarding` impede
que o judge — quando é o próprio modelo principal — dispare os guards de novo.
`GuardrailError` está em `errors.py` mas NÃO entra em TRANSIENT/DEFAULT_FAILOVER.

## Tools nativas (native_tools.py)

`tools=[web_search(), code_execution(), minha_funcao]` mistura tools **server-side**
(executadas pelo provider) com function tools. `NativeTool(kind, options,
provider_overrides)`; cada adapter declara `native_tool_kinds` e traduz (Gemini:
um `types.Tool` por nativa + `include_server_side_tool_invocations` ao misturar;
Anthropic: `web_search_2025…`/`web_fetch_…`/`code_execution_…`, `pause_turn`
automático; OpenAI/Azure: **Responses API**). `native_tool(provider, spec)` é o
escape hatch (passa o objeto nativo cru). Saída normalizada:
`Completion.citations`, `.server_tool_calls`, `usage["server_tool_requests"]`.
**Invariante**: blocos que a API exige de volta (Anthropic `encrypted_content`,
Gemini `tool_call`/`tool_response`+`thought_signature`, output items OpenAI) ficam
em `Completion.metadata` → `Message.metadata` (via `assistant_message()`) e são
reenviados INTACTOS. Contratos por provider: `maintenance/native-tools.md`.

## Vision

Imagens entram como `ImagePart` (bytes + mime). Cada adapter traduz:
OpenAI/Groq → `image_url` data URI; Anthropic → bloco `image/source base64`;
Gemini → `types.Part.from_bytes`. Apenas bytes (use `Image.from_path/bytes/base64`).

## Áudio (transcrição)

`transcribe`/`atranscribe` são **capacidades opcionais** — não fazem parte dos 6
métodos abstratos do `Provider`; a base já fornece um default que levanta
`UnsupportedError`. Implementam: OpenAI e Groq (endpoint dedicado
`audio.transcriptions` em `_OpenAICompatible`) e Gemini (multimodal via
`generate_content` com `Part.from_bytes` + instrução). **Anthropic não suporta**
(a API do Claude não aceita áudio). Áudio entra como `AudioPart` (bytes + mime +
nome). O client tem runners próprios (`_run_audio`/`_arun_audio`) com retry+
fallback, mas SEM injetar params de geração (transcrição usa `language`,
`prompt`, `response_format`, etc. via `**opts`). `UnsupportedError` fica fora do
failover padrão (é erro de config, não falha transitória).

## Embeddings e RAG

`embed`/`aembed` são **capacidade opcional** (como áudio): **OpenAI**
(`embeddings.create`), **Gemini** (`embed_content`, `task`→`task_type`) e **Mistral**
(`mistral-embed`) implementam — além dos compatíveis **Azure/OpenRouter**;
Anthropic/Groq levantam `UnsupportedError`. `LLM.embed` aceita str
(devolve um vetor) ou lista (devolve lista de vetores). O módulo `rag/` é extra
opcional (`jangada[rag]`): `chunk_text`, `vector_store(url)` (detecta
pgvector/Mongo pela string de conexão), busca por modo `vector`/`text`/`hybrid`
(híbrido = RRF na base; cada adapter só faz `_vector_search`/`_text_search`) e o
orquestrador `RAG` (add_document→chunk→embed→store; ask→search→complete). Deps de
DB são import preguiçoso — `import jangada_ai` segue leve. A busca lexical do
`InMemoryVectorStore` usa **BM25** (`rank_bm25`, no extra; cai p/ contagem de
termos sem ele); pgvector/Mongo usam o full-text do DB (no pgvector, `text_config`
escolhe a `regconfig` do `tsvector`/`tsquery` — default `'simple'`, use
`"portuguese"` para PT). O balanço vetorial×lexical
sai de `weights=(vetorial,texto)` ou do atalho `alpha` (0=só BM25, 1=só vetorial →
`weights=(alpha,1-alpha)`). Nota: modelo de embedding do Gemini é
`gemini-embedding-001` (NÃO `text-embedding-004`).

Indexação incremental (`sync_document`/`sync_texts`) funciona em memória e no
pgvector. No PostgreSQL, persiste `hash`, usa índice único parcial por
`(document_id, hash)` e transação com advisory lock por documento; chunks
preservados atualizam metadata/posição sem reembedding. Mongo ainda não suporta.

## Documentos (docx, pdf, csv, xlsx)

`files=[...]` em `complete/parse/stream` (e async). `files.py` resolve cada item
em `to_part()` **na fronteira do client** — vira `TextPart` ou `ImagePart`, então
os adapters NÃO veem nenhum formato de documento (invariante de tipos preservada).

Regra padrão (`mode="auto"`): **extrai texto, não usa vision**. csv/xlsx/docx e
PDF com camada de texto viram markdown/texto (mais barato, funciona em modelo sem
vision). xlsx percorre TODAS as abas. PDF sem texto (escaneado) levanta
`DocumentError` sugerindo vision — nunca devolve bloco vazio. `mode="vision"`
força o caminho de imagem; imagens em `auto` já vão para vision.

Deps (`pypdf`, `python-docx`, `openpyxl`) são extra opcional `jangada[files]`,
com import preguiçoso dentro dos extractors — `import jangada_ai` funciona sem elas.

## Testes

Os testes ficam em `tests/` (pacote: tem `__init__.py`). `tests/conftest.py`
expõe um `FakeProvider` (auto-registrado por fixture) e fixtures que geram
xlsx/docx/pdf em memória. Config do pytest (`asyncio_mode=auto`, `testpaths`)
está em `pyproject.toml`. Ambiente: `pip install -e ".[dev]"` numa venv (`.venv/`,
ignorada no git).

Os SDKs reais exigem chave e rede. Os testes cobrem a lógica com adapters
*mockados* (clientes nativos falsos) e o `FakeProvider` registrado em runtime.
Padrão ao testar:

```python
from jangada_ai.providers.registry import register
from jangada_ai.providers.base import Provider
# crie um Provider fake, registre com register("fake", lambda: FakeClass), e teste LLM/Flow/fallback.
```

Para testar um adapter real sem rede, injete um cliente nativo falso em
`provider._client` (ou `._aclient`) e verifique os kwargs capturados.

Rode: `.venv/bin/python -m pytest` (ou os scripts em `examples/` com chaves reais).

**Testes de integração (APIs reais)** ficam em `tests/integration/` e batem nos
providers/MCP de verdade. Ficam **fora do run padrão** (`addopts = -m 'not
integration'`); rode com `-m integration` e passe credenciais por env — veja
`tests/integration/CLAUDE.md` (chaves, modelos, `LIVE_*`). Sem chave/SDK, cada
teste **pula** (nunca falha). Os helpers (`_live.py`) constroem o LLM por
`live_llm`/`live_stt`/`live_embedder` — **nunca** mutar `os.environ` num teste
(vaza modelo p/ os outros). Já validado com mídia real (transcrição, visão+parse
de nota, MCP egestor + `run_agent`).

## Convenções

- Python 3.10+, type hints em tudo, `from __future__ import annotations`.
- Pydantic v2 (`model_json_schema()`, `model_validate`/`model_validate_json`).
- Sem dependências pesadas no core (só `pydantic`); SDKs são extras opcionais.
- Mensagens de erro e docstrings em PT-BR (padrão deste projeto).

## Comandos úteis

```bash
pip install -e ".[all]"      # instala com todos os SDKs
pip install -e ".[anthropic,groq]"   # subconjunto
python examples/structured_example.py
```

## Publicar no PyPI (GitHub Actions)

O workflow `.github/workflows/publish.yml` publica em **PyPI** via **Trusted
Publishing (OIDC)** — sem token/senha. Dispara ao dar **push numa tag `v*`**
(ex.: `v0.20.1`) ou manualmente (aba Actions → Run workflow). Pipeline:
`test` (pytest) → `build` (sdist+wheel, `twine check`) → `publish` (ambiente
`pypi`). Antes de taggear: **bumpe `version` no `pyproject.toml`** e confira que
os testes passam. Fluxo típico:

```bash
# 1. bump em pyproject.toml (version = "X.Y.Z")
git commit -am "release: vX.Y.Z" && git push
git tag vX.Y.Z && git push origin vX.Y.Z   # dispara o publish
```

Depois de publicar:
- **O PyPI demora a propagar.** Por alguns minutos o pip (inclusive dentro de um
  `docker build`) pode ver o índice antigo e falhar com "No matching distribution".
  Espere a versão aparecer em `https://pypi.org/simple/jangada-ai/` (no uv, `--refresh`).
- **Painel jangada-cloud-mcp:** os servidores hospedados rodam com a versão **fixada na
  imagem do runner** (`/Volumes/SSD_EXT/lib-ai/jangada-cloud-mcp-backend/runner/requirements.txt`),
  não com a do app do usuário. Para eles usarem a versão nova: fixar lá, rodar
  `runner/build-and-push.sh <versão da imagem>`, trocar `RUNNER_IMAGE_URI` no `.env` do
  backend e fazer `npm run build` + `serverless deploy` (com o `.env` carregado:
  `set -a && . ./.env && set +a`). Detalhes no CLAUDE.md do backend.
- Num app que dependa de um recurso ainda não publicado, desenvolva com
  `pip install -e /Volumes/SSD_EXT/lib-ai/jangada` e volte para a versão do PyPI antes do deploy.

## Deploy dos sites (LP, docs, dashboard)

Três sites Next.js em apps **AWS Amplify** (profile `exiby`, `us-east-1`),
conectados ao GitHub com **auto-build no push da `master`/`main`**:

| Site | Repo (privado) | Amplify appId | Domínio |
|------|----------------|---------------|---------|
| Landing page | `nerigleston/jangada-lp` | `d1hj8ltop5l6mg` | `jangada.dev.br` (+ `www`→apex) |
| Documentação | `nerigleston/jangada-doc` | `d2525o5kf4bdfw` | `docs.jangada.dev.br` |
| Dashboard (observability) | `nerigleston/jangada-frontend` | `d1e6i3je1tk1lv` | `app.jangada.dev.br` |

- DNS no **Route 53** (zona `jangada.dev.br`, `Z08720531K910N9F668BG`); cert ACM
  curinga `*.jangada.dev.br`. `api.jangada.dev.br` → API Gateway da observability.
- O **dashboard** (`jangada-frontend`) usa **deploy manual via zip** (sem CI/CD);
  veja o CLAUDE.md daquele repo. LP e docs redeployam sozinhos no push.
- **`llms.txt`/`llms-full.txt`**: servidos SÓ na LP (`jangada.dev.br/llms.txt`);
  as docs redirecionam `/llms.txt` pra lá. As cópias em `lp/public` foram
  ajustadas à mão para apontar links de docs para `docs.jangada.dev.br` — o
  `sync-docs.sh` ainda gera URLs de github, então NÃO recopie cego do gerador.

## Sincronizar docs com o repo público

Após mudar `docs/*.md` ou `llms.txt`, rode **`bash scripts/sync-docs.sh`** (da
raiz): regenera `llms-full.txt`, copia para o clone de `nerigleston/jangada-docs`,
reaponta links `jangada/master`→`jangada-docs/main`, remove links de código
privado e dá push na branch `main`. Idempotente (avisa "Nada a sincronizar" se
já estiver em dia). Veja também a seção "Documentação pública vive em DOIS
lugares" no topo.
