# MCP — o que checar (BETA nos 4 providers — atenção)

**Código:** `jangada_ai/mcp.py` (`MCPServer`/`split_mcp`); tradução em `providers/*`

## Dois jeitos na jangada

1. **Nativo** (`mcp_servers=`): server-side por URL (Anthropic/OpenAI/Groq) e
   sessão client-side (Gemini, async). É o MCP de cada SDK (beta).
2. **Próprio** (`MCPClient` + `run_agent`, extra `[mcp]` = pacote oficial `mcp`):
   cliente MCP da jangada (URL streamable-http ou stdio) + loop de agente que
   lista as tools e roda o ciclo via `tools=` — **funciona em qualquer provider**.
   Depende de `mcp>=1.0,<3` (1.x **e** 2.x); o agente usa `acomplete(None, history=..., tools=...)`
   (prompt=None = continua só do histórico).

## Pesquisar SEMPRE antes de mexer (muda rápido, é beta)

- [ ] **Pacote `mcp`** (oficial): `ClientSession`, `streamablehttp_client`,
  `sse_client` (transporte legado, `mcp.client.sse`), `stdio_client`/
  `StdioServerParameters`; `list_tools().tools`, `call_tool().content`,
  `ClientSession.send_ping()`. Confirmado na API instalada (1.x):
  `sse_client(url, headers=None, timeout=5, sse_read_timeout=300, ...)` → 2-tupla
  `(read, write)`; `streamablehttp_client(url, headers=None, timeout=30, ...)` →
  3-tupla. https://github.com/modelcontextprotocol/python-sdk
  - ✅ **`mcp` 2.x SUPORTADO desde a v1.9.0** (auditoria de 2026-09-18). O
    `pyproject.toml` agora pina **`mcp>=1.0,<3`** — a série 1.x **e** a 2.x
    funcionam (o `<3` deixa a 3.0 de fora até reconfirmar). ⚠️ **A nota anterior
    aqui estava desatualizada** (dizia pin `<2` e "não destravar sem reescrever o
    MCPClient"): o `MCPClient` FOI reescrito para detectar a versão pela
    **assinatura real** em runtime, não pelo número de versão. Pontos de compat
    que o código já trata (confira estes ao mexer / migrar para a 3.x):
    - **`read_timeout_seconds`**: `timedelta` no 1.x, `float` no 2.x
      (`_read_timeout` decide pela anotação da assinatura de `ClientSession`).
    - **Transporte streamable-http**: `streamablehttp_client(url, headers=, timeout=)`
      no 1.x; no 2.x a grafia virou `streamable_http_client(url, http_client=)` e a
      antiga foi **removida** — headers/timeout vão num `httpx.AsyncClient` próprio
      criado por `create_mcp_http_client`. `_abrir_streamable_http` prefere a grafia
      antiga quando existe (aceita headers/timeout direto).
    - **Paginação de `list_*`**: `list_*(cursor)` no 1.x vs
      `list_*(params=PaginatedRequestParams)` (keyword-only) no 2.x
      (`_args_cursor` decide pela assinatura real da sessão).
    - **Campos do payload**: camelCase no 1.x (`nextCursor`/`isError`/`inputSchema`)
      vs snake_case no 2.x — lidos com fallback (`_attr`).
    - **Recusa HTTP (401/403…)**: no 2.x chega como `MCPError(-32603)` sem o status;
      um event hook anota o último status visto para o `_connection_error`.
    - Os callbacks de cliente (`sampling_callback`/`list_roots_callback`/
      `elicitation_callback`/`logging_callback`) seguem indo no `ClientSession(...)`
      via `_session_callbacks` e são aceitos na 2.x instalada.
    Fonte: código `jangada_ai/mcp.py` (v1.9.0); py.sdk.modelcontextprotocol.io/whats-new
    (v2 GA 2026-07-28).

### Primitivos completos no `MCPClient` (verificado na API instalada)
O `MCPClient` cobre todos os primitivos, não só tools:
- **Resources**: `list_resources().resources`, `read_resource(uri)` (uri `AnyUrl`
  na versão instalada; passamos str que o pydantic coage), `.contents[].text`.
- **Prompts**: `list_prompts().prompts`, `get_prompt(name, arguments: dict[str,str])`
  → `.messages[]` (`PromptMessage(role, content)` com `content.text`).
- **Recursos de cliente** = callbacks no `ClientSession.__init__`:
  `sampling_callback`, `elicitation_callback`, `list_roots_callback`,
  `logging_callback` (confirmado na assinatura real). Shapes:
  - sampling: `callback(context, params)` → `CreateMessageResult(role, content=TextContent, model, stopReason)`; params tem `messages` (`SamplingMessage`), `systemPrompt`, `maxTokens`.
  - roots: `callback(context)` → `ListRootsResult(roots=[Root(uri="file://...", name)])`.
  - capability de roots só é anunciada se o callback for passado.
- [ ] Reconfirmar se `read_resource` passou a aceitar `str` puro (migration v2 diz
  que sim; versão instalada ainda tipa `AnyUrl`).

- [ ] **Anthropic** — Messages API, param `mcp_servers` + `MCPToolset` no `tools`.
  ⚠️ **Header beta**: a lib envia `anthropic-beta: mcp-client-2025-11-20`
  (`providers/anthropic.py:184`). ⚠️ **ATUALIZADO 2026-10-29**: a página oficial
  passou a listar DUAS versões ativas — `betaHeader: mcp-client-2026-09-15,
  mcp-client-2025-11-20`. A `2025-11-20` que a lib usa **continua suportada e
  válida** (NÃO está deprecada — só a `2025-04-04` está), então **nada quebra**.
  A `2026-09-15` é um **superset** da `2025-11-20` ("includes everything
  `mcp-client-2025-11-20` does, so send it in place of that header"): acrescenta
  **pin da lista de tools** do servidor (campo `tools` no `MCPToolset` + blocos
  `mcp_tool_listing` na resposta, que devem voltar intactos). O shape do
  `mcp_toolset` que a lib emite (`type`/`mcp_server_name`/`default_config`/
  `configs`/`cache_control`) é o MESMO nos dois. Migrar p/ `2026-09-15` é
  **oportunidade** (decisão humana — ver pendência na "Última verificação"), não
  bug. Conferir a versão atual! https://platform.claude.com/docs/en/agents-and-tools/mcp-connector
- [ ] **OpenAI** — **Responses API** `tools=[{type:"mcp", server_url, server_label,
  require_approval, headers}]` (NÃO é `chat.completions`). https://platform.openai.com/docs/guides/tools-connectors-mcp
- [ ] **Groq** — Responses API compatível com a da OpenAI (beta). https://console.groq.com/docs/tool-use/remote-mcp
- [ ] **Gemini** — `ClientSession` (pacote `mcp`) em `config.tools`; **automatic
  function calling**. ⚠️ **só no async** (`client.aio` / `acomplete`). https://github.com/googleapis/python-genai

### Quem chamou no servidor (`request_headers`/`current_user`, 1.13.0)

O handler do MCP põe os headers da requisição HTTP num `ContextVar` antes de rodar a
tool (e no `tools/list`, para o `tool_filter`/`tool_description` enxergarem). A fonte da
requisição muda por versão do SDK; verificado no código instalado em 2026-11-02:

- **mcp 1.x** (1.26.0, 1.30.0): `server.request_context.request` dentro do handler de
  decorator. `request_context` levanta `LookupError` fora de uma requisição.
- **mcp 2.x** (2.3.0): o handler recebe `ctx: ServerRequestContext`, com `ctx.request`
  (há também `TransportContext.headers`, não usado).
- Nos dois, `request` é uma `starlette.Request` no transporte streamable-HTTP e `None`
  no stdio.

Por que no handler e não num middleware ASGI: com sessão (stateful) a task do servidor
nasce na 1ª requisição, e um `ContextVar` posto no ASGI ficaria com os headers dela.
O `anyio.to_thread.run_sync` copia o contexto, então tools síncronas enxergam o valor.
Ao migrar para a 3.x, reconfira onde fica a requisição. Testes:
`tests/test_mcp_request_context.py` (rode com `mcp<2` e com a 2.x).

## Pontos sensíveis (onde dá merda)

- ⚠️ **Header beta da Anthropic muda** — usamos `extra_headers`+`extra_body`
  (robusto a versão do SDK). Reconfirmar o valor do header.
- OpenAI/Groq: caminho **Responses API** separado (input/output ≠ chat). Se o
  SDK mudar `responses.create`, ajustar `_responses_kwargs`/`_responses_completion`.
- ⚠️ **Groq**: o SDK nativo tem suporte **limitado** à Responses API (confirmado
  na GroqDocs/community). O jeito robusto é o client OpenAI com
  `base_url=https://api.groq.com/openai/v1`. Nosso código usa o SDK groq direto —
  testar no real; pode precisar trocar para o client OpenAI.
- ⚠️ `openai>=1.66` para a Responses API — **número exato NÃO confirmado**;
  conferir releases do `openai-python`.
- Gemini sessão = **assíncrona**: sync levanta `UnsupportedError` (use `acomplete`).
- Modelos de MCP por provider: URL (Anthropic/OpenAI/Groq) vs sessão (Gemini) —
  cada um recusa o outro com `UnsupportedError`.

## Como validar

`tests/test_mcp.py` (shape da request por provider + Unsupported). Testar
contra um servidor MCP **real** antes de confiar (é beta).

## Allowlist de tools no mcp_toolset (Anthropic) — shape 2025-11-20

⚠️ No header `mcp-client-2025-11-20`, o objeto `mcp_toolset` (no array `tools`)
**NÃO tem mais o campo `allowed_tools`** — esse campo era do shape antigo
(`2025-04-04`), onde ficava em `tool_configuration.allowed_tools` dentro do
`mcp_servers`. Campos válidos do `mcp_toolset` hoje: `type`, `mcp_server_name`,
`default_config`, `configs`, `cache_control`. Para **allowlist** use o padrão
`default_config: {enabled: false}` + `configs: {<tool>: {enabled: true}}` (o guia
de migração da Anthropic mapeia o antigo `allowed_tools` → esse shape). Corrigido
em 2026-07-02 (v1.2.1): o adapter emitia `allowed_tools` (inválido) e a allowlist
era ignorada — expunha todas as tools. Fonte:
platform.claude.com/docs/en/agents-and-tools/mcp-connector (tabela de campos do
MCPToolset + migration guide). O caminho OpenAI (Responses API) usa `allowed_tools`
que **é** campo válido lá — não afetado.

---
_Última verificação: 2026-10-29 (manutenção diária; **Context7 indisponível** →
WebFetch da página oficial + revisão do código-fonte + suíte de testes). **Achado
de doc (sem mudança de código):** a página oficial do MCP connector passou a listar
DUAS versões ativas do header beta — `betaHeader: mcp-client-2026-09-15,
mcp-client-2025-11-20`. A lib envia `mcp-client-2025-11-20`
(`providers/anthropic.py:184`), que **segue suportada e válida** (NÃO deprecada; só
a `2025-04-04` está) — portanto **nada quebra e não há mudança de código**. A nova
`mcp-client-2026-09-15` é um **superset** da anterior (adiciona pin da lista de
tools via campo `tools` no `MCPToolset` + blocos `mcp_tool_listing` na resposta; o
shape de `mcp_toolset` emitido pela lib é idêntico nos dois). **Pendência/decisão
humana:** migrar o adapter p/ enviar `mcp-client-2026-09-15` (e implementar o
passthrough dos blocos `mcp_tool_listing` + o campo `tools` de pin) — é melhoria,
não correção, então não aplicada autonomamente (o header atual funciona e migrar
sem a lógica de pin não traz ganho). Suíte completa (1011 passed, 1 skipped) + 7
contratos de SDK verdes nos SDKs latest (anthropic 2.3.0, openai 3.41.0,
google-genai 2.34.0, groq 1.7.0, mistralai 3.6.0, mcp 2.3.0, ollama 0.6.3,
boto3 1.43.121). Fonte: platform.claude.com/docs/en/agents-and-tools/mcp-connector.
Verificação anterior abaixo._

_Última verificação: 2026-09-22 (manutenção diária; revisão do código-fonte
`jangada_ai/mcp.py` da v1.9.0; **Context7 indisponível** nesta sessão). **Correção
de drift do guia**: a nota que dizia pin `mcp>=1.0,<2` e "não destravar sem
reescrever o MCPClient" estava DESATUALIZADA — a auditoria da v1.9.0 (2026-09-18)
reescreveu o `MCPClient` para suportar `mcp` 1.x **e** 2.x (detecção por assinatura
real em runtime) e ampliou o pin para **`mcp>=1.0,<3`** (confirmado em
`pyproject.toml`). Seção "Pesquisar SEMPRE" atualizada com os pontos de compat que
o código já trata (`read_timeout_seconds`, `streamable_http_client`, paginação
`list_*`, camelCase↔snake_case, recusa HTTP via `MCPError`). Header beta MCP da
Anthropic segue `mcp-client-2025-11-20` (não reconfirmado na web nesta rodada —
sem mudança de código no adapter). Verificação anterior 2026-08-31. Header beta
MCP da Anthropic **reconfirmado** em
`anthropic-beta: mcp-client-2025-11-20` (ativo; o `2025-04-04` está deprecado) —
fonte: platform.claude.com/docs/en/agents-and-tools/mcp-connector. **Bug corrigido**:
allowlist do `mcp_toolset` migrada de `allowed_tools` (shape antigo) para
`default_config`/`configs` (ver seção acima). SDK `mcp`: na v2 o `uri` de
`read_resource` aceita `str` puro (a lib ainda coage via `AnyUrl`, segue ok).
Reverifique modelos, endpoints, headers e versões de SDK na próxima manutenção —
ver CLAUDE.md._

_Correção 2026-09-17 (4 bugs reais reportados por usuário, review manual do
código-fonte da 1.8.2): **(1)** `run_agent`/`Agent._exec_async` ignoravam
`res.isError` do `call_tool` — chamada MCP bem-sucedida com a tool reportando
falha chegava ao modelo como sucesso; agora vira `is_error=True`. **(2)**
`list_tools`/`list_resources`/`list_prompts` ignoravam `nextCursor` — servidores
paginados devolviam só a 1ª página; agora seguem o cursor até esgotar. **(3)**
bater em `max_iterations` com `tool_calls` pendentes passava em silêncio; agora
emite `UserWarning` (`run_agent`) e marca `AgentResult.stopped_by_limit=True`
(`Agent.run`/`arun`). **(4)** `MCPClient.__aenter__` não tinha `try/except` —
uma falha real de conexão (ex.: 403 de token inválido) chega envelopada num
`ExceptionGroup` do `anyio` ao lado de um `CancelledError` das tasks irmãs, e
escapava crua (violava o invariante "nunca deixe erro nativo escapar" do
`CLAUDE.md` — já visto derrubando o startup de um FastAPI). Agora converte pra
`APIConnectionError` com a causa real, e repropaga um `CancelledError` "puro"
(sem grupo) sem alteração. v1.8.3 — testes em `tests/test_mcp.py`/
`tests/test_agents.py`._

_Correção 2026-09-17b (bug real na correção (4) acima, reportado pelo MESMO
usuário ao validar a 1.8.3 — lição: um fix de erro-de-conexão precisa de teste
que force a falha aparecer no FECHAMENTO, não só na abertura): num servidor que
recusa a conexão HTTP (ex.: 400/403) via streamable-http, a causa real
(`HTTPStatusError`) só aparecia ao FECHAR o task group do transporte — dentro
do próprio `await self._stack.aclose()`, chamado dentro do `except`. Como esse
`aclose()` não tinha `try/except`, a exceção QUE ELE levantava escapava crua
(pulava o `if isinstance(exc, Exception)...` de conversão por baixo), e o
`exc` original capturado no `except` era só um `CancelledError` "puro" das
tasks irmãs — o teste da 1.8.3 só cobria o caso em que a causa real já vinha
agrupada no `exc` ORIGINAL (via SSE), não esse. Corrigido envolvendo o
`aclose()` num `try/except BaseException` próprio: se ele levantar, é a
exceção QUE ELE levantou (não a original) que decide a conversão. v1.8.4 —
teste `test_aenter_converte_erro_que_so_aparece_no_aclose` (verificado falhando
contra o código da 1.8.3 antes do fix, via monkeypatch simulando exatamente
esse sintoma)._

_Backlog anterior implementado na v1.8.4 (9 itens, review de código-fonte pedida
pelo usuário sobre a 1.8.2/1.8.3):_
- _**Transporte SSE**: `MCPClient` detecta `/sse` na URL (ou `transport="sse"`
  explícito) e usa `mcp.client.sse.sse_client` em vez de
  `streamablehttp_client`. Confirmado na API instalada:
  `sse_client(url, headers=None, timeout=5, sse_read_timeout=300, ...)` — 2-tupla
  `(read, write)` (streamable-http devolve 3-tupla)._
- _**`auth_token=`/`timeout=`/`ping()`**: `auth_token` vira
  `headers["Authorization"] = f"Bearer {token}"` (não sobrescreve um header
  explícito); `timeout` é repassado ao transporte HTTP (`streamablehttp_client`/
  `sse_client` têm parâmetro `timeout`); `ping()` chama `ClientSession.send_ping()`
  (confirmado existir na API instalada)._
- _**Conexão reaproveitável**: `connect()`/`aclose()`/`reconnect()` explícitos
  (fora do `async with`) + `keep_alive=True` (conecta sozinho na 1ª chamada;
  reconecta UMA vez se a chamada falhar com algo que PARECE conexão caída —
  heurística por nome de classe de exceção, não por `isinstance` exaustivo,
  pra nunca repetir uma `call_tool` que falhou por lógica de negócio — dobraria
  um efeito colateral de verdade)._
- _**`allowed_tools`** em `mcp_tools()`/`run_agent()`/`Agent(mcp_allowed_tools=)`:
  filtra pelo nome antes do modelo ver as tools._
- _**`_result_text` renomeado para `tool_result_text`** (público, exportado em
  `jangada_ai.__init__`), junto de `mcp_tools`._
- _**`run_agent`/`Agent.run`/`arun`**: `history=` (turnos anteriores),
  `on_tool_call`/`on_tool_result` (veto via `False`), retorno enriquecido
  (`tool_trace`/`iterations`/`stopped_by_limit`/`usage_total`/`cost_total`/
  `cost_complete` como atributos extras no `Completion`/`AgentResult`)._
- _**Gemini + `MCPServer(url=...)` no `acomplete`**: em vez de levantar
  `UnsupportedError`, abre um `MCPClient` próprio (escopado à chamada, via
  `AsyncExitStack`) e entrega a sessão bruta ao `automatic_function_calling`
  do SDK. No sync (`complete`) continua `UnsupportedError` (não tem como abrir
  sessão assíncrona fora do `acomplete`)._
- _**Sampling callback completo**: `make_sampling_callback` agora honra
  `temperature`/`stopSequences` (passados só se presentes, pra não quebrar
  callbacks/fakes de LLM que não declaram esses kwargs) e mensagens com
  imagem (`ImageContent` → `Image.from_base64` → `ImagePart`)._
- _**Paginação — cursor repetido não trava**: `_paginated` para se o
  `nextCursor` repetir (servidor com bug), em vez de loop infinito._

_Todos os 9 itens têm teste em `tests/test_mcp.py`/`tests/test_agents.py`._

_Correção 2026-09-17c (review adicional do MESMO usuário, na mensagem que
trouxe o backlog dos 9 itens — 2 achados reais, corrigidos antes de publicar):_
- _**`allowed_tools`/`require_approval` do `MCPServer` eram ignorados em
  SILÊNCIO no caminho novo do Gemini** (item acima): no Anthropic/OpenAI/Groq
  esses campos REALMENTE filtram/gateiam a chamada; ignorá-los em silêncio no
  Gemini faria o MESMO `MCPServer` se comportar diferente dependendo de qual
  provider executa — quebra a promessa de trocar provider sem mudar código
  (pior ainda no `require_approval`, que é uma trava de segurança). Corrigido
  levantando `UnsupportedError` (nomeando o campo e o servidor) em vez de
  seguir calado — falha alto e claro é sempre melhor que divergência
  silenciosa entre providers. O SDK do Gemini ainda não dá hook de
  filtro/aprovação nesse caminho (limitação real, não contornada)._
- _**Paginação sem limite de páginas**: o guard de "cursor repetido" não pega
  um servidor mal-comportado que sempre devolve um cursor DIFERENTE (nunca
  repete, nunca esgota) — ficaria em loop pra sempre do mesmo jeito. Corrigido
  com um limite defensivo de páginas (`_MAX_PAGINAS_MCP = 10_000`), além (não
  em vez) da checagem de cursor repetido._
- _Aproveitado também: `_sampling_content` trocou o `base64.b64decode` manual
  pela fábrica pública `Image.from_base64` (idêntico hoje, mas evita duplicar a
  lógica se a fábrica mudar); `_result_text` (nome privado usado até a 1.8.3)
  ficou como alias de `tool_result_text`, pra não quebrar quem já importava._

_Correção 2026-09-17d (mesmo usuário, revisão de acompanhamento — 1 bug real:
o limite defensivo de páginas acima, ao ser atingido, devolvia a lista
TRUNCADA em silêncio — exatamente o bug original de paginação que motivou o
fix da 1.8.3, só que disfarçado atrás do limite novo. Corrigido: bater no
limite sem esgotar o `nextCursor` agora emite `UserWarning` (`_paginated` usa
`for...else`, mesmo idioma do aviso de `max_iterations` em `run_agent`/
`Agent`). v1.8.5 — teste `test_paginacao_para_no_limite_com_cursores_sempre_diferentes`
atualizado para exigir o aviso._

_Uma pergunta de design (não é bug, comportamento de propósito, sem mudança) e
2 bugs reais corrigidos na mesma rodada de revisão:_
- _**(design, sem mudança) `Agent` sempre envolve a tarefa em
  `"Tarefa:\n{task}"`** (mais `"Contexto recebido:\n..."`/`"Memória
  relevante:\n..."` quando aplicável) — `_initial_history` monta isso
  incondicionalmente, mesmo com `history=`. Não tem como desligar hoje. Para
  uso tipo chatbot (mandar a mensagem crua, sem esse framing de tarefa), use
  `run_agent()` direto — ele só faz `Message("user", prompt)`, sem prefixo
  nenhum. Também não tem `system=` para sobrescrever `Agent.system_prompt()`
  (que é sempre `"Você é {role}. Seu objetivo: {goal}. {backstory}"`) —
  `run_agent()` já aceita `system=` livre, por não ter papel/objetivo embutido._
- _**(corrigido) `mcp_tools()`/`list_tools()` sem cache entre chamadas**: dentro
  de UM `run_agent()`/`Agent.arun()`, a lista já era buscada só uma vez (antes
  do loop) — mas cada NOVA chamada (ex.: chatbot por mensagem) relistava do
  zero; `keep_alive=True` evita reabrir a CONEXÃO, mas não o round-trip do
  `list_tools()`. Corrigido com `run_agent(..., tools=)` e
  `Agent(..., mcp_tools_cache=)`: lista uma vez fora e reusa (`allowed_tools=`/
  `mcp_allowed_tools=` continuam filtrando por cima — ver correção abaixo,
  a nota original aqui dizia que eram ignorados e isso foi corrigido na
  1.8.6)._
- _**(corrigido) `keep_alive=True`: reconexão concorrente sem lock**. Várias
  chamadas na mesma instância de `MCPClient` percebendo a queda ao mesmo tempo
  disparavam N `reconnect()` concorrentes (fechando/reabrindo por cima uma da
  outra — risco real com um `MCPClient` compartilhado entre requests
  concorrentes, ex.: atrás de um servidor async). Corrigido com
  `asyncio.Lock` + double-check (captura a sessão ANTES de esperar o lock;
  depois de pegar o lock, só reconecta se `self._session` ainda for a MESMA
  — se outra chamada já reconectou enquanto esperava, reaproveita a sessão
  nova em vez de reconectar de novo). v1.8.5 — testes
  `test_run_agent_tools_pre_listadas_pula_list_tools`,
  `test_agent_arun_mcp_tools_cache_pula_list_tools`,
  `test_keep_alive_reconecta_so_uma_vez_com_chamadas_concorrentes`._

_Correção 2026-09-17e (mesmo usuário, aplicou a 1.8.5 em produção e reportou 4
problemas reais — 3 na jangada, 1 confirmado como comportamento do próprio
Gemini, não bug):_
- _**O double-check do lock (1.8.5) comparava com a sessão ERRADA**:
  `sessao_antes = self._session` era lido DENTRO do `except`, depois da
  chamada falhar — não antes dela. Se outra chamada concorrente já tivesse
  reconectado nesse meio-tempo (ex.: numa chamada lenta que só falha depois
  de um `await` real), a comparação lia o `self._session` JÁ TROCADO e
  concluía (trivialmente, comparando a mesma leitura com ela mesma) que
  "ninguém reconectou ainda" — reconectando de novo por cima de uma sessão
  já boa. Corrigido: a sessão usada por ESSA chamada agora é capturada ANTES
  do `try`, e é essa referência (não um novo `self._session` lido depois)
  que entra na comparação. Teste:
  `test_keep_alive_double_check_nao_reconecta_se_sessao_ja_foi_trocada`
  (repro determinístico com `asyncio.Event`, sem depender de timing de
  `gather`)._
- _**Reconexão em fila quando o servidor está genuinamente fora do ar**: sem
  nenhuma proteção além do lock, cada chamada que esperava a vez tentava
  `connect()`/`reconnect()` de novo, e cada tentativa esperava o timeout
  completo do transporte — com 5 chamadas e 30s de timeout, a 5ª esperava
  ~150s pra receber o erro. Corrigido com um cooldown curto
  (`_RECONEXAO_COOLDOWN_S = 5.0`, `MCPClient._conectar_com_cooldown`): se uma
  tentativa falhou há menos de 5s, a próxima chamada que pegar o lock
  repropaga o MESMO erro em vez de tentar de novo (e o cooldown expira
  sozinho — uma chamada mais tarde tenta de novo, não fica travado pra
  sempre). Testes `test_reconexao_usa_cooldown_para_nao_reconectar_em_fila`,
  `test_reconexao_tenta_de_novo_apos_cooldown_expirar`._
- _**`allowed_tools=`/`mcp_allowed_tools=` eram ignorados em silêncio quando
  `tools=`/`mcp_tools_cache=` também vinham preenchidos** — o mesmo tipo de
  bug corrigido no caminho do Gemini (ver acima), só que aqui o filtro É
  possível de aplicar (a lista já pronta é só percorrida e filtrada por
  nome), então a correção certa é APLICAR o filtro, não levantar erro.
  Testes `test_run_agent_allowed_tools_ainda_filtra_com_tools_pre_listadas`,
  `test_agent_arun_mcp_allowed_tools_ainda_filtra_com_cache`._
- _**(não é bug — confirmado)** resposta vazia intermitente do Gemini com
  tools — ver `maintenance/CLAUDE.md`, seção Gemini. Corrigida com
  `ServerError` (entra no retry/fallback já existentes) em vez de devolver
  o `Completion` vazio como se fosse resposta final. v1.8.6._

_Correção 2026-09-17f (mesmo usuário, achou uma REGRESSÃO no próprio fix do
cooldown da 1.8.6 — lição: todo fix de corrida precisa de teste com falha de
verdade na reconexão, não só sucesso): quando a reconexão falhava de verdade
(servidor fora do ar), `reconnect()` chama `aclose()` — que zera
`self._session` — ANTES de `connect()` falhar. As chamadas que só esperavam
a vez no `_lock` comparavam `self._session` (agora `None`) contra a sessão
antiga que ELAS usaram (`sessao`, não-`None`) — a comparação dava `False`,
então elas pulavam o `_conectar_com_cooldown` (que repropagaria o erro
certo) e caíam direto no `getattr(self._session, metodo)` com `_session =
None`, estourando `AttributeError` em vez do `APIConnectionError` real.
Reproduzido: 5 chamadas simultâneas com o servidor fora do ar geravam 1
`APIConnectionError` + 4 `AttributeError`. Corrigido: a condição agora é
`self._session is sessao or self._session is None` — o segundo caso cobre
"a reconexão de outra chamada acabou de falhar e zerou `_session`", levando
a chamada para o `_conectar_com_cooldown` (que repropaga o erro em cache) em
vez de tentar usar uma sessão que não existe. v1.8.7 — teste
`test_keep_alive_reconexao_falha_todas_recebem_erro_de_conexao_nao_attributeerror`
(verificado falhando contra a condição da 1.8.6 antes do fix, com
`asyncio.sleep(0)`/`asyncio.sleep(0.01)` forçando o entrelaçamento real das 5
chamadas — sem yields de verdade, o cenário nem chega a acontecer)._

_Correção 2026-09-17g (mesmo usuário, achou uma SEGUNDA regressão no próprio
cooldown, agora na 1.8.7 — lição reforçada: todo fix envolvendo timestamp de
falha precisa de teste com a tentativa demorando de verdade, não só falhando
rápido): `_conectar_com_cooldown` guardava `agora = loop.time()` capturado
ANTES de chamar `fn()` (`connect`/`reconnect`), e usava esse MESMO timestamp
como "quando a falha aconteceu" no cache. Se `fn()` demorasse mais que o
próprio cooldown (caso real: tentativa de conexão de ~30s vs cooldown de 5s),
o cache já nascia "expirado" pro próximo da fila — que então tentava
`fn()` de novo, esperando os mesmos ~30s, e assim por diante (bug
reproduzido pelo usuário: 5 chamadas simultâneas, tentativa de 0,6s vs
cooldown de 0,1s → 5 tentativas de ~0,6s cada, ~3s total, em vez de 1
tentativa + 4 reaproveitando o cache). Corrigido: o timestamp cacheado agora
é capturado DEPOIS de `fn()` falhar (`loop.time()` de novo, dentro do
`except`), não reaproveitado do início da tentativa. v1.8.8 — testes
`test_reconexao_lenta_ainda_usa_cooldown_com_chamadas_concorrentes` (caminho
de reconexão) e `test_conexao_inicial_lenta_ainda_usa_cooldown_com_chamadas_concorrentes`
(caminho da 1ª conexão) — ambos verificados falhando (`5 == 1`) contra o
código da 1.8.7 antes do fix._

_Última verificação: 2026-11-01 (manutenção diária; **Context7 indisponível** →
introspecção dos SDKs latest + WebFetch doc oficial). **Sem mudança de código**
no adapter MCP. Achado de doc (registrado na checklist acima e no
`maintenance/CLAUDE.md`): o doc oficial do MCP connector da Anthropic agora lista
DOIS headers beta válidos — `mcp-client-2026-09-15` e `mcp-client-2025-11-20`. O
`2025-11-20` que a lib envia **continua aceito** (não deprecado; só o `2025-04-04`
está deprecado) → nada quebra. O `2026-09-15` é superset (adiciona pin opcional da
lista de tools via blocos `mcp_tool_listing`); adotá-lo é feature, não fix →
PENDÊNCIA (exige reenvio dos blocos + teste contra server MCP real). SDKs latest
na venv: anthropic 2.3.0, openai 3.42.0, google-genai 2.34.0, groq 1.7.0,
mistralai 3.6.0 (import via `mistralai.client.Mistral` — fallback que a lib já
trata), mcp 2.3.0, ollama 0.6.3, boto3 1.43.123. Suíte: 1025 passed, 2 skipped.
Fonte: platform.claude.com/docs/en/agents-and-tools/mcp-connector._
