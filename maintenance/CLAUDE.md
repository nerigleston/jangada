# CLAUDE.md — manutenção (LEIA ANTES DE ATUALIZAR QUALQUER FEATURE)

## 🔴 REGRA Nº 1 — SEMPRE VERIFICAR NA INTERNET. NUNCA DA MEMÓRIA.

Em **TODAS as hipóteses**, antes de afirmar ou alterar qualquer um destes,
**busque na fonte oficial** (Context7 MCP para SDK; WebSearch/WebFetch para
docs/pricing/changelog) e **cite a fonte** no que escrever:

- nomes de modelo e se existem / foram deprecados
- **preços** (mudam toda hora) — sempre da página de pricing do provider
- shapes de endpoint, nomes de parâmetro, formato de request/response
- **headers beta** e versões mínimas de SDK
- qual provider suporta qual capacidade (embeddings, áudio, MCP, vision)

Se **não der pra confirmar**, NÃO afirme o número/fato: marque como
"não verificado — confirmar em <link>" e deixe explícito. É melhor admitir do
que inventar. (Já aconteceu de eu chutar `openai>=1.66` sem confirmar — evite.)

**Fluxo ao mexer numa feature:** ler `maintenance/<feature>.md` + este arquivo →
verificar na web/context7 → alterar código → rodar `tests/test_<feature>.py` →
**atualizar o `.md` da feature** com o que descobriu (e a fonte).

---

## ⚠️ Nuances e gotchas confirmados (com fonte)

### Pricing (`pricing.py`)
- **ORDEM importa**: `register_price` PREPENDE → registrar **genérico antes do
  específico** (senão `gpt-4o` casa com `gpt-4o-mini`). Bug real já corrigido;
  `tests/test_pricing.py` cobre as sobreposições.
- **Claude Opus 4.8 = $5/$25** (não o legado $15/$75). Sonnet 4.6 = $3/$15,
  Haiku 4.5 = $1/$5. Embeddings = só input (output 0). [metacto/anthropic pricing 2026]
- Modelo sem entrada → `compute_cost` devolve `None` (honesto). Não invente preço.
- 🏛️ **Preço mora SÓ no JSON** (não há mais tabela hardcoded no `pricing.py`; ele
  carrega `jangada_ai/prices.json` empacotado como fallback offline). O canônico é o
  servido em `jangada.dev.br/prices.json` (= `lp/public/prices.json`), que o
  auto-refresh/`refresh_prices()` sobrepõe em runtime. **Preço puro: edite SÓ o
  `lp/public/prices.json` e publique DIRETO na `master` da `jangada-lp`, sem PR**
  (só depois das checagens de `maintenance/pricing.md`) — NÃO toque no `pricing.py`
  nem bumpe a lib. Em release de código, ressincronize o snapshot embutido
  (`cp lp/public/prices.json jangada/jangada_ai/prices.json`). Detalhes em
  `maintenance/pricing.md` (seção ARQUITETURA).

### Gemini (`providers/gemini.py`)
- ⚠️ **CORRIGIDO em 1.8.2 — a nota anterior aqui estava ERRADA.** function_response
  do Gemini NÃO tem role nativo `"tool"` (nem `"function"`) — a API só aceita
  `role="user"`/`"model"` em `Content`. O `_contents()` mandava `role="tool"` por
  engano (não confirmado de fato contra a API real na época); passava
  despercebido em modelos com validação frouxa (`gemini-3-flash-preview`) e só
  deu 400 `INVALID_ARGUMENT` (`Role 'tool' is not supported`) num modelo com
  validação estrita (`gemini-3.8-flash`) — reportado por um usuário da lib.
  Resultado de ferramenta vai como `role="user"` (mesmo tratamento do
  Anthropic). Lição: "confirmado" sem reproduzir contra a API real não é
  confirmado — reveja a regra nº 1 no topo deste arquivo.
- **`FunctionDeclaration` PROÍBE `additionalProperties`/`$schema`/`title`** (vêm de
  schema Pydantic) → `GeminiProvider._clean_schema` remove recursivamente.
  Confirmado: litellm#14330, google-genai#1815, ag2#2348. (Google passou a aceitar
  `additionalProperties` em nov/2025, mas o validador do SDK ainda é mais estrito.)
- **MCP por sessão = ASSÍNCRONO** (`client.aio` / `acomplete`). Exemplo oficial usa
  `async with ClientSession`. Sync levanta `UnsupportedError`.
- Detecção: `box_2d` `[ymin,xmin,ymax,xmax]` normalizado 0–1000 (formato do Gemini).
- `stop` → `stop_sequences` precisa ser **lista** (o config valida).
- ⚠️ **Resposta vazia intermitente com tools** (confirmado por um usuário: ~8%
  das chamadas com `tools=`, não é bug da jangada nem regressão de código —
  o Gemini genuinamente devolve isso às vezes): `parts=None`, `finish_reason=
  STOP`, 0 tokens de saída. `_guard_resposta_vazia` (`complete`/`acomplete`,
  1.8.6) detecta esse padrão exato (sem texto, sem tool_calls, finish_reason
  em `STOP`/`None`, 0 output_tokens) e levanta `ServerError` — cai no
  retry-com-backoff/fallback já existentes. `finish_reason` de bloqueio (ex.:
  `SAFETY`) fica de fora de propósito (repetir não ajuda, é política).

### OpenAI / Groq (`providers/openai_compat.py`)
- **MCP só na Responses API** (`client.responses.create`, `tools=[{type:"mcp"}]`),
  NÃO no `chat.completions`. Caminho separado no adapter.
- **`openai>=1.66`** para a Responses API — ✅ CONFIRMADO: `/v1/responses` entrou
  na **v1.66.0 (2025-03-11)** ("api: add /v1/responses and built-in tools").
  Fonte: openai-python CHANGELOG.md.
- ⚠️ **Groq**: o SDK nativo tem suporte **limitado** à Responses API; o jeito
  confiável é o **client OpenAI apontando para `https://api.groq.com/openai/v1`**.
  Nosso código usa o SDK groq direto — pode falhar no real (é beta). [GroqDocs responses-api]
- `chat.completions` não tem `top_k`.
- **Structured output no Groq**: só alguns modelos aceitam `json_schema` (lista
  reconfirmada 2026-09-27 na fonte oficial): **strict** (`strict:true`) em
  `openai/gpt-oss-20b`, `openai/gpt-oss-120b` e **`qwen/qwen3.8-27b`** (novo);
  **best-effort** (`strict:false`) adiciona `openai/gpt-oss-safeguard-20b` (⚠️ este
  NÃO aparece mais no strict). `meta-llama/llama-4-scout` **NÃO consta mais** na doc
  do Groq (removido); `llama-3.3-70b-versatile` também **não**. A jangada detecta o
  400 ("does not support ... json_schema") e **cai para JSON Object mode**
  (`response_format={"type":"json_object"}` + schema na instrução) — `parse()`
  funciona em qualquer modelo (por isso o drift é só de doc; o código não quebra).
  Fonte: console.groq.com/docs/structured-outputs. Coberto em `test_structured_fallback.py`.
  - **strict json_schema** exige `additionalProperties: false` em TODO objeto (o
    Pydantic não põe). `_strict_json_schema()` adiciona recursivamente (inclui
    `$defs`). Sem isso, gpt-oss/qwen3.8-27b dão 400. Confirmado rodando real.
  - ⚠️ **PENDÊNCIA (não editado nesta rodada — arquivos governantes/código):** a
    lista antiga (com `llama-4-scout`) ainda aparece no **root `CLAUDE.md`** (mapa de
    structured output) e no docstring de `providers/openai_compat.py`. Sincronizar
    quando houver release de código; e `_json_schema_format` sempre manda `strict:true`,
    então `gpt-oss-safeguard-20b` (só best-effort) cairá para json_object — inócuo.

### Anthropic (`providers/anthropic.py`)
- MCP remoto via Messages API: `mcp_servers` + `MCPToolset` no `tools`, **header
  beta** `anthropic-beta: mcp-client-2025-11-20` (⚠️ MUDOU de `2025-04-04` —
  reconfirmar sempre). Mandamos via `extra_headers`/`extra_body` (robusto a versão).
  ⚠️ **2026-10-29**: a página oficial agora lista DUAS versões ativas
  (`mcp-client-2026-09-15, mcp-client-2025-11-20`). A `2025-11-20` que usamos
  **segue válida/suportada** (só a `2025-04-04` está deprecada) → nada quebra. A
  `2026-09-15` é superset (adiciona pin da lista de tools) — migrar é oportunidade,
  não correção. Ver `maintenance/mcp.md` ("Última verificação" 2026-10-29).
- Sem `seed`. `max_tokens` obrigatório.

### Capacidades por provider (reconfirmar)
- **Embeddings**: só OpenAI e Gemini. Anthropic/Groq **não** (Anthropic recomenda Voyage).
  - Modelo de embedding do **Gemini**: `gemini-embedding-001` (ou `gemini-embedding-2`).
    ⚠️ `text-embedding-004` **não existe** na API Gemini (dá 404). Fonte: ai.google.dev/gemini-api/docs/embeddings.
- **Áudio (transcribe)**: OpenAI, Groq, Gemini. Anthropic **não** (API não aceita áudio).
- **MCP**: Anthropic/OpenAI/Groq = remoto por URL; Gemini = sessão client-side (async).

---

## O que foi VERIFICADO na web nesta base vs. INFERIDO

- ✅ Verificado (com fonte): suporte MCP por provider; APIs de embeddings;
  `additionalProperties` proibido no Gemini; preços principais (gpt-4.1/-5,
  Opus/Sonnet/Haiku, Gemini 2.5/embedding); **`openai>=1.66`** (Responses API
  entrou na 1.66.0, 2025-03-11 — CHANGELOG).
- ⚠️ NÃO verificado (confirmar): preços de modelos "2026" futuristas (gpt-5.2,
  gemini-3.x); preço `llama-3.1-8b`; Groq SDK ter `.responses`.
- ❌ **Já foi "verificado" errado**: o `role="tool"` do Gemini pra
  function_response estava marcado como "confirmado (context7)" nesta linha —
  não era. Era `role="user"`. Só apareceu num relatório de bug real de usuário
  (gemini-3.8-flash), meses depois. Corrigido em 1.8.2 — ver nota em
  "Gemini (providers/gemini.py)" acima.
