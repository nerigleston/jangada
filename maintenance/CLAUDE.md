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
  `lp/public/prices.json` e abra PR só na `jangada-lp`** — NÃO toque no `pricing.py`
  nem bumpe a lib. Em release de código, ressincronize o snapshot embutido
  (`cp lp/public/prices.json jangada/jangada_ai/prices.json`). Detalhes em
  `maintenance/pricing.md` (seção ARQUITETURA).

### Gemini (`providers/gemini.py`)
- **function_response usa `role="tool"`** — convenção ATUAL do google-genai
  (era `role="function"`, antigo). Confirmado no README oficial do python-genai.
- **`FunctionDeclaration` PROÍBE `additionalProperties`/`$schema`/`title`** (vêm de
  schema Pydantic) → `GeminiProvider._clean_schema` remove recursivamente.
  Confirmado: litellm#14330, google-genai#1815, ag2#2348. (Google passou a aceitar
  `additionalProperties` em nov/2025, mas o validador do SDK ainda é mais estrito.)
- **MCP por sessão = ASSÍNCRONO** (`client.aio` / `acomplete`). Exemplo oficial usa
  `async with ClientSession`. Sync levanta `UnsupportedError`.
- Detecção: `box_2d` `[ymin,xmin,ymax,xmax]` normalizado 0–1000 (formato do Gemini).
- `stop` → `stop_sequences` precisa ser **lista** (o config valida).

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
- **Structured output no Groq**: só alguns modelos aceitam `json_schema` —
  `openai/gpt-oss-20b/120b`, `gpt-oss-safeguard-20b`, `meta-llama/llama-4-scout`.
  `llama-3.3-70b-versatile` **NÃO**. A jangada detecta o 400 ("does not support
  ... json_schema") e **cai para JSON Object mode** (`response_format={"type":
  "json_object"}` + schema na instrução) — `parse()` funciona em qualquer modelo.
  Fonte: console.groq.com/docs/structured-outputs. Coberto em `test_structured_fallback.py`.
  - **strict json_schema** exige `additionalProperties: false` em TODO objeto (o
    Pydantic não põe). `_strict_json_schema()` adiciona recursivamente (inclui
    `$defs`). Sem isso, llama-4-scout/gpt-oss dão 400. Confirmado rodando real.

### Anthropic (`providers/anthropic.py`)
- MCP remoto via Messages API: `mcp_servers` + `MCPToolset` no `tools`, **header
  beta** `anthropic-beta: mcp-client-2025-11-20` (⚠️ MUDOU de `2025-04-04` —
  reconfirmar sempre). Mandamos via `extra_headers`/`extra_body` (robusto a versão).
- Sem `seed`. `max_tokens` obrigatório.
- ⚠️ **`anthropic>=1.0.0` removeu `temperature`/`top_p`/`top_k`** da assinatura de
  `messages.create()`/`.stream()`/`.parse()` (passá-los como kwarg = `TypeError`;
  a API ainda os aceita no corpo). O `_kwargs` do adapter os move p/ `extra_body`
  desde v1.8.2 (funciona também em `<1.0`). Confirmado no MIGRATION.md oficial:
  *"no longer accepted by the generated methods ... pass them through extra_body"*.
  [github.com/anthropics/anthropic-sdk-python/blob/main/MIGRATION.md]

### Capacidades por provider (reconfirmar)
- **Embeddings**: só OpenAI e Gemini. Anthropic/Groq **não** (Anthropic recomenda Voyage).
  - Modelo de embedding do **Gemini**: `gemini-embedding-001` (ou `gemini-embedding-2`).
    ⚠️ `text-embedding-004` **não existe** na API Gemini (dá 404). Fonte: ai.google.dev/gemini-api/docs/embeddings.
- **Áudio (transcribe)**: OpenAI, Groq, Gemini. Anthropic **não** (API não aceita áudio).
- **MCP**: Anthropic/OpenAI/Groq = remoto por URL; Gemini = sessão client-side (async).

---

## O que foi VERIFICADO na web nesta base vs. INFERIDO

- ✅ Verificado (com fonte): suporte MCP por provider; APIs de embeddings;
  `role="tool"` (context7); `additionalProperties` proibido no Gemini; preços
  principais (gpt-4.1/-5, Opus/Sonnet/Haiku, Gemini 2.5/embedding);
  **`openai>=1.66`** (Responses API entrou na 1.66.0, 2025-03-11 — CHANGELOG).
- ⚠️ NÃO verificado (confirmar): preços de modelos "2026" futuristas (gpt-5.2,
  gemini-3.x); preço `llama-3.1-8b`; Groq SDK ter `.responses`.
