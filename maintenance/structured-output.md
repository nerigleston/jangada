# Structured output — o que checar

**Código:** `parse`/`aparse` em cada adapter (`providers/*`)

## Pesquisar periodicamente

- [ ] **OpenAI**: helper `chat.completions.parse(response_format=Modelo)` ainda é
  o caminho? (vs. `response_format` json_schema). https://platform.openai.com/docs/guides/structured-outputs
  - ✅ **Reconfirmado 2026-09-05 (WebFetch — Context7 indisponível):** o helper
    `chat.completions.parse(..., response_format=Modelo)` → `ParsedChatCompletion`
    **continua existindo** no SDK atual; o caminho de `openai_compat.py` está intacto.
  - **Oportunidade (não aplicada — decisão humana):** as docs da OpenAI passaram a
    **recomendar a Responses API** `client.responses.parse(text_format=Modelo)` →
    `response.output_parsed` como caminho preferido de structured output (simétrico à
    nota GA da Anthropic abaixo). Não quebra nada — o helper de `chat.completions`
    segue suportado. Avaliar migração no futuro. https://developers.openai.com/api/docs/guides/structured-outputs
- [ ] **Groq**: `response_format={"type":"json_schema",...}` — formato e suporte.
  https://console.groq.com/docs/structured-outputs
- [ ] **Gemini**: `config.response_schema=Modelo` + `response_mime_type` → `resp.parsed`.
  https://ai.google.dev/gemini-api/docs/structured-output
- [ ] **Anthropic**: usamos **tool-forcing** (`tool_choice` fixo) → validar
  `tool_use.input`. ⚠️ **ATUALIZADO (reverificado 2026-07-17 via Context7
  `/anthropics/anthropic-sdk-python` + platform.claude.com/docs/en/build-with-claude/structured-outputs)**:
  o structured output **nativo** da Anthropic **saiu de beta (GA)**. O helper GA é
  `client.messages.parse(output_format=Modelo)` (namespace **estável** `messages`,
  não mais `beta`) → devolve `ParsedMessage` com `.parsed_output` validado; o
  equivalente de baixo nível é `messages.create(output_config={"format":{"type":
  "json_schema","schema":...}})`. **Nenhum header beta é mais necessário** (o antigo
  `structured-outputs-2025-11-13` segue só por período de transição). Confirmado no
  exemplo oficial `examples/structured_outputs.py` do SDK. **Oportunidade** (não
  aplicada — decisão humana): migrar `anthropic.py` do tool-forcing para
  `messages.parse(output_format=)`, mantendo o tool-forcing como fallback para
  modelos sem suporte. Como agora é **GA** (não mais beta instável), a barreira
  deixou de ser "avaliar estabilidade"; falta só decidir e testar no real. O
  tool-forcing atual segue funcionando — não é bug, é melhoria.

## Pontos sensíveis

- Pydantic v2 (`model_json_schema`, `model_validate`).
- OpenAI exige **objeto** no root do schema (não array) — ver `tools.py`/detect.
- **Truncamento por max_tokens**: `parse`/`aparse` chamam `Provider._check_truncation`
  (base.py) ANTES de validar — se `finish_reason == "length"` levanta
  `TruncatedError` com mensagem clara, em vez do `ValidationError` confuso sobre
  JSON cortado. Cada adapter normaliza o `finish_reason` no `_completion`: OpenAI/Groq
  `"length"` direto; Anthropic `stop_reason="max_tokens"`→`"length"`; Gemini
  `candidates[0].finish_reason` enum `MAX_TOKENS`→`"length"`. Reconfirme esses nomes
  a cada versão de SDK. `TruncatedError` fica FORA de TRANSIENT/DEFAULT_FAILOVER
  (retry/failover com o mesmo max_tokens não ajuda).

## Como validar

`tests/test_adapters.py` (parse por provider), `tests/test_structured*` e
`tests/test_truncation.py` (normalização de finish_reason + TruncatedError).

⚠️ **Ao surgir um Claude 5.x novo, confira se ele rejeita forced tool use** (a
regra desde Opus/Sonnet 5.5 e Fable/Mythos 5.1) e, se sim, inclua-o em
`_NO_FORCED_TOOLS` (`providers/anthropic.py`) + testes. Já mordeu em 5.2 (v1.14.4).

---
_Última verificação: 2026-07-17 (Context7 `/anthropics/anthropic-sdk-python`,
`/openai/openai-python`, `/googleapis/python-genai`, `/groq/groq-python`). OpenAI
`chat.completions.parse`, Groq `json_schema`+fallback json_object, Gemini
`response_schema`/`response_mime_type`→`resp.parsed` reconfirmados sem mudança.
**Alterado nesta passada:** nota da Anthropic atualizada — structured output nativo
saiu de beta para **GA** (`messages.parse(output_format=)`, sem header beta); só
texto do guia, sem mudança de código (tool-forcing segue o caminho-padrão).
Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima
manutenção — ver CLAUDE.md._

_Nota 2026-09-05 (WebFetch; Context7 indisponível na sessão): OpenAI
`chat.completions.parse` reconfirmado; acrescentada a oportunidade de doc da
Responses API `responses.parse(text_format=)` no checkbox OpenAI. Sem mudança de código._

_⚠️ Correção 2026-09-23 (v1.9.2) — **Opus 5.5 / Fable 5.1 quebravam o `parse`**:
esses modelos (lançados 2026-09-22) trazem um breaking change — **forced tool use
não é mais aceito**: `tool_choice` do tipo `"tool"` ou `"any"` retorna 400
`invalid_request_error` ("tool_choice: type 'tool' and 'any' are not supported for
this model"). Como o structured output da Anthropic FORÇA a tool `extract`
(`tool_choice={"type":"tool"}`), `parse()`/`aparse()` estourava 400 nesses modelos.
**Correção** (`providers/anthropic.py`): para os modelos em `_NO_FORCED_TOOLS`
(`opus-5[.-]5|fable-5[.-]1`) o `parse` usa `tool_choice="auto"` + **strict tool
use** (`strict: true` na tool + `additionalProperties: false` recursivo via
`_strict_schema`) — a migração que a Anthropic recomenda. Nos demais modelos o
tool-forcing segue igual (sem regressão). `complete(tool_choice=forçado)` nesses
modelos passou a levantar `UnsupportedError` (em vez de 400 cru). ⚠️ **Strict na
Anthropic NÃO exige todas as props em `required`** (a doc mostra campos opcionais
fora do `required`), diferente do strict json_schema da OpenAI — por isso o
`_strict_schema` só adiciona `additionalProperties:false`, sem reescrever `required`.
Fontes: platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5 +
.../agents-and-tools/tool-use/strict-tool-use. Testes:
`tests/test_adapters.py::test_anthropic_parse_opus55_usa_auto_e_strict` (+ async,
fable-5-1, e o UnsupportedError do complete). **Pendências**: (1) **Bedrock**
(`anthropic.claude-opus-5-5` via Converse) — `parse` também usa `toolChoice`
forçado (`bedrock.py`); se o Opus 5.5 no Bedrock rejeitar igual, precisa do mesmo
tratamento, MAS o suporte a strict tool use na Converse API não foi confirmado →
validar ao vivo antes. (2) migração p/ structured output **nativo**
(`messages.parse(output_format=)`, GA) segue como oportunidade — não aplicada
(auto+strict resolve o break com blast radius mínimo)._

_⚠️ Atualização 2026-12-22 (v1.31.1) — **Opus 5.6 e Sonnet 5.6 herdaram o break**:
os modelos `claude-opus-5-6` e `claude-sonnet-5-6` (GA dez/2026) rejeitam forced
tool use (400), como toda a família Claude 5.5+. O what's-new do Opus 5.6 afirma
explicitamente que ele "accepts the same thinking, effort, and **tool choice
settings** as Claude Opus 5.5"; o Sonnet 5.6 é a mesma geração e mantém o regime de
structured outputs (ambos listados em `supportedModels` de strict tool use). O regex
`_NO_FORCED_TOOLS` cobria só `opus-5[.-]5`/`sonnet-5[.-]5` → `parse()`/`aparse()`
estourava 400 nos 5.6. Ampliado para `opus-5[.-][56]`/`sonnet-5[.-][56]`; mesmo
caminho auto+strict dos 5.5. **Context7 indisponível** nesta sessão (conector
`connected` mas `enabledInChat: false`) → shape do SDK verificado por introspecção
(anthropic 2.24.0) + suíte completa; comportamento do modelo confirmado por WebFetch
das páginas oficiais. Testes: `test_anthropic_parse_opus56_usa_auto_e_strict` e
`...sonnet56...` (+ async e o UnsupportedError do complete no Opus 5.6). Preço:
Opus 5.6 = 4/20 (caía no genérico `claude-opus` 5/25 → sobrecobrança de 25%) e
cache dos 5.6 (read 0.05x) corrigidos em entradas próprias no `prices.json` da LP
(PR de preço separado). Fontes:
platform.claude.com/docs/en/models/opus-5-6/whats-new-opus-5-6,
.../sonnet-5-6/whats-new-sonnet-5-6,
.../agents-and-tools/tool-use/strict-tool-use. Pendência Bedrock segue idêntica
(agora `anthropic.claude-opus-5-6`/`-sonnet-5-6` também). Nota lateral da família
(temperature/top_p/top_k não-default → 400) segue não aplicada (decisão humana)._

_⚠️ Atualização 2026-11-13 (publicada na v1.14.4) — **Fable 5.2 e Mythos 5.2 herdaram o break**:
os modelos `claude-fable-5-2` e `claude-mythos-5-2` (GA 2026-11-09) rejeitam forced
tool use (400 `invalid_request_error`), como toda a família Claude 5.x. O regex
`_NO_FORCED_TOOLS` cobria só `fable-5.1`/`mythos-5.1` → `parse()`/`aparse()` estourava
400. Ampliado para `fable-5[.-][12]`/`mythos-5[.-][12]`; mesmo caminho auto+strict do
Opus/Sonnet 5.5. **Context7 indisponível** nesta sessão (conector `connected` mas
`enabledInChat: false`) → shape do SDK verificado por introspecção (anthropic 2.8.0) +
suíte completa; comportamento do modelo confirmado por WebFetch do migration guide
oficial. Testes: `test_anthropic_parse_fable52_usa_auto_e_strict` (+ async, mythos52,
e o UnsupportedError do complete). Fonte:
platform.claude.com/docs/en/models/fable-5-2/migration-guide. Pendência Bedrock segue
idêntica. Nota lateral da família (temperature/top_p/top_k não-default → 400) segue
não aplicada (decisão humana)._

_⚠️ Atualização 2026-09-30 (v1.9.3) — **Sonnet 5.5 herdou o mesmo break**: o
`claude-sonnet-5-5` (GA 2026-09-28) é um dos cinco breaking changes vs. Sonnet 5 e
**também rejeita forced tool use** (400). O regex `_NO_FORCED_TOOLS` não o cobria
(`opus-5[.-]5|fable-5[.-]1|mythos-5[.-]1`) → `parse()`/`aparse()` estourava 400.
Adicionado `sonnet-5[.-]5` ao regex; mesmo caminho auto+strict do Opus 5.5. Testes:
`test_anthropic_parse_sonnet55_usa_auto_e_strict` (+ async e o UnsupportedError do
complete). Preço inalterado (2/10, coberto pelo genérico `claude-sonnet-5`; cache
correto pelo multiplicador de família). Fonte:
platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5. Pendência
Bedrock segue idêntica (agora `anthropic.claude-sonnet-5-5` também). Nota lateral
(não aplicada, afeta toda a família Claude 5.x, não só o Sonnet 5.5): a doc do
Sonnet 5.5 confirma que `temperature`/`top_p`/`top_k` não-default retornam 400 — a
lib não dropa esses params por perfil (só envia se o usuário setar). Decisão humana._
