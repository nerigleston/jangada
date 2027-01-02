# Profiles (quirks por modelo) — o que checar

**Código:** `jangada_ai/profiles.py`
**Por quê:** modelos do mesmo provider às vezes têm contratos diferentes.

## Pesquisar periodicamente

- [ ] **Novos modelos de raciocínio / "thinking"** e o que eles rejeitam ou renomeiam:
  - OpenAI gpt-5 **em diante** (regex `^gpt-(?:[5-9]|[1-9]\d)(?!\d)(?!.*chat)`):
    rejeita `temperature`, usa `max_completion_tokens`. Quando sair uma família
    nova (gpt-7…), confirmar que o contrato ainda é esse.
  - OpenAI: modelos que **recusam function tools no chat.completions** e pedem
    `/v1/responses` (ex.: gpt-5.6-luna, set/2026). Não é regra de profile: o
    `openai_compat` detecta a recusa, troca para a Responses API e memoriza o
    modelo (`_TOOLS_VIA_RESPONSES`). Checar se a mensagem de erro da OpenAI ainda
    cita `/v1/responses` — é o gatilho da troca.
  - Gemini 3.x **em diante (inclui o Gemini 4 Argon, GA 2026-10-13)**: descarta
    `temperature`/`top_p`/`top_k`; SÓ aceita `thinking_level`. A regra de profile
    casa `gemini-(?:[3-9]|[1-9]\d)` (não só `gemini-3`) — um major novo da MESMA
    família não pode escapar e cair em `thinking_budget` cru (400). ⚠️ No
    `gemini-4-argon`, `thinking_budget` E `thinking_level="MINIMAL"` dão **400**
    (a conversão budget→level da lib nunca emite MINIMAL, então é seguro).
  - Gemini 2.5: SÓ aceita `thinking_budget` (int). Misturar level+budget dá 400.
    Fica na sua PRÓPRIA regra (`gemini-2\.5`), fora da regex 3+.
- [ ] Mudança de **param de "thinking"/reasoning** (nome, valores aceitos).
- [x] Function calling multi-turn no **Gemini 3.x**: preservar *thought signatures*
  (integridade do histórico) — **IMPLEMENTADO** (ver seção abaixo); reconfirmar o
  shape a cada versão.

## Thinking do Gemini — transparente para o cliente (VERIFICADO jun/2026)

O cliente passa **só `thinking_budget`** (ou só `thinking_level`); a jangada adapta
à versão do modelo. Fonte: ai.google.dev/gemini-api/docs/thinking — "não pode usar
`thinking_level` no 2.5, nem `thinking_budget` no 3.x".

- **Profiles** (`profiles.py`) convertem por versão:
  - `gemini-3*`: `thinking_budget` → `thinking_level` (`LOW` se ≤0, senão `HIGH`).
  - `gemini-2.5*`: `thinking_level` → `thinking_budget` (LOW/MEDIUM/HIGH/MINIMAL →
    1024/8192/24576/0; outro → -1 automático).
- **Adapter** (`GeminiProvider._wrap_thinking`): empacota `thinking_budget`/
  `thinking_level`/`include_thoughts` no objeto nativo `types.ThinkingConfig`
  dentro do `GenerateContentConfig` (o config NÃO aceita esses campos soltos). Um
  `thinking_config` pronto (dict/objeto) é respeitado.
- ⚠️ Valores de `thinking_level`: `MINIMAL` só vale em Flash/Lite; `MEDIUM` só no
  3.0 Flash; `LOW`/`HIGH` valem em todos os 3.x (por isso o mapa budget→level usa
  só LOW/HIGH). Reconfirme os valores aceitos por submodelo a cada versão.

## Thought signatures do Gemini 3.x — passthrough opaco (VERIFICADO jul/2026)

O Gemini 3.x anexa um `thought_signature` (bytes opacos) a **cada function call**
e o **exige de volta, sem alteração**, quando o histórico é reenviado numa rodada
seguinte de tool calling. Se ele some, a API responde `400 INVALID_ARGUMENT`
("Function call is missing a thought_signature in functionCall parts"). O
`gemini-2.5` não usa signature (não é afetado). Fonte:
ai.google.dev/gemini-api/docs/thought-signatures; confirmado que o campo mora em
`types.Part.thought_signature` (não em `FunctionCall`) via context7 (python-genai).

Antes, a normalização (`Completion.tool_calls` → `ToolCallPart` → `Part`)
**descartava** esse campo, quebrando o `Agent`/`MCPClient` (e qualquer uso de
`tools=`) em multi-turno com Gemini 3. Correção (passthrough, sem a lib
interpretar o dado):

- **`ToolCall`/`ToolCallPart`** ganharam um saco opaco `metadata: dict` (em
  `message.py`) que a lib só preserva; `Completion.assistant_message()` propaga
  `ToolCall.metadata` → `ToolCallPart.metadata`.
- **Adapter Gemini** (`GeminiProvider._tool_calls`): lê o signature das *parts* do
  candidate (não de `resp.function_calls`, que não o expõe) e guarda em
  `metadata["gemini_thought_signature"]`; cai para `resp.function_calls` se o shape
  não trouxer parts (fakes de teste).
- **`_contents`**: ao remontar a `Part(function_call=...)`, reanexa
  `thought_signature=` a partir do `metadata` (só quando presente).

O mesmo mecanismo de `metadata` opaco serve para futuros dados de provider que
precisem sobreviver ao histórico (ex.: *signature* de blocos de thinking da
Anthropic em respostas estendidas — ainda NÃO implementado; o adapter Anthropic
hoje só extrai `text`/`tool_use`, sem preservar blocos `thinking`).

Testes: `tests/test_tools.py::TestGeminiTools::test_preserva_thought_signature_no_historico_multiturno`
e `test_sem_signature_metadata_vazio_e_part_sem_signature`.

## Como adicionar

Uma regra = `register_profile(provider, regex_modelo, Profile(drop=..., rename=..., transform=...))`.
Roda **depois** do `_translate` de cada adapter (canônico → nativo → profile → wrap).

## Como validar

`tests/test_adapters.py::test_profile_*` e `test_gemini_wrap_thinking_*`
(gpt-5 dropa temperature/renomeia; gemini-3 budget→level; gemini-2.5 level→budget;
empacotamento em ThinkingConfig).

---
_Última verificação: 2026-12-28 (manutenção diária; **Context7 indisponível** →
shapes por introspecção dos SDKs latest instalados (anthropic 2.25.0, openai 3.76.1,
google-genai 3.12.0, groq 1.7.0, mistralai 3.14.0, mcp 2.4.1; suíte completa +
`test_sdk_contracts` verdes) + WebFetch das páginas oficiais Google (pricing + thinking).
**Alterado (v1.31.2):** o regex de thinking do Gemini (`gemini-(?:[3-9]|[1-9]\d)`)
foi ampliado para cobrir também os **codinomes de elemento SEM prefixo de versão** —
hoje o **`gemini-helium`** (GA 2026-12-18), que é geração Gemini 4 e usa `thinking_level`
(argon/carbon/neon/hydrogen já casavam pelo "4-"), mas escapava por não ter dígito após
`gemini-`. Sem o fix, `thinking_budget` cru vazava e estourava 400 — mesma classe do
gemini-4-argon (v1.9.4) e do gpt-6-sol. Confirmado na fonte oficial que o helium usa
`thinking_level` (minimal/low/medium/high/xhigh, thinking on por default):
ai.google.dev/gemini-api/docs/thinking. Teste:
`test_adapters.py::test_profile_gemini_helium_herda_regra_do_4`. Reverifique na próxima
manutenção — ver CLAUDE.md._

_Verificação anterior: 2026-10-15 (manutenção diária; **Context7 indisponível** na
sessão → shapes por introspecção dos SDKs latest instalados + WebFetch das páginas
oficiais Google). **Alterado (v1.9.4):** a regra de thinking do Gemini foi ampliada
de `gemini-3` para `gemini-(?:[3-9]|[1-9]\d)` para incluir o **Gemini 4 Argon**
(GA 2026-10-13) — ele herda o contrato do 3.x (`thinking_level`; `thinking_budget`
dá 400; sampling ignorado). Sem a mudança, `thinking_budget` vazava cru e estourava
400 (mesma classe do `gpt-6-sol` que escapava do profile `gpt-5`). Preço novo
`gemini-4-argon` $2/$10 (cache $0.10) no `prices.json` da LP. Fontes:
ai.google.dev/gemini-api/docs/thinking, .../docs/latest-model,
ai.google.dev/gemini-api/docs/pricing. Reverifique modelos, preços, endpoints,
headers e versões de SDK na próxima manutenção — ver CLAUDE.md._

_Verificação anterior: jun/2026 (busca web/context7)._
