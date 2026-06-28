# Profiles (quirks por modelo) — o que checar

**Código:** `jangada_ai/profiles.py`
**Por quê:** modelos do mesmo provider às vezes têm contratos diferentes.

## Pesquisar periodicamente

- [ ] **Novos modelos de raciocínio / "thinking"** e o que eles rejeitam ou renomeiam:
  - OpenAI gpt-5*: rejeita `temperature`, usa `max_completion_tokens`.
  - Gemini 3.x: descarta `temperature`/`top_p`/`top_k`; SÓ aceita `thinking_level`.
  - Gemini 2.5: SÓ aceita `thinking_budget` (int). Misturar level+budget dá 400.
- [ ] Mudança de **param de "thinking"/reasoning** (nome, valores aceitos).
- [ ] Function calling multi-turn no **Gemini 3.x**: preservar *thought signatures*
  (integridade do histórico) — reconfirmar a cada versão.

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
- ⚠️ Valores de `thinking_level`: `MINIMAL` só vale em Flash/Lite; `MEDIUM` vale (e é
  o **default**) no Gemini 3.5 Flash — antes a doc dizia "só no 3.0 Flash", desatualizado
  (verif. 2026-06-28, ai.google.dev/gemini-api/docs/whats-new-gemini-3.5); `LOW`/`HIGH`
  valem em todos os 3.x (por isso o mapa budget→level usa só LOW/HIGH, ambos sempre
  válidos). Reconfirme os valores aceitos por submodelo a cada versão.

## Como adicionar

Uma regra = `register_profile(provider, regex_modelo, Profile(drop=..., rename=..., transform=...))`.
Roda **depois** do `_translate` de cada adapter (canônico → nativo → profile → wrap).

## Como validar

`tests/test_adapters.py::test_profile_*` e `test_gemini_wrap_thinking_*`
(gpt-5 dropa temperature/renomeia; gemini-3 budget→level; gemini-2.5 level→budget;
empacotamento em ThinkingConfig).

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
