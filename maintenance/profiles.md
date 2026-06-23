# Profiles (quirks por modelo) — o que checar

**Código:** `jangada_ai/profiles.py`
**Por quê:** modelos do mesmo provider às vezes têm contratos diferentes.

## Pesquisar periodicamente

- [ ] **Novos modelos de raciocínio / "thinking"** e o que eles rejeitam ou renomeiam:
  - OpenAI gpt-5*: rejeita `temperature`, usa `max_completion_tokens`.
  - Gemini 3.x: descarta `temperature`/`top_p`/`top_k`; `thinking_budget` → `thinking_level`.
- [ ] Mudança de **param de "thinking"/reasoning** (nome, valores aceitos).
- [ ] Function calling multi-turn no **Gemini 3.x**: preservar *thought signatures*
  (integridade do histórico) — reconfirmar a cada versão.

## Como adicionar

Uma regra = `register_profile(provider, regex_modelo, Profile(drop=..., rename=..., transform=...))`.
Roda **depois** do `_translate` de cada adapter (canônico → nativo → profile).

## Como validar

`tests/test_adapters.py::test_profile_*` (gpt-5 dropa temperature/renomeia;
gemini-3 thinking_budget→level).

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
