# Manutenção — Cache de respostas (`cache.py`)

Guia interno: o que conferir para manter o cache em dia. Não vai para o repo
público de docs.

## Threshold semântico depende do modelo de embedding

A escala de cosseno varia por modelo — não há número universal. Medições reais
(jun/2026), paráfrase vs. pergunta distinta:

- `text-embedding-3-small` (OpenAI): ~0.62 vs ~0.11.
- `gemini-embedding-001` (Gemini): ~0.90 vs ~0.49.

Default atual: `0.85`. Se trocar o modelo de embedding recomendado, **remeça** e
reavalie o default e a tabela em `docs/cache.md`. O teste de integração
(`tests/integration/test_live_cache.py`) usa `0.55` para separar as duas
distribuições nos dois providers — se a escala mudar, ajuste lá.

## O que NÃO cachear (mantido em `is_cacheable`)

- `tools=`/`mcp_servers=` (tool-calls variam / têm efeito).
- streaming (não passa por `_run`/`_arun`).
- só o candidato **primário** popula (i==0); fallback não cacheia.
- recusa de guardrail não entra (cache fica após `_guard_output`, e só quando
  `guarded is comp`).

## Pontos de injeção (client.py)

`_run`/`_arun`: consulta `self.cache.get/aget` logo após o guard de input; popula
`set/aset` após `_finalize` + guard de output. A chave é `(provider, model,
params)` + método normalizado (`cache_method`: sync e async compartilham) +
mensagens. Ao mexer no laço de candidatos, preserve a regra "só primário popula".

## Limites conhecidos (próximos passos se virar requisito)

- Cache é **local ao processo** (a `Completion` fica em memória; o vector store
  é usado só p/ similaridade). Para cache distribuído/persistente: serializar a
  `Completion` (texto/usage/cost; `parsed`/`raw` não são triviais) e guardar no
  próprio store ou num Redis.
- Sem métricas de hit-rate/falso-positivo embutidas — avaliar expor contadores.
