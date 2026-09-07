# Manutenção — Prompt registry

Guia interno. Código: `jangada_ai/prompts.py` (`PromptVersion.pull/push/render`).
Backend: `observability/src/routes/prompts.ts` + model `PromptVersion`.

## O que pode quebrar
- **Não depende de SDK de provider** — é só HTTP para o backend + o motor de
  template (`template.py`). O risco vem de mudanças no **contrato do endpoint**.
- Mantém a MESMA config da observabilidade (`JANGADA_OBSERVABILITY_API_KEY` +
  `_ENDPOINT`). Se mudar lá, muda aqui.

## Contrato com o backend
- `push`  → `POST /v1/prompts/:name/versions` (API key) `{template, tag?}` →
  `{id, name, version, tag}`.
- `pull`  → `GET  /v1/prompts/:name/resolve?tag=` (API key) →
  `{name, version, template, tag}` (404 se não houver).
- Resolução: tag pedida → tag `production` → versão mais nova.
- Dashboard (Cognito): `GET /v1/prompts`, `GET /v1/prompts/:name/versions`,
  `POST /v1/prompts`, `POST /v1/prompts/:name/tag` (rollback move a tag).

Se mudar o shape no backend, atualizar `prompts.py` na mesma leva.

## Invariantes
- **Opt-in**: prompt no código continua funcionando; `import jangada_ai` não exige
  rede. `pull/push` levantam só se faltar a chave (uso explícito).
- **Versões imutáveis**: `push` sempre cria nova versão; nunca edita as antigas.
- **Tag única por nome**: ao setar uma tag, o backend remove-a das outras versões
  do mesmo nome (garantido no app, não no schema).
- `render` usa `Template` (motor `{{ }}`), então é compatível com o resto da lib.

## Ligação prompt ↔ trace (IMPLEMENTADO)
- `PromptVersion.use()` (`prompts.py`) é um context manager que chama
  `observability.use_prompt(name, version)`; toda chamada de LLM dentro do `with`
  entra no trace com `promptName`/`promptVersion` (injetados em `_build_observation`,
  `observability.py`) — responde "qual prompt gerou isso?".
- Backend: os campos `promptName`/`promptVersion` da observation precisam existir no
  `observationSchema` (+ Prisma/migration). Ao mudar o shape, atualize os dois lados.

## Possível evolução
- Expor `promptVersionId` (id imutável) além de `name`/`version` na observation, se o
  painel precisar linkar direto à versão canônica no registry.

## Testes
- `tests/test_prompts.py` — render + pull/push com urlopen mockado (sem rede).
