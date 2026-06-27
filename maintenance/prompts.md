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

## Possível evolução
- Linkar `promptVersionId` ao trace/observation ("qual prompt gerou isso?") —
  exige threadar o id pela chamada (`complete`/`parse`) até a observation.

## Testes
- `tests/test_prompts.py` — render + pull/push com urlopen mockado (sem rede).
