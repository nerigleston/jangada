# Ferramentas pré-prontas — o que checar

**Código:** `jangada_ai/prebuilt/*` (helper HTTP em `_http.py`)

## Pesquisar periodicamente (endpoints/params podem mudar)

- [ ] **Tavily** — `POST https://api.tavily.com/search`, Bearer. Params: `query`,
  `search_depth` (`basic`/`advanced`/`fast`/`ultra-fast`), `topic`
  (`general`/`news`/`finance`), `max_results`, `include_answer`. https://docs.tavily.com
- [ ] **Brave** — `GET https://api.search.brave.com/res/v1/web/search`, header
  `X-Subscription-Token`. https://api-dashboard.search.brave.com/app/documentation
- [ ] **OpenWeather** — `GET .../data/2.5/weather?q=&appid=&units=`. https://openweathermap.org/current
- [ ] **Wikipedia** — `w/api.php?action=query&generator=search&prop=extracts...` (sem chave).
- [ ] Mudanças de **autenticação** (header vs query, OAuth).

## Pontos sensíveis

- Todas usam o helper `_http` (retry em 429/5xx/timeout, respeita `Retry-After`,
  mensagens claras). Erros de runtime → **devolvem texto** (não levantam);
  falta de chave → `RuntimeError`.
- `api_key`/`timeout` são **keyword-only** (fora do schema do modelo).

## Como validar

`tests/test_prebuilt.py` (lógica dep-free + schema + erros + retry mockado).

---
_Última verificação: 2026-07-09 (docs.tavily.com). **Alterado nesta passada
(v1.3.0):** `tavily_search` passou a aceitar `topic="finance"` e
`search_depth="fast"`/`"ultra-fast"`, acompanhando a API atual do Tavily (com o
mapeamento `Literal`→`enum` do `tools.py`, o modelo vê esses valores). Brave/
OpenWeather/Wikipedia não foram reverificados nesta rodada — pendência. Reverifique
endpoints, params e autenticação na próxima manutenção — ver CLAUDE.md._
