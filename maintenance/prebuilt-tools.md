# Ferramentas pré-prontas — o que checar

**Código:** `jangada_ai/prebuilt/*` (helper HTTP em `_http.py`)

## Pesquisar periodicamente (endpoints/params podem mudar)

- [ ] **Tavily** — `POST https://api.tavily.com/search`, Bearer. Params: `query`,
  `search_depth`, `topic`, `max_results`, `include_answer`. https://docs.tavily.com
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
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
