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
- [ ] **BrasilAPI** (`jangada_ai/prebuilt/br/brasilapi.py`) — pública, sem chave.
  `GET https://brasilapi.com.br/api/{cep/v2,cnpj/v1,banks/v1,feriados/v1,ddd/v1,taxas/v1}/...`.
  Reconfirmar shapes de resposta periodicamente (agrega várias fontes, campo pode
  sumir/mudar) — código já é defensivo (`.get()` em tudo). https://brasilapi.com.br/docs
- [ ] Mudanças de **autenticação** (header vs query, OAuth).

## Pontos sensíveis

- Todas usam o helper `_http` (retry em 429/5xx/timeout, respeita `Retry-After`,
  mensagens claras). Erros de runtime → **devolvem texto** (não levantam);
  falta de chave → `RuntimeError`.
- `api_key`/`timeout` são **keyword-only** (fora do schema do modelo).
- **`br/documentos.py`** (validação de CPF/CNPJ) é **puro** — sem rede, sem chave,
  só dígito verificador (mod-11). Não confundir com `consultar_cnpj` (BrasilAPI,
  consulta o cadastro real na Receita).

## Como validar

`tests/test_prebuilt.py` (lógica dep-free + schema + erros + retry mockado).
`tests/test_prebuilt_br.py` (validação de documentos + BrasilAPI com
`request_json` mockado, sem rede).

---
_Última verificação: 2026-07-09 (docs.tavily.com). **Alterado nesta passada
(v1.3.0):** `tavily_search` passou a aceitar `topic="finance"` e
`search_depth="fast"`/`"ultra-fast"`, acompanhando a API atual do Tavily (com o
mapeamento `Literal`→`enum` do `tools.py`, o modelo vê esses valores). Brave/
OpenWeather/Wikipedia não foram reverificados nesta rodada — pendência. Reverifique
endpoints, params e autenticação na próxima manutenção — ver CLAUDE.md._

_Verificação 2026-09-07 (curl direto na BrasilAPI, ao vivo): shapes de
`cep/v2`, `cnpj/v1`, `banks/v1`, `feriados/v1`, `ddd/v1` e `taxas/v1` **conferem
exatamente** com o que `br/brasilapi.py` espera (campos testados: `street`/
`neighborhood`/`city`/`state`/`location.coordinates` no CEP; `razao_social`/
`qsa[].nome_socio`/`logradouro`+`numero`+`bairro`+`municipio`+`uf` no CNPJ;
`fullName`/`code`/`ispb` no banco; `date`/`name`/`type` no feriado; `state`/
`cities` no DDD; `nome`/`valor` na taxa). Pendência do PR original (validar ao
vivo — rede bloqueada no ambiente de build) **resolvida**. Sem mudança de código._
