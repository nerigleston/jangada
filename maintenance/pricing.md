# Pricing — o que checar (A MAIS VOLÁTIL)

**Código:** `jangada_ai/pricing.py`
**Natureza:** preços aproximados — **muda com frequência**. Dois regimes:
**tokens** (`_PRICES`, USD/1M) e **áudio por minuto** (`_AUDIO_PRICES`, USD/min).

## 🏛️ ARQUITETURA — preço mora no JSON, NÃO no .py (LEIA ANTES DE EDITAR)

**FONTE ÚNICA: o `prices.json`.** Não há mais tabela hardcoded no `pricing.py` —
ele só **carrega um JSON** no import. Há um único formato (JSON) em dois papéis:

1. **`prices.json` SERVIDO** = **canônico** para atualizações. Físico em
   **`lp/public/prices.json`**, servido em **`jangada.dev.br/prices.json`**. É o que
   a lib busca em runtime e o que a manutenção diária edita.
2. **`jangada_ai/prices.json` EMPACOTADO** = **fallback offline** (vai no wheel).
   `pricing.py` o carrega no import via `_load_embedded_prices()` → `load_prices`,
   garantindo `import jangada_ai` sem rede e um preço-base sempre. É um **snapshot**
   do canônico, **sincronizado a cada release da lib** (não editar à mão).

Em runtime, o servido **sobrepõe** o embutido automaticamente: `compute_cost` chama
`_maybe_auto_refresh()` (logo abaixo de cada chamada de provider) → `refresh_prices()`
**em background**, 1x por processo, cache em `~/.cache/jangada/prices.json` (TTL **1
dia**) → rede no máximo 1x/dia. Nunca no import; não bloqueia (thread daemon);
desligável com env `JANGADA_NO_PRICE_REFRESH=1`. Manual/síncrono:
`jangada_ai.refresh_prices()` (boot, `force=True`, URL custom). URL em
`DEFAULT_PRICES_URL`; env `JANGADA_PRICES_URL` é override opcional. Falha de rede →
cache → embutido; nunca levanta.

Funções: `load_prices(dict)` (aplica o JSON; usado no import e no refresh),
`export_prices()` (tabela→dict, utilitário), `refresh_prices(...)`,
`_maybe_auto_refresh()`, `_load_embedded_prices()`. Formato do JSON:
`{"version":1,"updated_at":"YYYY-MM-DD","token":[{pattern,input,output}...],"audio":
[{pattern,per_minute}...]}`. **ORDEM** das listas: GENÉRICO antes, ESPECÍFICO depois
(`load_prices` PREPENDE → específico fica na frente e vence; ex.: `gpt-4o-mini` depois
de `gpt-4o`). `pattern` é regex (escape o ponto: `gemini-3\\.1-pro`).

### ⭐ Fluxo da manutenção diária — preço puro = SÓ o JSON da LP

Quando a passada SÓ mexe em **preço/modelo** (nada de shape de SDK, feature ou
comportamento):

- **NÃO toque no `pricing.py`** nem bumpe a versão da lib. Edite **apenas o
  `lp/public/prices.json`** (adicione/ajuste a entrada na seção `token`/`audio`,
  respeitando a ordem genérico→específico, e bumpe `updated_at`).
- **Publique DIRETO na `master` do `jangada-lp`, sem PR** (decisão do dono,
  2026-10-27) → Amplify publica o `prices.json` no push → todo mundo pega na hora
  (auto-refresh), sem `pip install -U`. Antes do push, TODAS verdes:
  1. parta da `origin/master` atual e o diff toca **só** `public/prices.json`;
  2. o loader da lib aceita o catálogo **sem aviso de regra ofuscada**:
     `python -W error::UserWarning -c "import json; from jangada_ai import pricing as p; p.load_prices(json.load(open('../jangada-lp/public/prices.json')), _source='embedded')"`;
  3. cada modelo novo/alterado resolve para a regra NOVA (`p._rule_for(id)`) e o
     `compute_cost` de 1M in + 1M out dá o esperado;
  4. todo preço tem fonte oficial no corpo do commit — na dúvida, não publique.
  Push rejeitado → `pull --rebase`, refaça as checagens e tente uma vez; se ainda
  falhar (ou faltar permissão na `master`), caia no fluxo antigo: branch
  `claude/prices-AAAA-MM-DD` + PR. O relatório do dia vai numa issue no `jangada`.
- O snapshot embutido (`jangada_ai/prices.json`) fica para trás de propósito; ele
  só serve offline e é ressincronizado no próximo release de código.

### Sincronizar o snapshot embutido (só em release de CÓDIGO da lib)

Quando for sair um release do `jangada` por **outro motivo** (código), atualize de
quebra o fallback embutido a partir do canônico, para o wheel não levar preço velho:

```bash
cp lp/public/prices.json jangada/jangada_ai/prices.json
```

> Tanto o `prices.json` servido quanto o embutido são **dados** — edite o servido
> (LP); o embutido é cópia. Nunca volte a hardcodar preço no `pricing.py`.

## Pesquisar periodicamente (toda vez que mexer aqui)

- [ ] Preço **input/output por 1M tokens** de cada modelo na tabela:
  - OpenAI: https://platform.openai.com/docs/pricing  (ou openai.com/api/pricing)
  - Anthropic: https://www.anthropic.com/pricing#api
  - Gemini: https://ai.google.dev/gemini-api/docs/pricing
  - Groq: https://groq.com/pricing
- [ ] Preço de **transcrição por minuto** (Whisper/gpt-4o-transcribe):
  - OpenAI audio: https://platform.openai.com/docs/pricing (seção transcription)
  - Groq speech-to-text: https://groq.com/pricing (por hora → dividir por 60)
- [ ] **Modelos novos** sem entrada na tabela (cair em preço 0 / None silencioso).
- [ ] Preços diferenciados (cache, batch, contexto longo) — hoje a tabela é simples;
  decidir se vale modelar (ver "Multimodal e cache" abaixo).

## Como multimodal é contabilizado (VERIFICADO jun/2026)

- **Imagem (vision)**: NÃO há preço separado e **não precisa** — os três providers
  **tokenizam a imagem** (por tiles/patches) e contam esses tokens dentro de
  `prompt_tokens`/`input_tokens`. Logo o custo da imagem já sai pela tabela de
  tokens normal; nada a fazer no código além de ter o modelo na tabela.
  Como cada um conta (VERIFICADO jun/2026 — reconfirmar, muda por modelo):
  - **OpenAI**: tiles de 512×512 em `detail:"high"`; `detail:"low"` é **fixo ~85
    tokens** (bem mais barato). [community.openai vision tokens]
  - **Anthropic**: ~`(largura×altura)/750` tokens (patches de 28×28); imagens
    grandes são redimensionadas antes. [platform.claude vision]
  - **Gemini**: ≤384px = **258 tokens**; maiores em tiles de 768×768 × 258 tokens.
    [ai.google.dev tokens]
  - Dica de custo p/ quem usa a lib: reduzir resolução / `detail:"low"` (OpenAI) ou
    `media_resolution` baixa (Gemini) corta tokens de imagem 2–10×. Isso é escolha
    do chamador (a jangada repassa os bytes), não da tabela de preços.
- **Áudio (transcrição)**: cobrado **por minuto de áudio**, não por token. Tratado
  em `_AUDIO_PRICES` + `compute_cost`:
  - Só entra se o `usage` trouxer `audio_seconds`. Os adapters OpenAI/Groq leem a
    duração do response (`response_format="verbose_json"`) ou do
    `AudioPart.duration` (informado pelo usuário). Sem duração → `cost=None`.
  - `compute_cost` dá **prioridade ao áudio** quando há `audio_seconds` + preço de
    áudio, e **ignora tokens** (evita dupla contagem em modelos token-based como
    `gpt-4o-transcribe`, que casam com `gpt-4o` na tabela de tokens). Coberto em
    `tests/test_pricing.py`.
  - Preços jun/2026: OpenAI `whisper-1`/`gpt-4o-transcribe` $0.006/min,
    `gpt-4o-mini-transcribe` $0.003/min; Groq `whisper-large-v3` $0.111/h,
    `whisper-large-v3-turbo` $0.04/h. [costgoat/openai-transcription, groq/pricing]
  - **Gemini** transcreve via `generateContent` (multimodal): o áudio vira input
    tokens → custo já sai pela tabela de tokens. Sem preço por minuto.
  - ⚠️ Groq fatura **mínimo de 10s** por request — não modelado (subestima clipes
    muito curtos).
- **Cache (prompt caching)**: NÃO modelado. OpenAI (`cached_tokens` em
  `prompt_tokens_details`) e Anthropic (`cache_read/creation_input_tokens`) cobram
  o cache a uma taxa menor; hoje a jangada conta tudo a preço cheio de input
  (superestima quando há cache). Decidir se vale capturar + taxa de cache.
  - **Gatilho para sair de "limitação" e virar bug** (faça na MESMA PR): no dia em
    que `cost`/`custo_ia_usd` deixar de ser métrica interna **relativa** e for
    exposto **por tenant** (painel, `GET /jobs`) ou virar base de faturamento.
    Aí "estimei ~3x o input real" não é disclaimer, é número errado num lugar que
    importa. O erro infla justamente em workload com **system prompt grande e
    estável reusado** (analyzers página a página) — o pior caso é o nosso.
  - Taxas de cache read p/ quando modelar: **Anthropic ~10%** do input,
    **OpenAI ~50%** (reconfirmar na página de pricing). Capturar `cached_tokens`
    no `_completion` de cada adapter e descontar em `compute_cost`.

## Detecção de objetos (`detect.py`) — não devolve custo

- `detect_objects`/`adetect_objects` retornam `list[Detection]`, **não**
  `Completion` — então o `cost`/`usage` da chamada interna `llm.parse()` é
  **descartado**. É uma chamada barata (recomenda-se um modelo flash/lite). Quem
  precisar do custo deve chamar `llm.parse(...)` direto e ler `.cost`. Documentado
  como armadilha conhecida.

## Pontos sensíveis

- ⚠️ **ORDEM das regras** (já causou bug): `register_price`/`register_audio_price`
  PREPENDEM, então o específico tem que ser registrado DEPOIS do genérico para ser
  checado antes. Ex.: `gpt-4o` antes de `gpt-4o-mini`; `whisper-large-v3` antes de
  `whisper-large-v3-turbo`. Cobertura: `tests/test_pricing.py`.
  - **Rede de segurança**: `load_prices` agora detecta INVERSÃO no lote carregado
    (específico antes do genérico que o casa) e emite `UserWarning` — antes a
    inversão cobrava o preço genérico em silêncio (ex.: `glm-4.7` no lugar de
    `glm-4.7-flash`, 8,6×). A checagem é só do lote (não falso-positiva por
    sobreposição embutido↔remoto). Se editar o catálogo fora de ordem, o aviso avisa.
- `compute_cost()` é chamado após cada sucesso e seta `Completion.cost`. Se o
  modelo não está na tabela, o custo fica `None` (honesto) — não invente preço.
  - **Custo parcial**: os agregadores (`Flow`/`Graph`/`SquadResult`, `AgentResult`)
    somam só os custos conhecidos em `.cost` e expõem `.cost_complete` (`False` se
    algum nó caiu em `None`). Antes o `None` virava `0.0` silenciosamente e o total
    parecia completo. Ao mexer em custo agregado, propague `cost_complete`.
- **Embeddings** já estão na tabela (só input, output=0).
- Conferir modelos novos sem entrada e **preços que mudaram** (ex.: Claude Opus
  caiu de 15/75 para 5/25 no 4.8).

## Regra

Sempre deixar claro no doc/README que **é estimativa, não billing**.

## Verificação 2026-06-28 (manutenção diária)

Preços EXISTENTES reconfirmados na fonte oficial (sem mudança): Anthropic
Opus/Sonnet/Haiku ($5/$25, $3/$15, $1/$5); OpenAI gpt-4o/4.1/5/5.2 + embeddings +
transcrição; Gemini 2.5-flash/-lite/-pro e 3.5-flash + gemini-embedding-001; Groq
llama-3.1-8b/3.3-70b + whisper v3/turbo. Fontes: platform.claude.com/docs/pricing,
developers.openai.com/api/docs/pricing, ai.google.dev/gemini-api/docs/pricing,
groq.com/pricing (estas três só via snippets de busca — HTML oficial deu 403 no proxy).

Mudanças aplicadas (PATCH v1.0.1):
- **CORRIGIDO** `gemini-3.1-flash-lite`: era `0.10/0.40` (preço do 2.5-flash-lite,
  copiado por engano) → **`0.25/1.50`**. [devtk.ai/models/gemini-3-1-flash-lite, tokenmix]
- **NOVO** `claude-fable-5` `10.00/50.00` (GA 09/06/2026, modelo top). [platform.claude.com/docs/pricing]
- **NOVO** `gemini-3.1-pro` `2.00/12.00` (≤200k). [metacto, tokenmix, aipricing.guru]
- **NOVO** `gpt-5.4` `2.50/15.00`, `gpt-5.4-mini` `0.75/4.50`, `gpt-5.5` `5.00/30.00`. [pricepertoken, devtk.ai, morphllm]

Mudanças aplicadas (PATCH v1.0.2 — 2ª passada do dia 2026-06-28):
- **NOVO** `gpt-oss-20b` `0.075/0.30` e `gpt-oss-120b` `0.15/0.60` (Groq). São os
  substitutos que o Groq **recomenda** para os llama depreciados (ver abaixo) e a
  lib já os referencia no fallback de structured output, mas caíam em `cost=None`.
  Resolve o conflito do output do 120b: a fonte oficial Groq é **$0.60** (o $0.75
  era de outro provedor). [groq.com/blog/gpt-oss-improvements-prompt-caching-and-lower-pricing, groq.com/pricing]
- **CONFIRMADO sem mudança**: header beta MCP da Anthropic segue
  `anthropic-beta: mcp-client-2025-11-20` (não mudou). [docs.anthropic.com/en/docs/agents-and-tools/mcp-connector]

Pendências (NÃO alteradas — precisam de confirmação na fonte oficial / decisão humana):
- **Groq deprecou (17/06/2026)** `llama-3.1-8b-instant` e `llama-3.3-70b-versatile`
  no free/dev-tier (enterprise com committed-spend não afetado). Ainda funcionam;
  **EOL/shutdown NÃO confirmado**. NÃO removi os preços (modelos ainda existem); só
  adicionei comentário de aviso no `pricing.py` e os substitutos gpt-oss. Migração
  recomendada pelo Groq: `gpt-oss-20b` (← 8b) e `gpt-oss-120b`/`qwen/qwen3.6-27b`
  (← 70b). [console.groq.com/docs/deprecations — reconfirmar shutdown]
- `qwen/qwen3.6-27b` (substituto recomendado do 70b): **preço NÃO confirmado** na
  fonte oficial Groq — não adicionado. Confirmar em groq.com/pricing.
- **Tiers de contexto longo** (>200k Gemini 2.5-pro = 2.50/15; >270k GPT-5.x ~2x) NÃO
  modelados — a tabela é single-tier (subfatura prompts grandes). Decidir se vale modelar.
- `gpt-5.1` preço incerto / possível deprecação — não adicionado.
- `claude-mythos-5` (10/50, limited availability/Project Glasswing) — não adicionado (não é GA público).
- `gemini-3.1-pro` id exato (vs `-preview`) a confirmar.

## Verificação 2026-07-02 (manutenção diária)

Preços existentes reconfirmados na fonte (sem mudança): Anthropic Opus/Sonnet/Haiku/
Fable/Sonnet-5; OpenAI gpt-4o/4.1/5/5.4/5.4-mini/5.5 + embeddings + transcrição;
Gemini 2.5/3.x família + gemini-embedding-001; Groq gpt-oss + llama + whisper.
Fontes: developers.openai.com/api/docs/pricing, platform.claude.com/docs pricing,
ai.google.dev/gemini-api/docs/pricing, groq.com/pricing, mistral.ai/pricing (HTML
oficial 403 no proxy → confirmado via snippets cruzados: pricepertoken, aipricing.guru,
openrouter, metacto, cloudzero).

Mudanças aplicadas (SÓ no `prices.json` da LP; snapshot embutido ressincronizado no
release de código v1.2.1):
- **CORRIGIDO** `mistral-medium-3`: era `1.50/7.50` (que é o preço do **Medium 3.5**)
  → **`0.40/2.00`** (Medium 3, lançado 05/2025). Adicionada entrada específica
  `mistral-medium-3\.5` `1.50/7.50` (depois da genérica, para vencer no regex).
  [pricepertoken.com/…/mistral-ai-mistral-medium-3, openrouter.ai/mistralai/mistral-medium-3-5]
- **NOVO** `gpt-5.4-nano` `0.20/1.25` (lançado 03/2026; caía em `cost=None`).
  Registrado depois de `gpt-5.4`/`gpt-5.4-mini`. [developers.openai.com/api/docs/models/gpt-5.4-nano, pricepertoken]

Pendências (NÃO alteradas — confirmar na fonte oficial / decisão humana):
- **`gpt-5.2` aposentado (retirement 05/06/2026)** — ainda na tabela em 1.75/14.
  Inócuo manter (modelo não é mais chamável); candidato a remoção. [developers.openai.com/api/docs/deprecations]
- **`gpt-5.6` Sol/Terra/Luna** (5/30, 2.5/15, 1/6): preview restrito (parceiros/US-Gov),
  NÃO GA — não adicionar até GA. [openai.com/index/previewing-gpt-5-6-sol]
- **`ministral-3b`**: tabela em 0.10/0.10; snippet sugere corte para 0.04/0.04 —
  confirmar em mistral.ai/pricing antes de mexer.
- **`magistral`** (reasoning Mistral, ~2/5): provider aceita mas cai em `cost=None`;
  confirmar preço oficial e decidir se adiciona.
- **`mistral-small`**: possível 0.10/0.30 (Small 3.2) vs 0.15/0.6 atual — confirmar.
- **Groq**: deprecação de llama (17/06/2026) ampliada p/ `qwen/qwen3-32b` e
  `llama-4-scout-17b`; shutdown/EOL sem data. `qwen/qwen3.6-27b` (substituto do 70b)
  segue sem preço oficial. [console.groq.com/docs/deprecations]
- **`claude-sonnet-5` = 2/10 é introdutório até 31/08/2026**, depois 3/15 — reverificar em set/2026.
- **`claude-fable-5`/`claude-mythos-5`**: acesso suspenso 12/06/2026; Fable segue na tabela (10/50) se voltar; Mythos não é GA.
- **Tiers de contexto longo** (>200k Gemini 3.1-pro 4/18; >270k GPT-5.5 10/45) seguem não modelados (single-tier subfatura).

## Verificação 2026-07-09 (manutenção diária)

Fontes: aws.amazon.com/nova/pricing, mistral.ai/pricing, pricepertoken.com,
ai.google.dev/gemini-api/docs/pricing, developers.openai.com/api/docs, groq.com/pricing
(HTML oficial ainda com 403 parcial no proxy → confirmado por snippets cruzados +
páginas espelho). Context7: `/anthropics/anthropic-sdk-python`, `/openai/openai-python`,
`/googleapis/python-genai`, `/groq/groq-python`, `/mistralai/client-python` (nomes de
modelo em uso reconfirmados — nenhum inexistente/renomeado).

Mudanças aplicadas (SÓ no `prices.json` da LP; snapshot embutido ressincronizado no
release de código v1.3.0):
- **CORRIGIDO** `nova-premier`: era `2.0/8.0` → **`2.5/12.5`** (Amazon Nova Premier
  $2.50 in / $12.50 out). [aws.amazon.com/nova/pricing, pricepertoken.com/…/amazon-nova-premier-v1]

⚠️ **`mistral-small` NÃO alterado** (armadilha evitada): um relatório de pesquisa
sugeriu baixar para `0.10/0.30`, mas esse é o preço do **Mistral Small 3** antigo
(`mistral-small-2501`). O `mistral-small-latest` atual é o **Small 4**, que custa
`0.15/0.60` — exatamente o valor já na tabela. Mantido. [openrouter.ai/mistralai/
mistral-small-2603, pricepertoken.com/…/mistral-small, mistral.ai/pricing]

Pendência RESOLVIDA (confirmada, sem mudança de valor): `qwen3.6-27b` `0.6/3.0`
reconfirmado na doc oficial Groq (encerra a dúvida antiga do "$0.84").

Pendências (NÃO alteradas — confirmar na fonte oficial / decisão humana):
- **`gpt-5.6` (Sol 5/30 · Terra 2.5/15 · Luna 1/6)** — em rollout escalonado na API
  (GA plena ~14–18/07). Cai em `cost=None` se chamado. Ao adicionar, confirmar os IDs
  exatos e registrar DEPOIS de `gpt-5.5` (senão o pattern genérico `gpt-5` vence).
- **`gpt-5.2`** aposentado — segue na tabela (1.75/14), inócuo; candidato a remoção.
- **`deepseek-v4-pro`/`-flash`**: DeepSeek com 75% off ativo (jul/2026); tabela tem o
  preço de lista. Decidir se modela promo.
- **`minimax-m3`** 0.30/1.20 pode ser promo de lançamento (padrão 0.60/2.40) — confirmar.
- **`kimi-k2`** 1.0/3.0 vs versões atuais 0.95/4.00 — confirmar qual versão refletir.
- **`qwen-max`** output 7.5 parece defasado (Qwen3-Max ~0.78/3.90) — baixa prioridade.
- **`ministral-14b`** 0.2/0.2 — não achei no catálogo oficial Mistral; possível entrada
  espúria, confirmar em docs.mistral.ai/models/overview.
- **`claude-sonnet-5`** 2/10 é introdutório até 31/08/2026 → depois 3/15 (reverificar set/2026).
  → **RESOLVIDO em 2026-08-20 (ver seção abaixo): 2/10 virou PERMANENTE, NÃO reverter para 3/15.**
- **Tiers de contexto longo** seguem não modelados (single-tier subfatura).

## Verificação 2026-08-20 (manutenção diária)

**Dia SEM alteração de valor no `prices.json`** e **SEM mudança de código.** A única
descoberta acionável é documental (esta nota), fechando a pendência do Sonnet 5.

- ⭐ **`claude-sonnet-5` 2/10 é PERMANENTE — pendência ENCERRADA.** A Anthropic
  cancelou (anúncio de 10–11/08/2026) o aumento para 3/15 que estava agendado para
  01/09/2026; o preço introdutório US$2/US$10 virou o preço padrão. **Confirmado na
  fonte oficial** (nota `claude-sonnet-5-introductory-pricing` na página de pricing):
  *"The $2/$10 … pricing for Claude Sonnet 5 … is now the standard price. The
  previously scheduled increase to $3/$15 … on September 1, 2026 will not occur."*
  O catálogo já está em `2.0/10.0` → **nada a editar no `prices.json`**; só NÃO
  propor o aumento em setembro. [platform.claude.com/docs/en/about-claude/pricing]
- **`claude-opus-5`** GA (24/07/2026) a **US$5/US$25** — idêntico ao Opus 4.8 e já
  coberto pelo pattern genérico `claude-opus` (5/25). Nenhuma entrada nova necessária.
  Fable 5 (10/50), Mythos 5 (10/50, limited availability), Haiku 4.5 (1/5), Sonnet 4.6
  (3/15) reconfirmados na página oficial. [platform.claude.com/docs/en/about-claude/pricing]

Preços recentes de OUTROS providers do dia **já estão em PRs de preço pendentes** na
`jangada-lp` (não reproposto): Gemini 3.6/3.7 Flash (#25/#24), Grok 4.6 (#24), corte
GPT-5.6 Luna/Terra (#18), Qwen3.7-Flash (#21)/3.8-Max (#19), Ling 3.0 Flash (#20),
GPT-5.6-Cyber + Muse Glimmer (#23), Gemini 3.5 Flash (#22). GLM-5.2 (1.4/4.4) e a
família Mistral (Small 4 0.15/0.60, Medium 3.5 1.5/7.5, Large 3 0.5/1.5) reconfirmados
e já batem com o catálogo.

Verificação de shape de SDK (Context7) — **tudo atual, nenhuma mudança de código**:
header beta MCP da Anthropic segue `anthropic-beta: mcp-client-2025-11-20`; embedding
Gemini segue `gemini-embedding-001`; shapes de `audio.transcriptions`, `embeddings`/
`embed_content` e `box_2d` `[ymin,xmin,ymax,xmax]` 0–1000 confirmados. Context7:
`/anthropics/anthropic-sdk-python`, `/openai/openai-python`, `/googleapis/python-genai`,
`/groq/groq-python`, `/modelcontextprotocol/python-sdk`.

Pendências (NÃO alteradas — confirmar na fonte oficial / decisão humana):
- **DeepSeek** anunciou "aumento significativo" nos preços de API, **sem data nem
  números** — não alterar até haver valores oficiais datados.
- **`gpt-5.2` aposentado** segue na tabela (1.75/14), inócuo; candidato a remoção.
- **Oportunidades de doc (não urgentes):** `TranscriptionVerbose.usage` (OpenAI) como
  fonte de duração/custo; `defer_loading` nas tool-config options e handshake MCP
  `2025-11-25`; id do embedding multimodal Gemini aparece como `gemini-embedding-2-preview`.
- **Tiers de contexto longo** seguem não modelados (single-tier subfatura).

## Verificação 2026-08-31 (manutenção diária)

Janela verificada 2026-07-27 → 2026-08-31. **Context7 indisponível nesta sessão**
(ferramentas não expostas) → verificação via WebSearch/WebFetch das páginas oficiais
+ espelhos (developers.openai.com, platform.claude.com, deepseek.ai/pricing,
benchlm.ai, openrouter, cloudzero, aipricing.guru). Baseline `prices.json` da LP em
`updated_at 2026-07-27` (o `master` está atrás; o efetivo depende do backlog de PRs
de preço abertos #18–#30).

Mudança aplicada (SÓ no `prices.json` da LP — preço puro, PR na `jangada-lp`):
- **NOVO `gpt-transcribe` `0.0045/min`** (seção `audio`). Novo default de transcrição
  da OpenAI (lançado 2026-08-05, recomendado no lugar do whisper-1). Caía em
  `cost=None` (pattern disjunto de `gpt-4o-transcribe`). `updated_at` → 2026-08-31.
  Validado: `audio_price_for('gpt-transcribe')=0.0045`, `gpt-4o-transcribe` segue
  `0.006` (sem sombreamento). [developers.openai.com/api/docs/models/gpt-transcribe]

Já cobertos por PRs abertos na LP (NÃO reduplicados hoje):
- `gpt-5.6-terra` 2.5/15 → 2/12 e `gpt-5.6-luna` 1/6 → 0.20/1.20 (corte 2026-07-30) → **PR #18**.
- NOVO `grok-4.6` 2/6 e `gemini-3.7-flash` (GA ago/2026) → **PR #24**. (grok-4.6 é
  importante: sem entrada, o genérico `grok-4` 3/15 cobraria errado.)

Pendências RESOLVIDAS (confirmadas na fonte oficial, sem mudança de valor):
- **`claude-sonnet-5` = 2/10 é PERMANENTE.** A Anthropic oficializou que o aumento
  para 3/15 previsto para 01/09/2026 **não vai acontecer** — o introdutório virou
  padrão. Encerra o item "reverificar set/2026". [platform.claude.com/docs/en/about-claude/pricing]
- **`gpt-5.2` NÃO foi aposentado** — segue ativo e listado oficialmente em `1.75/14`
  (= valor da tabela). Manter. [developers.openai.com/api/docs/pricing]

Pendências (NÃO alteradas — confirmar / decisão humana):
- **`gpt-live-transcribe`** (STT realtime, 2026-08-05): tarifação por token de áudio
  ≠ per-minute → fora do catálogo (fica em `cost=None`) até confirmar preço oficial.
- **`gpt-5.6` Sol**: página oficial exibe `4/20` (promo garantida até 21/11/2026);
  lista = `5/30` (valor da tabela). Manter `5/30` e reavaliar após 21/11.
- **`glm-5.3` `1.4/4.4`** (API desde 18/08/2026): preço confirmado, mas
  disponibilidade limitada (não claramente GA público) — adicionar quando virar GA.
  Colide com o genérico `glm-5` se entrar. [venturebeat, openrouter/z-ai]
- **`qwen-max`** output 7.5 defasado (Qwen3-Max ~0.78/3.90); **Nemotron 3.5 Lightning**
  ~0.05/0.20 fora da tabela; **tiers de contexto longo** seguem não modelados.

## Verificação 2026-09-30 (manutenção diária)

Janela 2026-09-28 → 2026-09-30 (baseline: LP master em `updated_at 2026-09-23`; PR
de preço #43 — qwen3.8-omni-flash/deepseek-v4.1-flash — segue **aberto**, não
mergeado). **Context7 indisponível** nesta sessão (aparece `connected`+`enabledInChat`
no `ListConnectors`, mas as tools `mcp__Context7__*` não são expostas pelo ToolSearch
— mesmo cenário das rodadas 08-31 → 09-29). Fallback: introspecção dos SDKs latest na
venv + suíte de testes + WebFetch das páginas oficiais.

⭐ **Achado do dia = mudança de CÓDIGO, NÃO de preço (v1.9.3).** O **Claude Sonnet 5.5**
(`claude-sonnet-5-5`, GA 2026-09-28) herda o breaking change do Opus 5.5: **forced tool
use dá 400**. O regex `_NO_FORCED_TOOLS` não o cobria → `parse()`/`aparse()` estourava.
Corrigido em `providers/anthropic.py` (auto+strict no `parse`; `UnsupportedError` no
`complete` forçado). Ver `structured-output.md` e o CHANGELOG.

**Preço do Sonnet 5.5: NADA a editar.** Custa **$2/$10** (idêntico ao Sonnet 5) e já é
coberto pelo genérico `claude-sonnet-5`. O cache também sai **correto sem entrada
explícita**: read $0.20 = 10% do input e 5m write $2.50 = 1.25× saem do multiplicador
de família `claude` (`_CACHE_MULT` = 0.1×/1.25×). Diferente do Opus 5.5 (cache read 5%
→ precisou de `cache_read` explícito) e Fable/Mythos 5.1 (2.5%). Validado:
`compute_cost("claude-sonnet-5-5", 1M in/1M out)=12.0`; cache-read 1M=`0.2`;
cache-write 1M=`2.5`. Fonte oficial: platform.claude.com/docs/en/models/sonnet-5-5/overview
(+ .../whats-new-sonnet-5-5). Snapshot embutido `jangada_ai/prices.json` já idêntico ao
canônico da LP (09-23) → `cp` seria no-op; não tocado.

Demais providers na janela (WebSearch): nenhum lançamento novo de preço 09-28→09-30
além do já coberto (GPT-6 Sol/Luna, Opus 5.5, Gemini 3.8 Flash, Grok 4.7 — todos já no
catálogo; qwen3.8-omni-flash/deepseek-v4.1-flash no PR #43 aberto).

Pendência levantada (NÃO aplicada — decisão humana): a doc do Sonnet 5.5 confirma que
`temperature`/`top_p`/`top_k` não-default retornam **400**. Isso vale para toda a
família Claude 5.x (Opus 5/5.5, Sonnet 5/5.5, Fable), não só o Sonnet 5.5, e a lib não
dropa esses params por perfil (só envia se o usuário setar). Escopo maior que este fix
→ deixado como pendência (igual à v1.9.2, que também não tratou).

## Verificação 2026-09-23 (manutenção diária)

Janela desde a última rodada de preço (LP em `updated_at 2026-09-18`). **Context7
indisponível** nesta sessão (ferramentas não expostas) → shapes verificados por
introspecção do SDK instalado (`anthropic 1.8.0` na venv) + WebFetch das páginas
oficiais. Fontes oficiais confirmadas: platform.claude.com/docs/en/about-claude/pricing
e .../models/opus-5-5/overview; developers.openai.com/api/docs/pricing.

Mudanças aplicadas (`prices.json` da LP; snapshot embutido ressincronizado no
release de código **v1.9.2** — houve mudança de CÓDIGO, ver abaixo):
- **NOVO `claude-opus-5-5` `4.0/20.0`** (GA 2026-09-22). O genérico `claude-opus`
  cobrava `5/25` — sobrecobrança de 25%/25%. Registrado DEPOIS do genérico
  (`claude-opus-5[.-]5`, vence no regex). Opus 5 e Opus 4.8 seguem `5/25` (genérico).
  [platform.claude.com/docs/en/models/opus-5-5/overview]
- **NOVO `gpt-6-sol` `2.0/10.0`** e **`gpt-6-luna` `0.1/0.5`** (2026-09-22, corte
  de 50% vs gpt-5.6 Sol/Luna). Caíam em `cost=None` (pattern disjunto). `gpt-6-astra`
  `10/50` já estava no catálogo. [developers.openai.com/api/docs/pricing]

⚠️ **Mudança de CÓDIGO junto (não é só preço)**: o Opus 5.5 / Fable 5.1 trazem um
breaking change — **forced tool use dá 400**. Isso quebrava `parse()` da Anthropic
(que força a tool `extract`). Corrigido em `providers/anthropic.py` (auto + strict
tool use nesses modelos) — ver `maintenance/structured-output.md`. Por isso a lib
teve release (v1.9.2) e o snapshot embutido `jangada_ai/prices.json` foi
ressincronizado do canônico da LP.

Pendências (NÃO alteradas — confirmar na fonte / decisão humana):
- **Bedrock Opus 5.5** (`anthropic.claude-opus-5-5`): `parse` também força a tool;
  suporte a strict na Converse API não confirmado → validar ao vivo antes de
  espelhar o fix (ver structured-output.md).
- **`gpt-6-sol`/`-luna`**: alguns espelhos chamam de "promocional vs gpt-5.6"; a
  página oficial da OpenAI lista os valores diretamente ($2/$10 e $0.10/$0.50) —
  registrados como preço vigente. Reavaliar se surgir data de expiração.
- Tiers de contexto longo seguem não modelados (single-tier subfatura).

## Verificação 2026-09-27 (manutenção diária)

Janela desde a última rodada de preço (LP em `updated_at 2026-09-23`; sem PRs de preço
abertos — backlog #18–#42 já mergeado). **Context7 indisponível** nesta sessão (tools
`mcp__context7__*` não expostas, confirmado por ToolSearch) → shapes verificados por
WebSearch/WebFetch das páginas/docs oficiais (regra de fallback do CLAUDE.md).

Mudança aplicada (SÓ no `prices.json` da LP — preço puro, PR na `jangada-lp`):
- **NOVO `qwen3\.8-omni-flash` `0.15/0.47`** (seção `token`). Modelo omnimodal da
  Alibaba, lançado 2026-09-19. Caía em `cost=None`: `qwen3\.8-flash` não casa
  `qwen3.8-omni-flash` (o `omni-` quebra o substring) e não há genérico `qwen`.
  Preço de texto/internacional = tier `qwen3.8-flash` (single-tier). Entrada
  independente (sem conflito de ordenação). `updated_at` → 2026-09-27.
  [openrouter.ai/qwen/qwen3.8-omni-flash, the-decoder.com, models.dev]

Reconfirmados NA JANELA — já cobertos, nada a fazer: Grok 4.7 (2/6, cache 0.5, >200k
4/12); Opus 5.5 (4/20) [já aplicado 09-23]; GPT-6 Sol/Luna (2/10, 0.1/0.5) [09-23];
Kimi K3 (3/15) e K2.6/K2.7 (casam pelo genérico `kimi-k2`).

Pendências (NÃO alteradas — sem preço oficial confirmado / decisão humana):
- **MiMo-V2.6-Pro/-Flash (Xiaomi)** (open-source, 2026-09-21): só preço de agregadores
  (~0.43/0.87 e ~0.14/0.28), sem rate card oficial Xiaomi; a lib não registra provider
  Xiaomi (só via endpoint OpenAI-compat). Não adicionado.
- **Gemini 3.8 Flash Cyber**: sem price sheet público (acesso restrito). O
  `gemini-3.8-flash` normal (0.75/3.75) já está no catálogo.
- Tiers de contexto longo seguem não modelados (single-tier subfatura).

Achados de DOC (não-preço; PR de docs-only na `jangada`, sem bump de versão):
- Lista Groq json_schema desatualizada (llama-4-scout saiu; qwen3.8-27b entrou;
  safeguard-20b só best-effort) — corrigido em `maintenance/CLAUDE.md`; root `CLAUDE.md`
  e docstring do `openai_compat.py` ficam como pendência (código/governante).
- Drift guia↔código em `maintenance/observability.md` (feedback, fila, error obs) e
  `maintenance/agents.md` (card usa `tags`, não `parameters`) — corrigidos.

## Verificação 2026-11-13 (manutenção diária)

Janela desde a última rodada de preço no `master` da LP (`updated_at 2026-10-25`,
Kimi K3.1 Pro #49). **Context7 indisponível** nesta sessão (conector aparece
`connected` no `ListConnectors` mas `enabledInChat: false`; as tools
`resolve-library-id`/`query-docs` não se materializam no ToolSearch — mesmo cenário
das rodadas anteriores) → shapes verificados por **introspecção dos SDKs latest
instalados** (anthropic **2.8.0**, openai **3.50.0**, google-genai **3.3.0**, groq 1.7.0,
mistralai 3.7.0, ollama 0.6.3, boto3 1.44.2, mcp 2.3.0; suíte completa + `test_sdk_contracts`
passam — **os bumps de major anthropic 1.x→2.x e google-genai 2.x→3.x NÃO quebraram
contrato**) + **WebFetch das páginas oficiais** (Anthropic, OpenAI, Google).

⭐ **O achado acionável do dia é de CÓDIGO (v1.14.3), não de preço.** Fable 5.2 e
Mythos 5.2 (GA 2026-11-09) herdam o breaking change da família Claude 5.x (forced tool
use → 400) → `parse()` da Anthropic quebrava. Corrigido em `providers/anthropic.py`
(`_NO_FORCED_TOOLS` ampliado p/ `fable-5[.-][12]`/`mythos-5[.-][12]`). Ver
`maintenance/structured-output.md`. O snapshot embutido **NÃO** foi ressincronizado
(fica no canônico `master` da LP, `updated_at 2026-10-25`) — ver abaixo.

⚠️ **BACKLOG de preço na `jangada-lp` (6 PRs abertos, NÃO mergeados).** O `master` da
LP está em `updated_at 2026-10-25`; os preços novos da janela já estão em PRs abertos
que o dono ainda não mergeou. **Nada reduplicado** (regra do task). Os PRs cobrem:
- **#53** Claude Fable/Mythos 5.2 `$8/$40` cache `$0.20` (confirmei na fonte oficial Anthropic — correto)
- **#55** Gemini 4 Carbon `$2/$10` cache `$0.10` (confirmei oficial Google — correto)
- **#52** GPT-6 Cyber `$20/$100` + gpt-5.5-cyber (confirmei oficial OpenAI o 6-cyber)
- **#50** GPT-6.1 Terra `$1/$5` cache `$0.05` (confirmei oficial OpenAI — correto)
- **#54** Meta Muse Ember (0.10/0.50, >200k 0.30/1.50) — sem rate card oficial que eu
  conseguisse confirmar; aceito o valor do PR, mas marco como **confirmar na fonte Meta**
- **#51** Mistral Large 4 `$0.70/$2.10` cache `$0.07` — página oficial da Mistral não
  lista explícito; **confirmar em docs.mistral.ai** antes do merge

Única mudança de preço NOVA (sem PR cobrindo) aplicada hoje — **PR próprio na LP**:
- **NOVO `gemini-4-hydrogen` `$1.50/$7.50` (cache `$0.075`)**. GA 2026-11-12 (sem aumento
  listado). Caía em `cost=None` (só havia `gemini-4-argon`/`-carbon`). Validado: resolve
  p/ a regra nova, `compute_cost(1M+1M)=9.0`, cache_read 1M=`0.075`; sem aviso de inversão.
  [aistudio.google.com/docs/pricing]

Pendências (NÃO aplicadas — confirmar / decisão humana):
- **Mergear o backlog #50–#55 da LP** (e confirmar #51 Mistral e #54 Muse Ember na fonte
  oficial antes). Enquanto não mergear, esses modelos ficam em `cost=None`/genérico em
  produção (o auto-refresh só serve o que está no `master` da LP).
- **Gemini 4 Argon/Carbon dobram p/ $4/$20 em 01/12/2026** — reavaliar na virada.
- **Gemini 2.5 Pro / 2.5 Flash depreciados (02/11, shutdown 01/12)** — inócuo manter.
- **GPT-5.6 Sol**: promo $4/$20 estendida até 30/11 (lista $5/$30); catálogo em 4/20.
- Tiers de contexto longo seguem não modelados (single-tier subfatura).

## Verificação 2026-10-15 (manutenção diária)

Janela desde a última rodada de preço aplicada no `master` da LP (`updated_at
2026-09-23`). **Context7 indisponível** nesta sessão (conector aparece
`connected`/`enabled` mas os tools `resolve-library-id`/`query-docs` não se
materializam — padrão das rodadas anteriores) → shapes verificados por
**introspecção dos SDKs latest instalados** (anthropic 1.14.0, openai 3.31.0,
google-genai 2.31.0, groq 1.7.0, mcp 2.3.0, mistralai 3.2.0, ollama 0.6.3,
boto3 1.43.114; suíte completa + `test_sdk_contracts.py` passam) + **WebFetch das
páginas oficiais Google**.

Mudança aplicada (`prices.json` da LP **e** snapshot embutido — houve release de
**CÓDIGO** junto, v1.9.4, ver `maintenance/profiles.md`):
- **NOVO `gemini-4-argon` `$2/$10` (cache_read `$0.10`)**. GA em 2026-10-13; preço
  introdutório vigente **até 30/11/2026**. Sem entrada, caía em `cost=None` (não há
  pattern `gemini-4` no catálogo; nenhum outro pattern casa `gemini-4-argon`, então
  sem sombreamento). Validado: `compute_cost('gemini-4-argon', 1M/1M)=12.0`,
  all-cache-read=`0.10`; `gemini-3-pro`/`gemini-2.5-pro`/`gemini-3.8-flash`
  inalterados; `load_prices` sem aviso de inversão. [ai.google.dev/gemini-api/docs/pricing]

⚠️ **Mudança de CÓDIGO junto (v1.9.4, não é só preço):** o `gemini-4-argon` herda o
contrato de thinking do 3.x (`thinking_level`; `thinking_budget` → 400; sampling
ignorado), mas o profile casava só `gemini-3` → `thinking_budget` vazava cru. A regex
foi ampliada para `gemini-(?:[3-9]|[1-9]\d)`. Por isso houve release da lib e o
snapshot embutido foi ressincronizado do canônico da LP. Ver `maintenance/profiles.md`.

Pendências (NÃO alteradas — confirmar na fonte / decisão humana):
- **`gemini-4-argon` DOBRA para `$4/$20` (cache `$0.20`) em 01/12/2026** — reavaliar
  na virada (hoje registrado o introdutório vigente, como sonnet-5/gpt-6-sol).
- **Numeração de release**: a v1.9.3 está reservada pelo PR aberto #87 (Sonnet 5.5
  forced tool use); por isso este release é **1.9.4**. Reconciliar na ordem de merge.
- Backlog de PRs de preço abertos na LP (#43 gpt-rosalind/gpt-6.1-sol/qwen3.8-omni/
  deepseek-v4.1-flash, #44 Haiku 5.5, #45 Mistral Large 4) **não** reduplicado aqui.
- Tiers de contexto longo seguem não modelados (single-tier subfatura).

## Verificação 2026-12-22 (manutenção diária)

Janela desde a última rodada de preço no `master` da LP (`updated_at 2026-12-21`,
Gemini Helium + Amazon Ergo #73). **Sem PRs de preço abertos** na `jangada-lp`
(backlog todo mergeado). **Context7 indisponível** nesta sessão (conector
`connected` mas `enabledInChat: false` no `ListConnectors`; tools
`resolve-library-id`/`query-docs` não expostas) → shapes verificados por
**introspecção dos SDKs latest** (anthropic 2.24.0, openai 3.74.1, google-genai
3.12.0, groq 1.7.0, mistralai 3.13.0, ollama 0.6.5, boto3 1.45.6, mcp 2.4.0; suíte
1332 + 11 contratos verdes — majors novos sem quebra) + **WebFetch das páginas
oficiais** (Anthropic pricing + what's-new).

⭐ **O achado do dia é CÓDIGO + preço acoplados (v1.31.1).** Opus 5.6 e Sonnet 5.6
(GA dez/2026, os modelos que servem esta sessão) herdam o break de forced tool use
da família 5.x → `parse()` da Anthropic quebrava. Corrigido (`_NO_FORCED_TOOLS` +=
`opus-5[.-][56]`/`sonnet-5[.-][56]`) — ver `maintenance/structured-output.md`.

Mudança de preço aplicada (`prices.json` da LP + snapshot embutido ressincronizado,
houve release de código):
- **NOVO `claude-opus-5[.-]6` `4.0/20.0` (cache_read 0.2, cache_write 5.0)**. Caía
  no genérico `claude-opus` = `5/25` → **sobrecobrança de 25%** em input+output e
  cache read 2.5× (0.5 vs 0.2). Espelha a entrada do Opus 5.5. Validado:
  `compute_cost(1M+1M)=24.0`, cache_read 1M=`0.2`, cache_write 1M=`5.0`; sem aviso
  de inversão. [platform.claude.com/docs/en/about-claude/pricing]
- **NOVO `claude-sonnet-5[.-]6` `2.0/10.0` (cache_read 0.1)**. Base já correta pelo
  genérico `claude-sonnet-5` (2/10), MAS o cache read caía no multiplicador de
  família (0.1× = $0.20) em vez do 0.05× oficial ($0.10) → cache read 2×. Espelha a
  entrada do Sonnet 5.5. Validado: `compute_cost(1M+1M)=12.0`, cache_read 1M=`0.1`,
  cache_write 1M=`2.5`. [platform.claude.com/docs/en/about-claude/pricing]

Reconfirmados oficiais sem mudança: Opus 5.5 (4/20), Sonnet 5.5 (2/10), Opus 5/4.8
(5/25), Fable/Mythos 5.2 (8/40), Haiku 5.5 (0.10/0.50, tier >100k 0.50/2.50), Haiku
4.5 (1/5). Gemini Helium (1.5/7.5) e Amazon Ergo (1/3) já no catálogo (#73, 12-21).

Pendências (NÃO aplicadas — sem preço oficial confirmado / decisão humana):
- **`gpt-6.3`, `gemini-4-krypton`, `gpt-live-1.2`**: sem preço oficial datado (fonte
  de 09/12 confirma "sem preço oficial"); caem em `cost=None` sem sombreamento. Não
  adicionados.
- **Família Claude 5.x e sampling não-default** (temperature/top_p/top_k → 400): a
  lib não dropa por perfil (só envia se o usuário setar) — pendência antiga, escopo
  maior, não tratada hoje.
- **Pendência Bedrock** do forced tool use agora inclui `anthropic.claude-opus-5-6`/
  `-sonnet-5-6` (validar strict na Converse ao vivo antes de espelhar o fix).
- Tiers de contexto longo seguem não modelados (single-tier subfatura).

---
_Última verificação: 2026-12-22 (manutenção diária; **Context7 indisponível**
(`enabledInChat: false`) → introspecção dos SDKs latest (anthropic 2.24.0, openai
3.74.1, google-genai 3.12.0, mcp 2.4.0) + WebFetch Anthropic. Release de CÓDIGO
v1.31.1: `parse()`/`aparse()` da Anthropic quebrava em Opus 5.6 e Sonnet 5.6 (forced
tool use → 400) → `_NO_FORCED_TOOLS` ampliado. **Preço (LP + snapshot):** NOVO
`claude-opus-5[.-]6` 4/20 (corrige +25% do genérico) e `claude-sonnet-5[.-]6` cache
read 0.1 (corrige cache 2×). Verificação anterior abaixo._

_Última verificação: 2026-11-13 (manutenção diária; **Context7 indisponível**
(`enabledInChat: false`) → introspecção dos SDKs latest (anthropic 2.8.0, google-genai
3.3.0 — majors novos, sem quebra de contrato) + WebFetch Anthropic/OpenAI/Google).
Release de CÓDIGO v1.14.3: `parse()` da Anthropic quebrava em Fable/Mythos 5.2 (forced
tool use → 400) → `_NO_FORCED_TOOLS` ampliado. **Preço:** descoberto backlog de 6 PRs de
preço abertos na LP (#50–#55, não mergeados) cobrindo Fable/Mythos 5.2, Gemini 4 Carbon,
GPT-6.1 Terra, GPT-6 Cyber, Muse Ember e Mistral Large 4 — **nada reduplicado**; só o
`gemini-4-hydrogen` ($1.5/$7.5) ficou sem PR → PR próprio na LP. Snapshot embutido
intocado (fica no canônico `master` 2026-10-25). Verificação anterior abaixo._

_Última verificação: 2026-10-15 (manutenção diária; **Context7 indisponível** →
introspecção dos SDKs latest + WebFetch Google). Aplicado no `prices.json` da LP +
snapshot embutido (release de código v1.9.4): NOVO `gemini-4-argon` $2/$10 (cache
$0.10), GA 2026-10-13. Mudança de código junto: profile de thinking do Gemini
ampliado p/ incluir o 4 Argon (`thinking_budget` dava 400). Verificação anterior abaixo._

_Última verificação: 2026-09-30 (WebFetch páginas oficiais + introspecção dos SDKs
latest + suíte de testes; **Context7 indisponível**). SEM mudança de preço (Sonnet 5.5
= 2/10 já coberto pelo genérico `claude-sonnet-5`; cache correto via `_CACHE_MULT`).
Mudança de CÓDIGO (v1.9.3): fix do forced-tool-use do **Sonnet 5.5** no `parse` da
Anthropic (regex `_NO_FORCED_TOOLS` += `sonnet-5[.-]5`). Snapshot embutido já em
sincronia com a LP (09-23) → não tocado. Verificação anterior abaixo._

_Última verificação: 2026-09-27 (WebSearch/WebFetch páginas oficiais; **Context7
indisponível**). Aplicado no `prices.json` da LP: NOVO `qwen3\.8-omni-flash` 0.15/0.47
(única mudança de preço nova na janela). Sem mudança de código na lib. Correções de
guias internos (`maintenance/*.md`) em PR de docs-only na `jangada`. Verificação
anterior abaixo._

_Última verificação: 2026-09-23 (WebFetch páginas oficiais + introspecção do SDK
`anthropic 1.8.0`; **Context7 indisponível**). Aplicado no `prices.json` da LP:
`claude-opus-5-5` 4/20, `gpt-6-sol` 2/10, `gpt-6-luna` 0.1/0.5. Mudança de código
junto (v1.9.2): fix do forced-tool-use do Opus 5.5/Fable 5.1 no `parse` da Anthropic
→ snapshot embutido ressincronizado. Verificação anterior abaixo._

_Última verificação: 2026-08-31 (WebSearch/WebFetch; **Context7 indisponível** —
reconfirmar shapes de SDK na próxima rodada). Aplicada no `prices.json` da LP:
NOVO `gpt-transcribe` 0.0045/min (única mudança de preço nova; demais mudanças de
agosto já cobertas pelos PRs #18/#24 abertos). Pendências resolvidas: sonnet-5 2/10
permanente; gpt-5.2 ativo. Verificação anterior abaixo._

_Última verificação: 2026-08-20 (busca web + Context7). NENHUMA alteração no `prices.json`
(preços existentes reconfirmados; recentes de terceiros já em PRs pendentes #18–25) e
NENHUMA mudança de código (shapes de SDK todos atuais). Único item aplicado: esta nota,
encerrando a pendência do Sonnet 5 (2/10 permanente — NÃO reverter para 3/15). Reverifique
modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._

_Verificação anterior: 2026-07-09 (busca web + Context7). Aplicada no `prices.json`
da LP: `nova-premier` 2.5/12.5 (única correção). `mistral-small` mantido em 0.15/0.60
(latest = Small 4; NÃO baixar para 0.10/0.30 = Small 3 antigo). Snapshot embutido
ressincronizado no release de código v1.3.0. Preços existentes reconfirmados sem
outras mudanças. Reverifique modelos, preços, endpoints, headers e versões de SDK na
próxima manutenção — ver CLAUDE.md._

_Arquitetura de refresh remoto (`refresh_prices`/`prices.json` em `lp/public`)
introduzida em jun/2026: preço puro agora atualiza o `prices.json` da LP, não a
versão da lib. Ver seção "ARQUITETURA" no topo._
