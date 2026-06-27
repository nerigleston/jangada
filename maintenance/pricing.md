# Pricing — o que checar (A MAIS VOLÁTIL)

**Código:** `jangada_ai/pricing.py`
**Natureza:** preços aproximados — **muda com frequência**. Dois regimes:
**tokens** (`_PRICES`, USD/1M) e **áudio por minuto** (`_AUDIO_PRICES`, USD/min).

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
- `compute_cost()` é chamado após cada sucesso e seta `Completion.cost`. Se o
  modelo não está na tabela, o custo fica `None` (honesto) — não invente preço.
- **Embeddings** já estão na tabela (só input, output=0).
- Conferir modelos novos sem entrada e **preços que mudaram** (ex.: Claude Opus
  caiu de 15/75 para 5/25 no 4.8).

## Regra

Sempre deixar claro no doc/README que **é estimativa, não billing**.

---
_Última verificação: jun/2026 (busca web/context7). Preços de áudio (transcrição
por minuto) confirmados via web jun/2026: OpenAI $0.006/$0.003/min, Groq
$0.111/$0.04/h. Reverifique modelos, preços, endpoints, headers e versões de SDK
na próxima manutenção — ver CLAUDE.md._
