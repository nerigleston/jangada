# Mistral — o que checar

**Código:** `jangada_ai/providers/mistral.py`, `registry.py`
**Depende de:** SDK `mistralai` (extra `jangada-ai[mistral]`, `mistralai>=1.0`)

Provider próprio (NÃO é OpenAI-compat): usa o SDK oficial `mistralai`. A Mistral
TAMBÉM oferece um endpoint OpenAI-compatible (`https://api.mistral.ai/v1`), mas
aqui optamos pelo SDK nativo. Fonte: docs.mistral.ai (migration guide).

## Pesquisar periodicamente

- [ ] **Nomes de modelo atuais** e deprecations: https://docs.mistral.ai/models/overview
  e o guia de seleção https://docs.mistral.ai/models/model-selection-guide
  - Atuais (jun/2026): `mistral-large-latest` (Large 3), `mistral-medium-latest`
    (Medium 3.5, multimodal/agentic), `mistral-small-latest` (Small 4, híbrido),
    `ministral-8b-latest`/`ministral-3b-latest`, `codestral-latest`, `mistral-embed`.
  - Especialistas fora do provider de chat: `mistral-ocr-latest` (OCR), Voxtral
    (TTS/transcrição), Moderation.
- [ ] **Preços** (USD/1M tokens) — https://mistral.ai/pricing. Verificados jun/2026:
  Large 3 $0.5/$1.5 · Medium 3.5 $1.5/$7.5 · Small 4 $0.15/$0.6 · Ministral 8B
  $0.15/$0.15 · Ministral 3B $0.1/$0.1 · Codestral $0.3/$0.9 · mistral-embed $0.1
  (input only). ⚠️ Preço mora no `lp/public/prices.json` (ver `pricing.md`); o
  snapshot embutido `jangada_ai/prices.json` foi atualizado junto.
- [ ] **Versão/import do SDK**: a v2 (`mistralai>=2`) mudou o import para
  `from mistralai.client import Mistral` (a v1 e o re-export usam
  `from mistralai import Mistral`). `_mistral_class()` tenta os dois.
  Confirmar em https://github.com/mistralai/client-python/releases.

## Pontos sensíveis / gotchas

- **Cliente único sync+async**: o `Mistral` expõe `chat.complete`/`complete_async`,
  `chat.stream`/`stream_async`, `chat.parse`/`parse_async`, `embeddings.create`/
  `create_async`. `aclient` reusa a mesma instância (como o Gemini com `client.aio`).
- **Params**: Mistral usa `random_seed` (não `seed`) e NÃO tem `top_k`. `_translate`
  mapeia `seed`→`random_seed` e descarta `top_k`. `max_tokens` é nativo.
- **Structured output**: helper nativo `chat.parse(response_format=Modelo)` →
  `resp.choices[0].message.parsed` (aceita Pydantic direto, igual ao `.parse` da OpenAI).
- **Streaming**: eventos têm o conteúdo em `event.data.choices[0].delta.content`
  (note o `.data`, diferente do `chat.completions` da OpenAI).
- **Vision (Pixtral/medium/large)**: chunk `{"type":"image_url","image_url":"<data uri>"}`
  (string, não objeto). Reconfirmar o shape se mudar de SDK major.
- **Tools**: formato OpenAI (`tool_calls` com `function.arguments` em JSON-string;
  `tool_choice` aceita `auto`/`none`/`any`/`required` ou objeto de função forçada).
- **OCR / Document AI** (`ocr`/`aocr`): `client.ocr.process`/`process_async` com
  `mistral-ocr-latest`. `document` aceita `document_url` (URL ou data URI de PDF),
  `image_url` (imagem) ou `{type:"file", file_id}`. Resposta: `pages[]` com
  `markdown`/`images`(bbox: `top_left_x`...`bottom_right_y` + `image_base64` se
  `include_image_base64=True`)/`dimensions`/`tables`. Preço: **$4/1000 páginas**
  ($5 com annotations) — cobrança por PÁGINA, NÃO por token; por isso o custo de
  OCR **não** entra no `compute_cost` (que é token/áudio). `OCRResult.usage` traz
  só a contagem de páginas. Model card: docs.mistral.ai/models/model-cards/ocr-4-0.
- **Transcrição (Voxtral)** (`transcribe`/`atranscribe`):
  `client.audio.transcriptions.complete`/`complete_async`, modelo
  `voxtral-mini-latest`. `file={"file_name","content"}`; param `language` melhora
  acurácia. Resposta tem `.text` (e `.segments` com timestamps/diarização).
- **MCP**: o provider levanta `UnsupportedError` para `mcp_servers` (MCP server-side
  por URL). A Mistral tem conectores nativos (`beta.connectors`), não integrados aqui.
- **Fora de escopo** (decisão de projeto): FIM/Codestral completion, moderation,
  TTS, Files/Batch/Fine-tuning, Agents/Conversations API. Acesso via client nativo
  (`prov.client`). Reavaliar se virar pedido recorrente.

## Como validar

- `tests/test_mistral.py` (cliente nativo falso) cobre complete/parse/stream/tools/
  embeddings/MCP/erros, sync e async. Sem rede.

---
_Última verificação: jun/2026 (context7 /mistralai/client-python + docs.mistral.ai + mistral.ai/pricing). Reverifique modelos, preços e import do SDK na próxima manutenção._
