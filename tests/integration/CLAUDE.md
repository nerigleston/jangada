# Testes de integração (APIs reais)

Diferente do resto de `tests/` (que usa fakes/mocks), estes testes **batem nas
APIs reais** dos providers e num **servidor MCP real**. Servem para validar que o
beta (MCP, Responses API, áudio, etc.) funciona de verdade, não só contra mock.

> 💸 **Custo:** cada run gasta tokens/cota real. São testes curtos e baratos, mas
> não são gratuitos. Rode quando quiser confirmar, não a cada commit.

## Como rodar

Ficam **fora do run padrão** (`addopts = -m 'not integration'`). Para rodá-los,
use `-m integration` e passe as credenciais como variáveis de ambiente — **tudo
via CLI**, nada fica no repo:

```bash
# só OpenAI
OPENAI_API_KEY=sk-... .venv/bin/python -m pytest -m integration tests/integration -q

# vários providers de uma vez
OPENAI_API_KEY=sk-... ANTHROPIC_API_KEY=sk-ant-... GROQ_API_KEY=gsk_... \
GEMINI_API_KEY=AIza... .venv/bin/python -m pytest -m integration tests/integration -q

# um arquivo / um provider só
OPENAI_API_KEY=sk-... .venv/bin/python -m pytest -m integration \
  tests/integration/test_live_text.py -q -k openai
```

**Sem a chave de um provider, os testes dele são PULADOS (skip)** — nunca falham
por falta de credencial. Então é seguro rodar com só as chaves que você tem.

## Variáveis de ambiente

### Chaves (cada uma habilita um provider)
| Env | Provider |
|---|---|
| `OPENAI_API_KEY` | OpenAI |
| `ANTHROPIC_API_KEY` | Anthropic |
| `GROQ_API_KEY` | Groq |
| `GEMINI_API_KEY` (ou `GOOGLE_API_KEY`) | Gemini |
| `MISTRAL_API_KEY` | Mistral |

### Modelos (opcionais — têm default)
| Env | Default | Usado em |
|---|---|---|
| `OPENAI_MODEL` / `ANTHROPIC_MODEL` / `GROQ_MODEL` / `GEMINI_MODEL` / `MISTRAL_MODEL` | gpt-4o-mini / claude-haiku-4-5-20251001 / llama-3.3-70b-versatile / gemini-2.5-flash / mistral-small-latest | texto, tools, vision |
| `OPENAI_EMBED_MODEL` / `GEMINI_EMBED_MODEL` / `MISTRAL_EMBED_MODEL` | text-embedding-3-small / text-embedding-004 / mistral-embed | embeddings |
| `OPENAI_STT_MODEL` / `GROQ_STT_MODEL` / `GEMINI_STT_MODEL` / `MISTRAL_STT_MODEL` | gpt-4o-transcribe / whisper-large-v3-turbo / gemini-2.5-flash / voxtral-mini-latest | transcrição |
| `MISTRAL_OCR_MODEL` | mistral-ocr-latest | OCR / Document AI |

### Arquivos / recursos (habilitam testes específicos)
| Env | Habilita |
|---|---|
| `LIVE_AUDIO_FILE=/caminho/audio.mp3` | `test_live_capabilities.py::test_transcribe` |
| `LIVE_IMAGE_FILE=/caminho/img.png` | `test_live_capabilities.py::test_vision` |
| `LIVE_OCR_FILE=/caminho/doc.pdf` (ou `LIVE_OCR_URL=...`) | `test_live_mistral.py` (OCR; default usa um PDF público de 1 página) |
| `LIVE_MCP_URL=https://seu-mcp/sse` (+ `LIVE_MCP_TOKEN`) | `test_live_mcp.py::test_mcp_remoto_serverside` |
| `JANGADA_OBSERVABILITY_API_KEY=lobs_...` (chave do projeto) | `test_live_observability.py` (ingest real no backend). Endpoint via `JANGADA_OBSERVABILITY_ENDPOINT`, default `https://api.jangada.dev.br` |
| `COHERE_API_KEY` / `VOYAGE_API_KEY` | reranking real em `test_live_rag_advanced.py` (sem a chave, esses 2 casos pulam) |

## O que cada arquivo cobre

- **`test_live_text.py`** — `complete`, `parse` (structured), `stream`,
  `acomplete`, template `{{ }}` e custo/usage. Nos 4 providers.
- **`test_live_tools.py`** — function calling round-trip (modelo pede a tool →
  executamos → reenviamos → resposta final com o resultado).
- **`test_live_capabilities.py`** — embeddings (OpenAI/Gemini/Mistral), transcrição
  e vision (estes dois só com `LIVE_AUDIO_FILE` / `LIVE_IMAGE_FILE`).
- **`test_live_mistral.py`** — OCR / Document AI real (Mistral): `ocr()`/`aocr()`
  num PDF (markdown por página, índices, `include_images`). Default usa um PDF
  público de 1 página; sobrescreva com `LIVE_OCR_FILE`/`LIVE_OCR_URL`.
- **`test_live_agents.py`** — `Agent` real: tool async no `arun`, `history`
  multi-turno, `astream` e servidor A2A (`A2AHandler`/`build_a2a_app`).
- **`test_live_cache.py`** — `SemanticCache` com embeddings reais: paráfrase
  acerta, pergunta distinta não, escopo respeitado (threshold calibrado por modelo).
- **`test_live_rag_advanced.py`** — RAG avançado real (OpenAI embed/chat):
  semantic chunking, reranking (`Reranker.fn` sempre; Cohere/Voyage com chave),
  `strategy="multi_query"|"parent_document"`, `compress=True` e indexação
  incremental (`sync_texts`).
- **`test_live_observability.py`** — observabilidade ponta a ponta: chamada real
  de LLM → `_build_observation` → `POST /v1/ingest` no backend implantado.
  Cobre `status` OK e **INCOMPLETE** (resposta truncada, `finishReason "length"`)
  e a rejeição de chave de projeto inválida (401/403). Precisa de
  `JANGADA_OBSERVABILITY_API_KEY`.
- **`test_live_mcp.py`** — MCP de verdade:
  - **client-side** com o servidor oficial `@modelcontextprotocol/server-everything`
    via **stdio** (precisa de **Node/`npx`** no PATH; o `npx -y` baixa na hora):
    tools, resources, prompts e o loop `run_agent` com um LLM real.
  - **remoto server-side** (Anthropic/OpenAI/Groq) contra `LIVE_MCP_URL`.

### Pré-requisitos extras
- **MCP**: `pip install "jangada-ai[mcp]"` + **Node/npx** (para o server-everything).
- **embeddings/áudio/vision**: o SDK do provider (`pip install "jangada-ai[openai]"` etc.).
  Sem o SDK, o teste é pulado com instrução.

## Convenções (ao adicionar testes aqui)

- Marque o módulo com `pytestmark = pytest.mark.integration`.
- Pegue o LLM por `live_llm` / `live_stt` / `live_embedder` de `_live.py` (eles
  cuidam do skip por falta de chave/SDK e do modelo certo por capacidade).
- **NUNCA mutar `os.environ`** num teste para trocar de modelo — vaza para os
  testes seguintes (já causou `test_vision` usar um modelo de transcrição → 400).
  Use o helper certo (`live_stt` para STT, etc.), que constrói o `LLM` direto.
- Nada de credencial hardcoded — **sempre** via env/`.env`.
- Asserções tolerantes a não-determinismo (ex.: `"42" in texto`, não igualdade
  exata da frase). Se um passo depende do modelo "querer" usar a tool, faça
  `skip` quando ele não usar, em vez de falhar.

## Notas por capacidade (confirmadas rodando de verdade)

- **Visão no Groq**: o modelo de chat padrão (`llama-3.3-70b`) é **só texto**.
  Para vision use um multimodal: `GROQ_MODEL=meta-llama/llama-4-scout-17b-16e-instruct`.
- **`parse()` no Groq**: funciona em qualquer modelo (json_schema quando o modelo
  suporta; senão a lib cai p/ JSON Object mode).
- **Embedding do Gemini**: `gemini-embedding-001` (o `text-embedding-004` dá 404).
- **Validado end-to-end** (jun/2026): transcrição `.m4a`, visão+`parse` de nota
  fiscal e MCP remoto real (egestor) — incluindo `run_agent` chamando as tools.
- **Mistral validado end-to-end** (jun/2026, `mistralai 2.5.0`): texto, tools,
  `parse`, stream, embeddings (`mistral-embed`), transcrição (Voxtral), vision,
  **OCR** (`mistral-ocr-latest`) e agents/A2A — 18 testes verdes. Nuance: na
  `mistralai>=2` o `from mistralai import Mistral` **não** existe; é
  `from mistralai.client import Mistral` (o provider tenta os dois, então funciona
  nas duas versões).
