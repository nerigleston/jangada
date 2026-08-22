# Embeddings e RAG — o que checar

**Código:** `embed`/`aembed` em `providers/*`; módulo `jangada_ai/rag/*`
**Deps RAG:** extra `jangada[rag]` = `psycopg` (pgvector), `pymongo` (Mongo)

## Pesquisar periodicamente

- [ ] **Quem faz embedding** (hoje OpenAI, Gemini e Mistral — além dos compatíveis
  Azure/OpenRouter; Anthropic/Groq NÃO):
  - Mistral: `embeddings.create(model="mistral-embed", inputs=...)` (`providers/mistral.py`).
  - OpenAI: `embeddings.create(input, model, dimensions)` → `data[i].embedding`.
    Modelos `text-embedding-3-small/large`. https://platform.openai.com/docs/guides/embeddings
  - Gemini: `embed_content(model, contents, config{task_type, output_dimensionality})`
    → `embeddings[i].values`. Modelos `gemini-embedding-001` (texto) e
    `gemini-embedding-2` (multimodal; o contrato atual da Jangada envia texto).
    https://ai.google.dev/gemini-api/docs/embeddings
- [ ] **`task_type`** do Gemini (`RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY`) — valores aceitos.
- [ ] **Limite de lote do Gemini**: `BatchEmbedContents` aceita no máximo **100**
  textos por requisição (`_MAX_BATCH` em `GeminiProvider.embed`/`aembed` fatia em
  lotes). Se a API mudar esse teto, ajustar a constante **e** o teto do param
  `batch_size` (validado em `_resolve_batch_size`, 1..100) + a doc em `docs/rag.md`.
  OpenAI/Azure/OpenRouter não têm esse limite e ignoram `batch_size`.
- [ ] Se a Anthropic passou a ter embeddings (hoje recomenda Voyage; Cohere também tem).
- [ ] Confirmar `usage` nativo de cada resposta de embeddings: OpenAI/Mistral
  (`usage.prompt_tokens`/`total_tokens`) e Gemini (`usage_metadata.prompt_token_count`).
  O Gemini usa `models.count_tokens(model, contents)` quando o usage não vier;
  estimativa de 4 caracteres/token é apenas o fallback final se essa chamada
  falhar. `compute_cost` resolve o preço pelo catálogo, nunca pelo adapter.

## Vector stores (sintaxe muda)

- [ ] **pgvector**: operador de distância `<=>` (cosine), `CREATE EXTENSION vector`,
  índice HNSW `vector_cosine_ops`, full-text `tsvector`/`plainto_tsquery`. https://github.com/pgvector/pgvector
  - `text_config` (regconfig) parametriza `to_tsvector`/`plainto_tsquery`. Default
    `'simple'` (sem stemming); `'portuguese'` para PT. Fixado na coluna GENERATED
    `tsv` na criação — mudar exige recriar a coluna. Configs: `SELECT cfgname FROM
    pg_ts_config;`. Validamos com regex `[a-z_][a-z0-9_]*` (a config é interpolada
    no DDL, não dá pra passar via %s) — não relaxar sem manter o anti-injeção.
- [ ] **Mongo Atlas**: `$vectorSearch` (índice de vector search) + `$text`; campo
  `filter`. https://www.mongodb.com/docs/atlas/atlas-vector-search/

## Pontos sensíveis

- `vector_store(url)` escolhe o adapter pela **string de conexão** (postgres/mongo/memory).
- Busca híbrida = **RRF** na base; cada adapter só faz `_vector_search`/`_text_search`
  (devolvendo `(chunk, score)` — score real p/ `min_score`).
- Lexical: `InMemoryVectorStore` usa **BM25** (`rank_bm25`, no extra `[rag]`; cai
  para contagem de termos sem ele). pgvector/Mongo usam o full-text do DB. `alpha`
  (0=BM25, 1=vetorial) é atalho para `weights=(alpha, 1-alpha)`.
- [ ] API do `rank_bm25`: `BM25Okapi(corpus_tokenizado).get_scores(query_tokens)`.
  https://pypi.org/project/rank-bm25/
- Filtro por metadata: pgvector `metadata @>`; Mongo `metadata.<chave>`.

## Como validar

`tests/test_embed.py` e `tests/test_rag.py` (chunk, RRF, filtro, min_score, k, store em memória).

---
_Última verificação: 2026-08-22 (Context7 + web). Correção de doc: os embedders são
**OpenAI, Gemini e Mistral** (+ compatíveis Azure/OpenRouter), não "só OpenAI e Gemini"
— a prosa do RAG contradizia a matriz de capacidades e o código (`MistralProvider.embed`,
`mistral-embed`). Modelos/shapes de SDK sem mudança. Verificação anterior 2026-07-18:
`gemini-embedding-2` adicionado ao catálogo por US$ 0,20/1M tokens de texto;
`gemini-embedding-001`, `text-embedding-3-*` e `mistral-embed` sem mudança._

## Reranking (atualizar quando mudar modelos/SDK)

`jangada_ai/rag/rerank.py` — `Reranker.cohere/voyage/fn` + `RAG(reranker=, fetch_k=)`.

Pesquisar nas docs oficiais ao manter:
- **Cohere Rerank**: default da lib = `rerank-v3.5` (estável). Shape da resposta
  (`resp.results[].index` / `.relevance_score`); `ClientV2` vs `Client` por versão
  do SDK. ⚠️ A Cohere lançou **`rerank-v4.0`** (11/12/2025) — multilíngue, janela
  32K — mas só em **duas variantes** (`rerank-v4.0-pro` e `rerank-v4.0-fast`); NÃO
  há um id "puro" `rerank-v4.0`. Por isso o default segue `rerank-v3.5`: trocar
  exige escolher variante (custo×qualidade) — decisão humana. A forma atual no SDK
  é `client.v2.rerank(...)`; `co.rerank(...)` ainda funciona. Novo param
  `max_tokens_per_doc` (default 4096). https://docs.cohere.com/docs/rerank
- **Voyage Rerank**: default da lib = **`rerank-2.5`** (atualizado em 2026-06-28; era
  `rerank-2`). `rerank-2.5`/`rerank-2.5-lite` (lançados 11/08/2025) são sucessores
  diretos — mesma API e mesmo preço/token, janela 32K e maior acurácia, com
  instruction-following opcional. `client.rerank(query, docs, model)` →
  `.results[].index/.relevance_score` (param de corte é **`top_k`**, não `top_n`).
  https://docs.voyageai.com/docs/reranker
- Extra `jangada-ai[rerank]` (cohere, voyageai) — bumpar versões mínimas se a API
  mudar. Imports são preguiçosos (dentro do scorer).
- _Defaults travados em `tests/test_rerank.py` (`test_voyage_default_model_atual`,
  `test_cohere_default_model_atual`) — atualize-os junto ao trocar o default._
- Invariante: o reranker reordena `SearchResult` e seta `.score` = score do reranker;
  o RAG busca `fetch_k` (default k*4) antes de reordenar para `k`.

## RAG avançado (semantic chunking / estratégias / incremental)

- **semantic_chunker** (`rag/semantic.py`): quebra por similaridade entre frases
  (embeda 1 vetor por frase). Sem deps novas (usa `embedder.embed` + `cosine`).
  Conferir: regex de fim de frase cobre o seu corpus; `threshold`/`max_chars`.
- **Estratégias** (`rag/retrieve.py`, `RAG.search(strategy=, compress=)`):
  multi_query (LLM gera variações → RRF), parent_document (filhos pequenos +
  `_parent` na metadata), compress (LLM extrai relevante). Usam `self.chat`.
- **Incremental** (`RAG.sync_*` + `store.existing_hashes/delete_missing`): dedup
  por `content_hash`. Implementado no InMemory e pgvector; Mongo levanta
  `NotImplementedError`. No pgvector, preservar: migração/backfill da coluna
  `hash`, índice único parcial `(document_id, hash)`, transação por versão,
  `pg_advisory_xact_lock` por documento, metadata/idx dos preservados e tratamento
  explícito de `keep_hashes` vazio. Não mover embedding para depois de mutações.
