# Embeddings e RAG — o que checar

**Código:** `embed`/`aembed` em `providers/*`; módulo `jangada_ai/rag/*`
**Deps RAG:** extra `jangada[rag]` = `psycopg` (pgvector), `pymongo` (Mongo)

## Pesquisar periodicamente

- [ ] **Quem faz embedding** (hoje OpenAI + Gemini; Anthropic/Groq NÃO):
  - OpenAI: `embeddings.create(input, model, dimensions)` → `data[i].embedding`.
    Modelos `text-embedding-3-small/large`. https://platform.openai.com/docs/guides/embeddings
  - Gemini: `embed_content(model, contents, config{task_type, output_dimensionality})`
    → `embeddings[i].values`. Modelo `gemini-embedding-001`. https://ai.google.dev/gemini-api/docs/embeddings
- [ ] **`task_type`** do Gemini (`RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY`) — valores aceitos.
- [ ] Se a Anthropic passou a ter embeddings (hoje recomenda Voyage; Cohere também tem).

## Vector stores (sintaxe muda)

- [ ] **pgvector**: operador de distância `<=>` (cosine), `CREATE EXTENSION vector`,
  índice HNSW `vector_cosine_ops`, full-text `tsvector`/`plainto_tsquery`. https://github.com/pgvector/pgvector
- [ ] **Mongo Atlas**: `$vectorSearch` (índice de vector search) + `$text`; campo
  `filter`. https://www.mongodb.com/docs/atlas/atlas-vector-search/

## Pontos sensíveis

- `vector_store(url)` escolhe o adapter pela **string de conexão** (postgres/mongo/memory).
- Busca híbrida = **RRF** na base; cada adapter só faz `_vector_search`/`_text_search`
  (devolvendo `(chunk, score)` — score real p/ `min_score`).
- Filtro por metadata: pgvector `metadata @>`; Mongo `metadata.<chave>`.

## Como validar

`tests/test_embed.py` e `tests/test_rag.py` (chunk, RRF, filtro, min_score, k, store em memória).

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
