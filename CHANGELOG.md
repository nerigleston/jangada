# Changelog

Todas as mudanças relevantes deste projeto são documentadas aqui.

O formato segue o [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/)
e o projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/)
(com as ressalvas da fase `0.x` — veja [docs/semver.md](docs/semver.md)).

## [Unreleased]

## [1.0.3] — 2026-06-28

Manutenção da tabela de preços (`pricing.py`). Apenas dados aproximados de custo —
nenhuma mudança de API ou comportamento.

### Fixed
- Mispricing de variantes OpenAI por match de substring (`re.search`): `gpt-5.4-nano`
  casava a regra genérica `gpt-5.4` (devolvia `2.50/15.00`, ~7x alto) e `gpt-5.5-pro`
  casava `gpt-5.5` (devolvia `5.00/30.00`, ~6x baixo). Adicionadas regras específicas
  **antes** das genéricas (mesmo padrão de `gpt-5.4-mini`): `gpt-5.4-nano`
  **`0.20/1.25`** e `gpt-5.5-pro` **`30.00/180.00`** USD por 1M tokens. Custos
  aproximados — não billing. Coberto em `tests/test_pricing.py`.

### Notes
- `gpt-5.2-pro` **não adicionado**: existe, mas as fontes divergem no preço
  (`10.50/84.00` vs `21.00/168.00`) — fica como pendência até confirmar na página
  oficial. Hoje cai na regra genérica `gpt-5.2` (`1.75/14.00`, subfaturado).
- Verificação diária dos ~20 guias de `maintenance/` concluída: structured output,
  tools, vision, detect, áudio, embeddings/RAG, documentos, MCP e demais
  **sem mudança** (shapes de SDK confirmados via Context7). Header beta do MCP da
  Anthropic segue `mcp-client-2025-11-20`.

## [1.0.2] — 2026-06-28

Manutenção da tabela de preços (`pricing.py`). Apenas dados aproximados de custo —
nenhuma mudança de API ou comportamento.

### Added
- Preços dos modelos do Groq `gpt-oss-20b` (`0.075/0.30`) e `gpt-oss-120b`
  (`0.15/0.60`) USD por 1M tokens. São os substitutos que o Groq recomenda para os
  modelos `llama-3.1-8b-instant`/`llama-3.3-70b-versatile` (depreciados no free/dev
  tier em 17/06/2026) e a lib já os referenciava no fallback de structured output,
  mas caíam em `cost=None`. Custos aproximados — não billing.

### Notes
- Os modelos `llama-3.1-8b-instant` e `llama-3.3-70b-versatile` foram **depreciados**
  pelo Groq (free/dev tier) mas **continuam funcionando** (sem data de shutdown
  confirmada). Seus preços foram mantidos; apenas adicionamos um aviso no `pricing.py`.
- Confirmado sem mudança: header beta do MCP da Anthropic segue `mcp-client-2025-11-20`.

## [1.0.1] — 2026-06-28

Manutenção da tabela de preços (`pricing.py`). Apenas dados aproximados de custo —
nenhuma mudança de API ou comportamento. Verificado nas páginas oficiais dos providers.

### Fixed
- **`gemini-3.1-flash-lite`**: preço corrigido de `0.10/0.40` (que era, por engano, o
  do `gemini-2.5-flash-lite`) para **`0.25/1.50`** USD por 1M tokens (input/output).

### Added
- Preços de modelos novos antes sem entrada (caíam em `cost=None`):
  `claude-fable-5` (10/50), `gemini-3.1-pro` (2/12), `gpt-5.4` (2.50/15),
  `gpt-5.4-mini` (0.75/4.50) e `gpt-5.5` (5/30). Custos aproximados — não billing.

## [1.0.0] — 2026-06-27

Primeira release estável. A partir daqui a API pública (ver `__all__` e
[docs/estabilidade.md](docs/estabilidade.md)) segue SemVer pleno: nada quebra em
minor sem `DeprecationWarning` ao menos 1 minor antes (ver [docs/semver.md](docs/semver.md)).

### Added
- **Provider AWS Bedrock** (`provider="bedrock"`, extra `[bedrock]`): Converse API
  via `boto3` (`bedrock-runtime`) — texto, streaming, vision, tools e structured
  output (tool-forcing). Paridade sync/async via `asyncio.to_thread`.
- **Provider Azure OpenAI** (`provider="azure"`, extra `[openai]`): reusa o adapter
  `_OpenAICompatible` com o cliente `AzureOpenAI`. O `model` é o nome do deployment;
  config via `AZURE_OPENAI_ENDPOINT`/`AZURE_OPENAI_API_KEY`/`OPENAI_API_VERSION`.
- **Provider Vertex AI** (`provider="vertex"`, extra `[gemini]`): Gemini no Google
  Cloud via `google-genai` em modo Vertex (`vertexai=True`, ADC + project/location).
  Herda todo o adapter do Gemini.
- Docs por provider (`docs/llm-azure.md`, `docs/llm-bedrock.md`, `docs/llm-vertex.md`),
  exemplos runnable e smoke tests de integração (`@pytest.mark.integration`).
- `CHANGELOG.md`, política de versionamento/deprecação (`docs/semver.md`) e mapa de
  estabilidade da API pública (`docs/estabilidade.md`).
- `__all__` explícito em `jangada_ai/__init__.py` (API pública estável).

### Changed
- `errors.classify()` normaliza erros do `botocore`/`boto3` (status HTTP em
  `response['ResponseMetadata']`) para a hierarquia única — Bedrock entra no
  retry/fallback como os demais.
- CI (`publish.yml`): o job `test` roda em matriz Python 3.10/3.11/3.12/3.13.


## [0.36.0] — 2026-06-27

### Added
- Coerção de `Completion.parsed` a partir do texto quando o SDK devolve `None`.

### Fixed
- JSON fora do schema em `parse()` agora levanta `OutputValidationError` e entra
  no failover (tenta o próximo modelo) em vez de estourar um erro cru.

## [0.35.0] — 2026-06

### Added
- Servidor MCP nativo: `serve_mcp`/`build_mcp_server`/`build_mcp_app` expõem suas
  funções/`Agent` como servidor MCP (stdio ou streamable-http).

## [0.34.0] — 2026-06

### Added
- RAG: semantic chunking, estratégias de busca (`multi_query`/`parent_document`/
  `compress`) e indexação incremental (`sync_document`/`sync_texts`, dedup por hash).

## [0.33.0] — 2026-06

### Added
- RAG: reranking (`Reranker.cohere`/`voyage`/`fn`, `RAG(reranker=...)`).

## [0.32.x] — 2026-06

### Added
- Prompt registry opt-in (`PromptVersion.pull/push`, `.use()` liga ao trace).
- Camada de evals (`Evaluator`/`Dataset`/`evaluate`, `push=`).
- `feedback()` de produção (👍/👎 via API key).

### Fixed
- `push` não envia campos `null` (o backend rejeitava).

[Unreleased]: https://github.com/nerigleston/jangada/compare/v0.36.0...HEAD
