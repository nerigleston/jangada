# Changelog

Todas as mudanças relevantes deste projeto são documentadas aqui.

O formato segue o [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/)
e o projeto adere ao [Versionamento Semântico](https://semver.org/lang/pt-BR/)
(com as ressalvas da fase `0.x` — veja [docs/semver.md](docs/semver.md)).

## [Unreleased]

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
