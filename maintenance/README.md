# Manutenção — o que pesquisar para atualizar cada funcionalidade

Esta pasta é um **checklist de manutenção**: cada `.md` cobre uma funcionalidade
e lista **o que conferir nas docs oficiais** para mantê-la em dia (as APIs,
modelos, headers beta e preços mudam com frequência).

## Como usar

- Antes de mexer numa feature **ou** periodicamente, leia o `.md` dela.
- Consulte as **docs oficiais** (use o Context7 MCP para o SDK; veja a regra em
  `~/.claude/rules/context7.md`) — **não confie na memória** para nomes de
  modelo, shapes de endpoint e preços.
- Valide com os testes (`.venv/bin/python -m pytest tests/test_<feature>.py`).

## O que mais muda (atenção redobrada)

1. **Preços** (`pricing.md`) — muda direto. É só aproximado.
2. **Nomes de modelo** (`providers-and-models.md`) — lançamentos/deprecations.
3. **Headers beta e shapes** (`mcp.md`) — MCP é beta nos 4 providers.
4. **Quirks por modelo** (`profiles.md`) — novo modelo com contrato diferente
   → nova regra em `profiles.py`.

## Índice

- [providers-and-models.md](providers-and-models.md) — modelos, env keys, params
- [pricing.md](pricing.md) — tabela de preços (a mais volátil)
- [profiles.md](profiles.md) — quirks por modelo
- [structured-output.md](structured-output.md)
- [vision.md](vision.md) · [detect.md](detect.md) · [audio.md](audio.md)
- [documents.md](documents.md)
- [tools.md](tools.md) · [prebuilt-tools.md](prebuilt-tools.md)
- [mcp.md](mcp.md)
- [mcp-code-mode.md](mcp-code-mode.md)
- [embeddings-rag.md](embeddings-rag.md)
- [observability.md](observability.md)
- [circuit-breaker.md](circuit-breaker.md): circuit breaker do fallback
- [first-token-timeout.md](first-token-timeout.md): prazo para o 1º pedaço do stream
- [chunk-timeout.md](chunk-timeout.md): prazo entre pedaços do stream
- [tool-timeout.md](tool-timeout.md): prazo por tool call no Agent (`tool_timeout`) e por tool (`to_tool(fn, timeout=)`)
- [run-timeout.md](run-timeout.md): prazo da execução inteira no Agent (`run_timeout`)
- [budget.md](budget.md): teto de gasto por janela/usuário (`Budget`)
