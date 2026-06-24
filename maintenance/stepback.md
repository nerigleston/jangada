# Step-back prompting — o que checar

**Código:** `jangada_ai/stepback.py`

## Pesquisar periodicamente

- [ ] **Step-back prompting** (a técnica): paper "Take a Step Back: Evoking
  Reasoning via Abstraction in LLMs" (Google DeepMind). Confirmar se há variações
  recomendadas do prompt. https://arxiv.org/abs/2310.06117
- [ ] Boas práticas de transformação de query em RAG (multi-query, HyDE,
  decomposição) — se valer a pena adicionar funções irmãs ao módulo.
- [ ] Modelos baratos e bons para reformulação (a tarefa é leve): `gpt-4o-mini`,
  `gemini-2.5-flash`, `llama-3.3-70b` no Groq.

## Pontos sensíveis

- É **structured output** por baixo (`_StepBack(pergunta: str)`). A leitura é
  **tolerante** (`_extract`): structured válido → texto cru → a própria query,
  nessa ordem; nunca devolve vazio.
- A função **só gera** a pergunta ampla. O ganho de recuperação vem de buscar com
  a original **e** a step-back e unir os trechos — isso é responsabilidade de quem
  chama (documentado em `docs/stepback.md`).
- Sem dependência de visão nem do extra `[rag]` — é LLM puro.

## Como validar

`tests/test_stepback.py` (montagem do prompt, extração tolerante, e2e fake
sync/async).

---
_Última verificação: jun/2026. Reverifique a técnica, modelos baratos e o SDK
na próxima manutenção — ver CLAUDE.md._
