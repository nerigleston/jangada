# OmniRoute (JangadaRouter)

Provider `omniroute`. Conecta a jangada a um gateway [OmniRoute](https://github.com/diegosouzapw/OmniRoute)
que você mesmo hospeda (no ecossistema jangada, o fork se chama JangadaRouter).
Você cadastra as chaves dos providers no painel do router, e ele recebe o dialeto
`chat.completions` da OpenAI e repassa para o modelo certo, com fallback, combos,
cache e custo por chave. Do lado da jangada é a mesma receita do
[OpenRouter](providers.md#openrouter-gateway-para-centenas-de-modelos): SDK `openai`
apontando para o endereço do router.

```bash
pip install "jangada-ai[openai]"
```

- **`provider=`**: `"omniroute"`
- **Endereço**: `base_url=` no construtor, ou `OMNIROUTE_BASE_URL`, ou o padrão
  `http://localhost:20128/v1`
- **Chave**: `OMNIROUTE_API_KEY` (uma API key criada no painel do router). É
  opcional quando o router roda com `REQUIRE_API_KEY=false`, o padrão da instalação
  local.
- **Base do adapter**: `_OpenAICompatible` (mesma da OpenAI/Groq/OpenRouter)

```python
from jangada_ai import LLM

# router local, sem chave
llm = LLM("omniroute", "openai/gpt-5.5")
print(llm.complete("Olá!").text)

# router num servidor, com chave
llm = LLM(
    "omniroute", "anthropic/claude-sonnet-5-5",
    base_url="https://router.minhaempresa.com/v1",
    api_key="sk-...",
)
```

## Modelos

O `model` é qualquer id que o catálogo do router aceite:

- **`<provider>/<modelo>`**: `openai/gpt-5.5`, `anthropic/claude-sonnet-5-5`,
  `gemini/gemini-3.5-flash`, conforme os providers cadastrados no painel.
- **Alias curto** que o router publica para o modelo.
- **Nome de um combo**: o router tenta os passos do combo em ordem, com fallback
  entre providers. Para a jangada é um modelo comum.

Para ver o que a sua chave enxerga:

```bash
curl http://localhost:20128/v1/models -H "Authorization: Bearer $OMNIROUTE_API_KEY"
```

## O que faz

- **Texto** (`complete`/`acomplete`) e **streaming** (`stream`/`astream`), com
  `usage` no fim do stream (`stream_options.include_usage`).
- **Structured output** (`parse`/`aparse`): `json_schema` com fallback automático
  para JSON Object mode, igual ao OpenRouter. Cada modelo de destino tem suas
  regras, então a jangada não usa o helper `.parse` da OpenAI.
- **Tools / function calling**, **vision** e **documentos** (`files=`), no formato
  OpenAI. O router traduz para o provider de destino.
- **Embeddings** (`embed`/`aembed`) pelo `/v1/embeddings` do router, com modelo
  `provider/modelo` (ex.: `openai/text-embedding-3-small`).
- **Transcrição** (`transcribe`) pelo `/v1/audio/transcriptions` do router.

O que funciona de fato depende do modelo de destino. Um modelo sem vision continua
sem vision atrás do router.

## Custo

`Completion.cost` é calculado pela tabela de preços da jangada a partir do nome
do modelo. Com ids `provider/modelo` o preço costuma bater. Com nome de combo a
jangada não sabe qual passo atendeu, e o custo fica `None`. O router registra o
custo real de cada chamada no painel dele.

## Fallback em dois níveis

O router já faz fallback entre providers dentro de um combo. O `fallbacks=` da
jangada continua valendo por cima disso, por exemplo para cair num provider
direto se o próprio router estiver fora do ar:

```python
llm = LLM(
    "omniroute", "combo-padrao",
    fallbacks=[LLM("openai", "gpt-5.5")],
)
```
