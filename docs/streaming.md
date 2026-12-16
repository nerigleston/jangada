# Streaming

Receba tokens incrementais com `stream()` (sync) ou `astream()` (async).

```python
for token in llm.stream("Conte sobre {{x}}", x="João Pessoa"):
    print(token, end="")
```

```python
async for token in llm.astream("..."):   # ex.: FastAPI StreamingResponse
    ...
```

## Stream com tools, tokens e custo (`stream_complete`)

`stream()`/`astream()` entregam só texto. Num agente — o modelo escreve e, no
meio, pede ferramentas — use `stream_complete()`/`astream_complete()`: eventos
`text` enquanto a resposta é gerada e, no fim, um `done` com a `Completion`
completa, igual à de `complete` (`tool_calls`, `usage`, `cost`, `finish_reason`).

```python
from jangada_ai import LLM

llm = LLM("anthropic", "claude-sonnet-5-5")

async for ev in llm.astream_complete("Crie o arquivo de boas-vindas", tools=[escrever_arquivo]):
    if ev.type == "text":
        print(ev.text, end="", flush=True)      # aparece enquanto o modelo escreve
    else:  # "done"
        comp = ev.completion
        for call in comp.tool_calls:             # as tools pedidas, como no complete
            ...
        print("\ncusto:", comp.cost)
```

- Aceita os mesmos argumentos de `complete` (`tools=`, `tool_choice=`,
  `mcp_servers=`, `history=`, `files=`, `params=`…).
- **Streaming de verdade** em Anthropic, OpenAI, Azure e DeepSeek. Nos demais
  (e na Responses API da OpenAI) a chamada é a normal e o texto chega num pedaço
  só, seguido do `done` — nada de custo ou tool call perdido.
- Retry e fallback antes do primeiro evento, como no `stream`. O `done` é
  reportado à observabilidade com a capability `streaming`.
- Guardrail de saída e cache não se aplicam (o texto já saiu).

## Retry e fallback no streaming

O retry e o fallback acontecem **antes do primeiro token**: se a abertura do
stream falhar com erro transitório, a jangada tenta de novo (backoff) e, se
preciso, cai para o próximo candidato — tudo antes de você receber qualquer
conteúdo. Depois que o primeiro token sai, o stream segue até o fim.

Provider que aceita a conexão e não manda nada também pode cair para o fallback:
com `first_token_timeout=` (segundos), a tentativa vira `APITimeoutError` quando o
primeiro pedaço não chega no prazo (1.25.0).

```python
from jangada_ai import LLM

llm = LLM(
    "openai", "gpt-4o-mini",
    first_token_timeout=3,
    fallbacks=[LLM("anthropic", "claude-haiku-4-5-20251001")],
)
for pedaco in llm.stream("Conte até 5."):
    print(pedaco, end="", flush=True)
```

Para o stream que começa e trava no meio, use `chunk_timeout=` (segundos máximos
entre dois pedaços, 1.26.0). Ao estourar, o `APITimeoutError` vai para quem consome,
sem fallback, porque o texto já saiu:

```python
from jangada_ai import LLM
from jangada_ai.errors import APITimeoutError

llm = LLM("openai", "gpt-4o-mini", first_token_timeout=3, chunk_timeout=10)
try:
    for pedaco in llm.stream("Conte até 50."):
        print(pedaco, end="", flush=True)
except APITimeoutError:
    print("\n[o stream parou no meio]")
```

Veja [Retry e fallback](retry-fallback.md) para a política completa.

## Observações

- `stream()`/`astream()` aceitam os mesmos `system=`, `history=`, `images=`,
  `files=` e `params=` das outras chamadas.
- Para custo e tokens use as chamadas não-stream (`complete`/`parse`), que
  retornam `usage`/`cost` na resposta — veja [Custo e tokens](cost.md).

## O que mudou na 1.9.0

- Chunks sem conteúdo (ex.: o primeiro chunk da Azure com o filtro de conteúdo)
  não quebram mais o stream, e a conexão é fechada se você parar de consumir o
  iterador no meio.
- Depois do stream, o provider guarda `usage` e `finish_reason` em
  `llm.provider.last_stream` (OpenAI, Azure, DeepSeek, Mistral, Ollama). É por
  instância: com várias threads usando o mesmo `LLM`, leia logo após o stream.
- O stream é reportado à [observabilidade](observability.md) ao final.
- Com tools nativas, o stream emite só o texto (Anthropic/Gemini/OpenAI); em
  Mistral e Ollama, stream + tools nativas levanta `UnsupportedError`.

## Exemplo

[`examples/async_example.py`](https://raw.githubusercontent.com/nerigleston/jangada/master/examples/async_example.py) — script executável.
