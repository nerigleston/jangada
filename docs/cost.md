# Custo e tokens

Toda resposta bem-sucedida volta com `usage` (tokens) e `cost` (USD estimado).

```python
comp = llm.complete("...")
print(comp.usage)   # {"input_tokens": ..., "output_tokens": ...}
print(comp.cost)    # ex.: 0.000123  (USD, aproximado)
```

O cliente chama `pricing.compute_cost()` após cada sucesso e seta
`Completion.cost`. `FlowResult` e `GraphResult` **agregam** `usage`/`cost` ao
longo da cadeia.

## Tabela de preços

Os preços vêm de um catálogo JSON (aproximados, por 1M de tokens). Você pode
registrar/ajustar em runtime:

```python
from jangada_ai import register_price, price_for

register_price("meu-modelo", 0.5, 1.5)   # USD por 1M tokens (input, output)
print(price_for("gpt-4o-mini"))
```

> ⚠️ Os valores são **aproximados** e servem para estimativa/observabilidade —
> não trate como fonte de billing.

## Preços sempre atualizados (sem atualizar a lib)

Os preços moram num **catálogo JSON** (não mais hardcoded). A cópia embutida no
pacote (`prices.json`) é só o **fallback offline**; como preços de API mudam toda
hora, a jangada publica o catálogo em `jangada.dev.br/prices.json` e o aplica
**sozinha, sem você escrever nada** — e **sem precisar dar `pip install -U`**.

**Automático (padrão).** Na primeira vez que um custo é calculado (logo abaixo de
cada chamada de provider, em `compute_cost`), a lib atualiza a tabela em duas etapas:

1. Se existe cache em disco válido (`~/.cache/jangada/prices.json`), ele é aplicado
   **na hora**, antes do cálculo, mesmo vencido. É só leitura de arquivo local.
2. Se o cache estiver vencido (mais de **1 dia**) ou ausente, a busca na rede roda
   **em background**. Até ela terminar vale o cache (ou o embutido, se não houver cache).

Você só usa o LLM normalmente:

```python
llm = jangada_ai.LLM(provider="openai", model="gpt-4o-mini")
comp = llm.complete("...")
print(comp.cost)   # já sai com o catálogo do cache; a rede, se precisar, vai em background
```

- **Não bloqueia na rede**: a busca roda numa thread daemon; o `import` nunca toca a
  rede e a chamada não espera por ela. Sem cache em disco (1ª execução na máquina),
  as primeiras chamadas usam o embutido até o refresh terminar.
- **1º custo do processo já correto**: em versões anteriores, até a thread terminar o 1º
  custo saía da tabela embutida mesmo com cache válido em disco. Modelo novo, que só
  existe no catálogo remoto, ficava com `cost=None` ou casava uma regra genérica errada.
- **No máximo 1x/dia**: cache em `~/.cache/jangada/prices.json` (e 1x por processo).
- **Resiliente**: rede falhou? fica no cache/embutido — nunca levanta.
- **Desligar**: env `JANGADA_NO_PRICE_REFRESH=1` (desliga a rede e a leitura do cache).

**Manual (`refresh_prices`).** Para controle explícito/síncrono — garantir preços
frescos no boot, forçar agora, ou apontar outra URL:

```python
jangada_ai.refresh_prices()                          # síncrono, respeita o cache
jangada_ai.refresh_prices(ttl=3600, force=True)      # revalida/ força agora
jangada_ai.refresh_prices(url="https://meu-espelho/prices.json")
```

Default da URL: `https://jangada.dev.br/prices.json` (override por `url=` ou env
`JANGADA_PRICES_URL`; não precisa de `.env`).

O override manual (`register_price`) tem prioridade sobre tudo — use para fixar um
número exato de um modelo específico.

## Custo multimodal

- **Imagem (vision)**: não há preço separado — os providers já contam os tokens da
  imagem dentro de `input_tokens`. O custo da imagem já sai pela tabela normal.
- **Áudio (transcrição)**: cobrado **por minuto**, não por token. O custo só sai
  quando o `usage` traz a duração (`audio_seconds`): passe
  `response_format="verbose_json"` na transcrição **ou** informe a duração em
  `Audio.from_bytes(dados, mime, duration=...)`. Registre/ajuste com
  `register_audio_price("whisper-1", 0.006)` (USD por minuto).
- **Detecção**: `detect_objects`/`adetect_objects` devolvem só `list[Detection]`
  (sem custo). Para o custo, use `detect_objects_full`/`adetect_objects_full`, que
  devolvem um `DetectionResult` com `.detections` **e** `.completion`/`.cost`/`.usage`.

## Teto de gasto por janela (Budget, 1.24.0)

`LLM(..., budget=Budget(max_cost=5.0, per="day"))` soma o `Completion.cost` de cada
chamada e, quando o gasto da janela chega no teto, as próximas chamadas levantam
`BudgetExceededError` sem ir ao provider. A janela (`"minute"`, `"hour"`, `"day"`,
`"week"` ou `"month"`, sempre em UTC) vira sozinha e o gasto volta a zero. Sem
`per`, o teto vale pela vida do objeto. Um número também serve: `budget=2.0` é
`Budget(2.0)`.

```python
from jangada_ai import LLM, Budget
from jangada_ai.errors import BudgetExceededError

orcamento = Budget(max_cost=1.00, per="day")
llm = LLM("openai", "gpt-4o-mini", budget=orcamento)

try:
    resp = llm.complete("Resuma em uma frase: o que é um orçamento?")
    print(resp.text, resp.cost)
except BudgetExceededError as e:
    print("teto do dia atingido:", e)

print(f"gasto hoje: US$ {orcamento.spent():.4f}, resta US$ {orcamento.remaining():.4f}")
```

**Por usuário ou tenant.** `key=` recebe uma função sem argumentos que devolve a
chave da chamada atual. Com um `ContextVar` preenchido pelo middleware do seu app,
cada usuário tem o próprio teto no mesmo `LLM`:

```python
import contextvars
from jangada_ai import LLM, Budget

usuario_atual = contextvars.ContextVar("usuario_atual", default=None)
llm = LLM("openai", "gpt-4o-mini",
          budget=Budget(max_cost=0.50, per="day", key=usuario_atual.get))

usuario_atual.set("cliente-42")
llm.complete("Oi")
print(llm.budget.spent("cliente-42"))
```

O que saber:

- A checagem é **antes** da chamada e o custo só é conhecido **depois**: a última
  chamada da janela pode passar um pouco do teto.
- Chamada de modelo sem preço (`cost=None`) não conta. Registre o preço com
  `register_price` se precisar dele no teto.
- Vale em `complete`, `parse`, `stream_complete`, `transcribe` e nas versões async.
  `stream`/`astream` (só texto, sem usage) são barrados com o teto estourado, mas
  não somam. Resposta do cache não conta nem é barrada. `embed` fica de fora.
- O teto é do `LLM` que você chama; os fallbacks entram na mesma conta. Clones
  (`with_params`, `with_fallback`) e vários `LLM` podem dividir o mesmo `Budget`.
- `BudgetExceededError` fica fora do retry e do failover: é política, não falha.
- O estado fica em memória, no processo. Com vários workers, cada um tem o seu;
  para teto global entre máquinas, use um gateway ou guarde o gasto no seu banco e
  chame `budget.add(custo, chave)` você mesmo.
- Métodos: `spent(key)`, `remaining(key)`, `exceeded(key)`, `check(key)`,
  `add(cost, key)`, `reset(key)` e `resets_in()` (segundos até a janela virar).

Para teto por **execução de agente** (e não por janela de tempo), use
`Agent(max_cost=...)`, descrito em [Agentes](agents.md).

No TypeScript: `new LLM(p, m, { budget: new Budget({ maxCost: 1, per: "day", key }) })`
(veja [JavaScript](javascript.md)).

## Onde isso aparece

- `Completion.cost` / `Completion.usage` em cada chamada.
- No painel de [observability](observability.md): a lib envia os tokens detalhados
  (reasoning, cache, tools nativas) e o servidor recalcula o custo com o catálogo atual.
- Totais agregados em [Fluxos e Graph](flows.md).
- No [Debug passo a passo](debug.md), o custo de cada etapa é exibido no trace.

## O que mudou na 1.9.0

### Contrato de usage

Todos os adapters devolvem `usage` no mesmo formato:

| Chave | Significado |
|-------|-------------|
| `input_tokens` | **total** de input, já incluindo tokens de cache |
| `output_tokens` | total de output (no Gemini inclui os tokens de thinking) |
| `cache_read_tokens` | parte do input lida do cache (opcional) |
| `cache_write_tokens` | parte do input gravada no cache (opcional) |
| `reasoning_tokens` | parte do output gasta raciocinando (só informativa) |
| `server_tool_requests` | chamadas de tools nativas, ex. `{"web_search": 2}` |

`compute_cost` cobra o input não-cacheado a preço cheio, a leitura/escrita de cache
pelo preço de cache do modelo, o output uma única vez (reasoning **não** é cobrado
em dobro) e soma a **taxa por chamada** das tools nativas. Antes, cache e thinking
eram ignorados — Gemini com thinking e Claude com prompt caching saíam bem mais
baratos que a fatura real.

### Preço de cache, faixa acima de 200k e taxas de tools

- Cada regra pode ter `cache_read`/`cache_write` (USD por 1M tokens). Sem eles, a
  lib usa o multiplicador documentado da família (Claude 0,1×/1,25×; Gemini 0,1×;
  gpt-5 0,1×; gpt-4.1/o3/o4-mini 0,25×; gpt-4o/o1/o3-mini 0,5×; desconhecido 1×).
- `above_200k=(in, out)` aplica outro preço quando o prompt passa de 200k tokens
  (ex.: Gemini 2.5 Pro, 3.1 Pro).
- Taxas por chamada de tools nativas (catálogo `tool_fees`): web search da
  Anthropic e da OpenAI US$ 10/1k, Google Search no Gemini 3.x US$ 14/1k queries,
  file search da OpenAI US$ 2,50/1k, conectores da Mistral etc. Entram no
  `Completion.cost`. Cotas gratuitas **não** são descontadas.
- O casamento de modelo ganhou fronteira: `claude-opus-4` volta a custar 15/75
  (não herda o preço do Opus 4.5+), `gpt-5-pro`/`o3-mini` não pegam a regra do
  modelo base, e um modelo sem regra devolve `None` em vez de um preço errado.
- Um hit de cache da própria lib devolve `cost=0.0` e `cached=True`.

```python
from jangada_ai import register_price
from jangada_ai.pricing import register_tool_fee, compute_cost

register_price(r"meu-modelo", 1.0, 4.0, cache_read=0.1, above_200k=(2.0, 8.0))
register_tool_fee("web_search", 12.0, provider="meu-provider")   # USD por 1000 chamadas

compute_cost("claude-sonnet-5", {"input_tokens": 10_000, "cache_read_tokens": 8_000,
                                  "output_tokens": 500,
                                  "server_tool_requests": {"web_search": 1}},
             provider="anthropic")
```

O refresh remoto do catálogo agora só aceita `https`, valida tipos e tamanhos,
rejeita regex perigosa e **substitui** o lote remoto a cada atualização (antes
acumulava).

## Exemplo

[`examples/budget_example.py`](https://raw.githubusercontent.com/nerigleston/jangada/master/examples/budget_example.py) — teto de gasto por dia com `Budget`.

[`examples/retry_cost_example.py`](https://raw.githubusercontent.com/nerigleston/jangada/master/examples/retry_cost_example.py) — script executável.

[`examples/pricing_refresh_example.py`](https://raw.githubusercontent.com/nerigleston/jangada/master/examples/pricing_refresh_example.py) — preços dinâmicos com `refresh_prices()`.
