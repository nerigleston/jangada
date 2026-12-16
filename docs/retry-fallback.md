# Retry e fallback

A jangada combina duas defesas contra falhas de API: **retry com backoff** no
mesmo candidato e **fallback** para outro modelo/provider.

```python
from jangada_ai import LLM

primario = LLM("openai", "gpt-4o-mini")
reserva  = LLM("anthropic", "claude-haiku-4-5-20251001")

llm = primario.with_fallback(reserva)
llm.complete("...")   # tenta o primário (com retries); se falhar, vai pro reserva
```

## Como a ordem funciona

Por candidato, o cliente tenta `max_retries + 1` vezes com backoff exponencial
(com jitter) antes de cair para o próximo candidato:

```
[primário] tenta → retry → retry → falhou ─▶ [reserva] tenta → retry → ...
```

- **Retry** acontece em erros transitórios (`backoff_on`, padrão
  `errors.TRANSIENT`: rate limit, timeout, conexão, 5xx).
- **Fallback** acontece nos erros de `retry_on` (padrão `DEFAULT_FAILOVER`:
  rate limit, timeout, conexão, 5xx, **404**).
- `NotFoundError` (404) **não** repete no mesmo candidato, mas **faz** fallback.
- `auth` e `bad_request` **não** entram no failover padrão — falham de imediato.

## Parâmetros

```python
LLM(
    "openai", "gpt-4o-mini",
    max_retries=2,          # tentativas extras por candidato
    backoff_base=0.5,       # segundos
    backoff_max=8.0,
    jitter=True,
    retry_on=None,          # default: errors.DEFAULT_FAILOVER
    backoff_on=None,        # default: errors.TRANSIENT
    fallbacks=[reserva],
    circuit_breaker=None,   # CircuitBreaker(...) ou True (veja abaixo)
    budget=None,            # Budget(...) ou número: teto de gasto (veja Custo e tokens)
    first_token_timeout=None,  # segundos até o 1º pedaço do stream (veja abaixo)
    chunk_timeout=None,     # segundos máximos entre pedaços do stream (veja abaixo)
)
```

Os erros são normalizados (com `status_code`) — veja [Erros](errors.md). Para o
custo agregado entre candidatos, veja [Custo e tokens](cost.md).

## Circuit breaker (1.23.0)

Sem breaker, toda chamada tenta o primário de novo, com todos os retries e
backoffs, mesmo que ele esteja fora do ar há minutos. Com `circuit_breaker=`, depois
de `failures` falhas seguidas de um candidato o circuito dele abre e as próximas
chamadas vão direto para o próximo candidato durante `cooldown` segundos.

```python
from jangada_ai import LLM, CircuitBreaker
from jangada_ai.errors import CircuitOpenError

breaker = CircuitBreaker(failures=3, cooldown=30)

llm = LLM(
    "openai", "gpt-4o-mini",
    circuit_breaker=breaker,
    fallbacks=[LLM("anthropic", "claude-haiku-4-5-20251001")],
)

try:
    resp = llm.complete("Resuma em uma frase: o que é um circuit breaker?")
    print(resp.provider, resp.text)
except CircuitOpenError as e:
    print("todos os candidatos com o circuito aberto:", e)

print(breaker.state("openai:gpt-4o-mini"))  # "closed", "open" ou "half_open"
```

Como funciona:

- Uma falha é contada **depois dos retries** do candidato: `max_retries=2` com três
  erros 503 conta como uma falha só.
- Contam os erros de `count_on` (padrão `errors.TRANSIENT`: rate limit, timeout,
  conexão e 5xx). Auth e bad request não contam.
- Passado o `cooldown`, o circuito fica meio aberto (`"half_open"`): a próxima
  chamada testa o candidato. Sucesso fecha o circuito; falha abre de novo por mais
  um `cooldown`.
- Se todos os candidatos estiverem com o circuito aberto, a chamada levanta
  `CircuitOpenError` sem ir ao provider. Ele não entra em `TRANSIENT` nem em
  `DEFAULT_FAILOVER`.
- O breaker do `LLM` principal vale para os fallbacks que não têm um próprio. Um
  fallback com `circuit_breaker=` próprio usa o dele.
- O estado fica no objeto `CircuitBreaker`, por chave `"provider:name"` (o `name`
  do `LLM` é o modelo, se não for passado). Um mesmo breaker pode ser compartilhado
  por vários `LLM` do processo. Para duas chaves de API do mesmo modelo, dê um
  `name=` diferente a cada `LLM`.
- `circuit_breaker=True` cria um `CircuitBreaker()` com os padrões. Vale em
  `complete`, `parse`, `stream`, `stream_complete`, `transcribe` e nas versões async.
- `breaker.reset()` fecha todos os circuitos; `breaker.reset("openai:gpt-4o-mini")`
  fecha um. `breaker.retry_in(chave)` diz quantos segundos faltam para testar de novo.

O estado vive na memória do processo. Em Lambda ou em vários workers, cada processo
tem o seu.

## Prazo para o primeiro token no stream (1.25.0)

No streaming, retry e fallback só valem até o primeiro pedaço chegar. Se o provider
aceita a conexão e fica parado sem mandar nada, o usuário fica olhando para a tela
vazia até o timeout do SDK (que costuma ser de minutos). Com
`first_token_timeout=` (segundos), a jangada desiste da tentativa quando o primeiro
pedaço não chega no prazo e levanta `APITimeoutError`, que segue a política normal:
repete no mesmo candidato (`backoff_on`) e depois cai para o fallback (`retry_on`).

```python
from jangada_ai import LLM
from jangada_ai.errors import APITimeoutError

llm = LLM(
    "openai", "gpt-4o-mini",
    max_retries=0,              # estourou: vai direto para o reserva
    first_token_timeout=3,      # segundos até o 1º pedaço
    fallbacks=[LLM("anthropic", "claude-haiku-4-5-20251001")],
)

try:
    for pedaco in llm.stream("Explique em três frases o que é streaming de tokens."):
        print(pedaco, end="", flush=True)
    print()
except APITimeoutError as e:
    print("nenhum candidato respondeu a tempo:", e)
```

Como funciona:

- Vale em `stream`, `astream`, `stream_complete` e `astream_complete`. O prazo conta
  só até o **primeiro** pedaço (ou evento); depois dele o stream segue sem limite.
- O prazo de um fallback com `first_token_timeout=` próprio vence; sem um próprio,
  ele herda o do `LLM` principal.
- O estouro conta como falha no [circuit breaker](#circuit-breaker-1230), então um
  provider que trava sempre passa a ser pulado.
- No async, a espera é cancelada e o stream do provider é fechado. No sync, a espera
  roda numa thread daemon; ao estourar, a jangada larga aquele stream e segue para a
  próxima tentativa (a thread termina quando o SDK desistir da conexão).
- `complete`/`parse` não usam esse prazo. Para eles, configure o timeout do próprio
  SDK no construtor (ex.: `LLM("openai", "gpt-4o-mini", timeout=20)`).
- No TypeScript o parâmetro é `firstTokenTimeoutMs`, em milissegundos, e a
  tentativa é abortada pelo `AbortSignal`.

## Prazo entre pedaços do stream (1.26.0)

O `first_token_timeout` cobre o provider que não começa. O outro caso é o stream que
começa e trava no meio: o modelo mandou metade da resposta e a conexão fica aberta
sem mandar mais nada. Com `chunk_timeout=` (segundos), a jangada desiste quando o
intervalo entre dois pedaços passa do prazo e levanta `APITimeoutError` para quem
está consumindo o stream.

```python
from jangada_ai import LLM
from jangada_ai.errors import APITimeoutError

llm = LLM(
    "openai", "gpt-4o-mini",
    first_token_timeout=3,  # até o 1º pedaço: estourou, tenta o fallback
    chunk_timeout=10,       # entre pedaços: estourou, avisa quem consome
    fallbacks=[LLM("anthropic", "claude-haiku-4-5-20251001")],
)

texto = []
try:
    for pedaco in llm.stream("Escreva um parágrafo sobre jangadas do Ceará."):
        texto.append(pedaco)
        print(pedaco, end="", flush=True)
    print()
except APITimeoutError as e:
    print("\n[stream parou no meio]", e)
    print("recebido até aqui:", "".join(texto))
```

Como funciona:

- Vale em `stream`, `astream`, `stream_complete` e `astream_complete`, a partir do
  segundo pedaço (ou evento). O primeiro é coberto pelo `first_token_timeout`.
- Não há retry nem fallback depois que o texto começou a sair: o erro vai direto
  para quem consome, junto com o que já foi recebido. Em `stream_complete`, o evento
  `done` não chega e a falha vai para a observabilidade como erro.
- O estouro conta como falha no [circuit breaker](#circuit-breaker-1230), então o
  provider que trava no meio passa a ser pulado nas próximas chamadas.
- O prazo de um fallback com `chunk_timeout=` próprio vence; sem um próprio, ele
  herda o do `LLM` principal.
- No async, a espera é cancelada e o stream do provider é fechado. No sync, uma
  thread daemon lê o stream do provider e passa os pedaços por uma fila; ao
  estourar, ou quando você para de consumir, a thread é avisada e fecha o stream no
  próximo pedaço.
- No TypeScript o parâmetro é `chunkTimeoutMs`, em milissegundos, e o stream é
  abortado pelo `AbortSignal`.

## O que mudou na 1.9.0

- Quando todos os candidatos falham, o erro final é enviado à
  [observabilidade](observability.md) como observation `ERROR` (uma vez por chamada,
  não por tentativa).
- `embed`/`aembed` agora têm retry com backoff em erro transitório — mas **sem
  fallback** para outro modelo: vetores de modelos diferentes não são comparáveis
  e corromperiam o índice.
- Recusas e respostas vazias viram erros normalizados que entram no failover (veja
  [Erros](errors.md)); prompt bloqueado por safety no Gemini não é repetido.

## Exemplo

[`examples/fallback_example.py`](https://raw.githubusercontent.com/nerigleston/jangada/master/examples/fallback_example.py) — script executável.
