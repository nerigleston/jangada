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
