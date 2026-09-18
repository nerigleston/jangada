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
)
```

Os erros são normalizados (com `status_code`) — veja [Erros](errors.md). Para o
custo agregado entre candidatos, veja [Custo e tokens](cost.md).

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
