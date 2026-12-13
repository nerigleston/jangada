# Manutenção: Circuit breaker do fallback (`circuit.py`)

Guia interno. Não vai para o repo público de docs.

## O que é

`LLM(..., circuit_breaker=CircuitBreaker(failures=3, cooldown=30))`. Depois de
`failures` falhas seguidas de um candidato (contadas DEPOIS dos retries dele), o
circuito abre e os runners pulam o candidato por `cooldown` segundos. Passado o
cooldown, fica `half_open`: deixa passar chamadas; sucesso fecha, falha reabre na
hora. Todos abertos: `CircuitOpenError` (sem chamar provider), fora de
`TRANSIENT`/`DEFAULT_FAILOVER`.

Origem: item 6 do `tendencias.md` (2026-12-13). Referência de mercado: cooldown de
deployments no Router do LiteLLM (`allowed_fails`, `cooldown_time`) e circuit
breaker de gateways (Portkey, Kong). A semântica da jangada é a clássica (closed,
open, half_open), sem dependência.

## Pontos de injeção (client.py)

Os 8 laços de candidatos usam os mesmos helpers:

- topo do laço: `if self._cb_skip(cand): continue`;
- sucesso: `self._cb_ok(cand)` logo depois que o provider respondeu (no stream,
  depois do 1º token/evento);
- falha: `self._cb_fail(cand, err)` logo após `last = err` (antes do teste de
  `retry_on`, então auth também passa por aqui, mas não conta pelo `count_on`);
- fim: `self._last_or_open(last, cands)` devolve o último erro real ou
  `CircuitOpenError` se todos foram pulados.

Ao criar um runner novo com laço de candidatos, repita os quatro pontos. O breaker
do candidato vence o do `LLM` principal (`_cb_for`). `_clone`/`with_fallback`
compartilham o mesmo objeto (é estado, não config).

`embed`/`aembed` não têm fallback e não usam o breaker.

## Limites conhecidos

- Estado em memória, por processo. Em Lambda/vários workers não é compartilhado.
  Um store plugável (Redis) seria o próximo passo se virar requisito.
- No `half_open` não há trava de "uma chamada de teste por vez": concorrência alta
  pode mandar várias chamadas de teste juntas. Foi escolha para não ficar preso
  num teste que nunca registra resultado.
- Erro fora de `count_on` não zera a contagem (só sucesso zera).

## Paridade TS

`jangada-js/src/circuit.ts` (`CircuitBreaker`, `LLMOptions.circuitBreaker`),
`CircuitOpenError` em `src/errors.ts`. Mesmos padrões (3 falhas, 30 s) e mesma
chave `provider:name`. No TS o cooldown é `cooldownMs` (ms, como `backoffBaseMs`) e
`retry_in` vira `retryInMs`; no Python é `cooldown` em segundos.
