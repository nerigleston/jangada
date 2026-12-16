# Manutenção: prazo para o 1º pedaço do stream (`first_token_timeout`)

Guia interno. Não vai para o repo público de docs.

## O que é

`LLM(..., first_token_timeout=3)` (segundos). Nos quatro runners de stream
(`stream`, `astream`, `stream_complete`, `astream_complete`), se o primeiro pedaço
ou evento não chega no prazo, a tentativa vira `APITimeoutError` (categoria
`timeout`, em `TRANSIENT` e `DEFAULT_FAILOVER`) e segue o retry/fallback de sempre.
O prazo do candidato vence o do `LLM` principal (`_ftt`). Conta no circuit breaker.

Origem: rotina de tendências de 2026-12-15. Referência: `stream_ttft_timeout` do
LiteLLM 1.114.0-rc.1 (09/12/2026), que limita o tempo até o primeiro pedaço e
dispara fallback ([release notes](https://docs.litellm.ai/release_notes/v1.114.0rc1/v1-114-0-rc-1.md)).

## Como está implementado (client.py)

- `_next_within(gen, timeout, cand)` (sync): roda `next(gen)` numa thread daemon com
  `contextvars.copy_context()` e espera com `threading.Event.wait(timeout)`. Ao
  estourar, o gerador fica abandonado; não dá para fechar um gerador que está
  rodando em outra thread. A thread termina quando o SDK desistir (timeout dele).
  Sem prazo, chama `next(gen)` direto (nenhuma thread).
- `_anext_within(agen, timeout, cand)` (async): `asyncio.wait_for(agen.__anext__())`.
  O cancelamento entra no gerador do adapter e fecha o stream do SDK.
- O prazo NÃO vale depois do 1º pedaço. O prazo entre pedaços é o `chunk_timeout`
  (1.26.0), documentado em `chunk-timeout.md`.

Ao criar um runner novo de stream, troque o `next(...)`/`__anext__()` do 1º pedaço
pelos helpers.

## Paridade TS

`jangada-js/src/client.ts`: `LLMOptions.firstTokenTimeoutMs` (ms, como
`backoffBaseMs`/`cooldownMs`) e `firstTokenDeadline(cand, signal)`. No TS a tentativa
recebe `AbortSignal.any([signal do usuário, signal do prazo])`. Desde a 1.13.0 o
helper se chama `streamDeadline` e também serve o `chunkTimeoutMs`; ao estourar, o prazo
rejeita primeiro com `APITimeoutError`, depois aborta o signal (o SDK fecha a
conexão) e chama `it.return()` sem `await`. O abort do usuário continua subindo o
`signal.reason` dele (o `toLLMError` só olha o signal do usuário).

## O que conferir ao atualizar

- Se algum SDK passar a expor "timeout do primeiro byte" nativo, avaliar usar no
  adapter em vez da thread (hoje nenhum dos SDKs suportados tem).
- `classify()` precisa continuar mandando `APITimeoutError` (LLMError) intacto.
