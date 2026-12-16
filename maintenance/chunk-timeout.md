# Manutenção: prazo entre pedaços do stream (`chunk_timeout`)

Guia interno. Não vai para o repo público de docs.

## O que é

`LLM(..., chunk_timeout=10)` (segundos). Nos quatro runners de stream (`stream`,
`astream`, `stream_complete`, `astream_complete`), depois do 1º pedaço ou evento, se
o próximo não chega no prazo, o stream termina com `APITimeoutError` para quem
consome. Não há retry nem fallback (o texto já saiu). O estouro conta no circuit
breaker (`_chunk_stall` chama `_cb_fail`) e vai ao debug; nos `*_complete` também
vira observation de erro (`_report_error`). O prazo do candidato vence o do `LLM`
principal (`_ct`). O erro leva `chunk_stall = True` para distinguir de um
`APITimeoutError` vindo do SDK.

Origem: rotina de tendências de 2026-12-16. Referência: `timeout: { chunkMs }` do
`streamText` no AI SDK 7, um timer que reinicia a cada pedaço de conteúdo e aborta
a chamada quando o conteúdo para ([AI SDK settings](https://ai-sdk.dev/docs/ai-sdk-core/settings)).
Complementa o `first_token_timeout` (1.25.0, ver `first-token-timeout.md`).

## Como está implementado (client.py)

- `_iter_within(gen, timeout, cand)` (sync): uma thread daemon (com
  `contextvars.copy_context()`) itera o gerador do adapter e põe cada pedaço numa
  `queue.SimpleQueue`; quem consome faz `fila.get(timeout=...)`. Ao estourar, ou
  quando quem consome para (`finally` do gerador de consumo), um `threading.Event`
  avisa a thread, que sai do laço no próximo pedaço e chama `gen.close()`. Sem
  prazo, devolve o próprio gerador (nenhuma thread).
- `_aiter_within(agen, timeout, cand)` (async): `asyncio.wait_for(agen.__anext__())`
  a cada pedaço. O cancelamento entra no gerador do adapter e fecha o stream do SDK.
- Diferença do AI SDK: lá só pedaço de conteúdo reinicia o timer (metadata e deltas
  vazios não). Aqui qualquer pedaço ou evento que o adapter emite conta, porque os
  adapters da jangada já só emitem texto/eventos com conteúdo.

## Paridade TS

`jangada-js/src/client.ts`: `LLMOptions.chunkTimeoutMs` (ms). O helper
`streamDeadline(cand, signal)` (antes `firstTokenDeadline`) devolve `race(it)` para o
1º pedaço e `next(it)` para os seguintes; os dois compartilham o `AbortController`
somado ao signal do usuário. Ao estourar, rejeita com `APITimeoutError` marcado com
o símbolo interno `CHUNK_STALL`, aborta o signal e chama `it.return()` sem `await`.

## O que conferir ao atualizar

- Ao criar um runner novo de stream, passe o resto do stream por `_iter_within`/
  `_aiter_within` (Python) e use `prazo.next(it)` (TS).
- Se algum SDK passar a expor "read timeout" por pedaço nativo, avaliar usar no
  adapter em vez da thread.
