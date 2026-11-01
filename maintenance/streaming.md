# Manutenção — streaming (`stream`/`astream` e `stream_complete`/`astream_complete`)

## Arquitetura atual

- `stream`/`astream`: só texto (`Iterator[str]`), retry/fallback antes do 1º token.
- `stream_complete`/`astream_complete` (1.12.0): eventos `StreamEvent("text")` e um
  `StreamEvent("done", completion=...)` igual ao `complete` (tool_calls, usage, cost).
  - `Provider.stream_events`/`astream_events` na base: **padrão = chamada normal**
    (`complete`) entregue como 1 texto + done. Nunca perde custo nem tool call.
  - Anthropic: `messages.stream(...)` → `text_stream` + `get_final_message()`, que passa
    pelo mesmo `_completion` (inclui o laço de `pause_turn` de server tools).
  - OpenAI/Azure/DeepSeek (`supports_stream_usage=True`): `chat.completions.create(stream=True)`
    + `openai.lib.streaming.chat.ChatCompletionStreamState` para remontar a resposta
    final → `_completion`. NÃO usar `chat.completions.stream()`: ele exige tools `strict`.
  - Groq/OpenRouter (sem usage no stream) e a Responses API: caem no padrão da base.

## Pesquisar/conferir periodicamente

- [ ] OpenAI: `ChatCompletionStreamState` continua em `openai.lib.streaming.chat` e
  aceita `input_tools` omitido (sem exigir strict)? Mudou o nome/assinatura?
- [ ] OpenAI Responses API: stream com `responses.stream()`/eventos — dá para ligar
  streaming real quando o modelo vai pela Responses (hoje cai no padrão)?
- [ ] Groq e OpenRouter passaram a devolver usage no stream (`stream_options` /
  `usage: {include: true}`)? Se sim, ligar `supports_stream_usage` e testar.
- [ ] Gemini (`generate_content_stream`) e Mistral (`chat.stream`): montar Completion
  final com function calls e usage a partir dos chunks → sair do padrão da base.
- [ ] Anthropic: `get_final_message()` segue devolvendo `usage` com cache
  (`cache_read_input_tokens`/`cache_creation_input_tokens`)?

## Como validar

`tests/test_stream_complete.py` (padrão, retry antes do 1º evento, Anthropic e OpenAI
com chunks reais do SDK, Groq caindo no padrão) e `examples/stream_complete_example.py`.
