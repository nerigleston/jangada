# Transcrição de áudio — o que checar

**Código:** `transcribe`/`atranscribe` em `providers/*`; `message.py` (`Audio`)

## Pesquisar periodicamente

- [ ] **Quem suporta** (hoje: OpenAI, Groq, Gemini; **Anthropic NÃO**). Reconfirmar
  se a Anthropic passou a aceitar áudio.
- [ ] **Modelos**:
  - OpenAI: `gpt-4o-transcribe`, `gpt-4o-mini-transcribe`, `whisper-1`. https://platform.openai.com/docs/guides/speech-to-text
  - Groq: `whisper-large-v3`, `whisper-large-v3-turbo`. https://console.groq.com/docs/speech-to-text
  - Gemini: multimodal via `generateContent`. https://ai.google.dev/gemini-api/docs/audio
- [ ] **Endpoint** OpenAI/Groq: `audio.transcriptions.create` (file = name,bytes,mime).
- [ ] Formatos e limite de tamanho (OpenAI/Groq ~25MB; Gemini inline ~20MB).

## Pontos sensíveis

- É capacidade **opcional** (default na base levanta `UnsupportedError`).
- Sem injetar params de geração — usa `language`/`prompt`/`response_format` via `**opts`.
- Gemini transcreve via prompt + `Part.from_bytes` (não tem endpoint dedicado).
- **Custo por minuto**: Whisper/gpt-4o-transcribe são cobrados por minuto de áudio
  (não por token). O custo só sai se o `usage` tiver `audio_seconds` — os adapters
  OpenAI/Groq leem a `duration` do response (**precisa** `response_format=
  "verbose_json"`) ou usam o `AudioPart.duration` que o usuário informar. Sem
  duração, `cost=None`. Preços ficam em `_AUDIO_PRICES` no `pricing.py` (ver
  `maintenance/pricing.md`). Gemini (multimodal) já sai por tokens.

## Oportunidades (verificado 2026-06-28 via Context7 `/openai/openai-python`)

- `audio.transcriptions.create` ganhou params novos: `stream=True` (transcrição em
  streaming), `chunking_strategy`, `include=["logprobs"]` e diarização
  (`known_speaker_names`/`known_speaker_references`). Não aplicados — passam via
  `**opts` se o usuário quiser; avaliar expor `stream` de transcrição como feature.

## Como validar

`tests/test_audio.py`.

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
