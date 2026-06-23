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

## Como validar

`tests/test_audio.py`.

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
