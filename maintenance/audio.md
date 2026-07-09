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

## ⚠️ `verbose_json` só no whisper-1 (fonte da duração p/ custo)

Verificado 2026-07-02 via Context7 `/openai/openai-python`: `response_format=
"verbose_json"` (que traz `duration`, usada para custo por minuto) **só é aceito
pelo `whisper-1`**. `gpt-4o-transcribe`/`gpt-4o-mini-transcribe` aceitam **apenas**
`response_format="json"` (o novo `gpt-4o-transcribe-diarize` aceita `diarized_json`).
Ou seja: com os modelos gpt-4o-*, a duração/custo depende do `AudioPart.duration`
informado pelo usuário — sem ela, `cost=None`. O código já é robusto a isso (cai
para `AudioPart.duration`/`cost=None`), então é só nuance de documentação, sem
mudança de código.

## Como validar

`tests/test_audio.py`.

---
_Última verificação: 2026-07-09 (Context7 `/openai/openai-python`; WebSearch Groq).
Shapes e modelos reconfirmados sem mudança: `audio.transcriptions.create`,
`verbose_json` só no `whisper-1` (gpt-4o-* só `json`), Groq `whisper-large-v3`/
`-turbo`. Sem alteração de código. Pendência de doc (não verificada na fonte oficial
nesta rodada): o Groq paid tier pode aceitar arquivos maiores (~100MB via URL) — a
linha "OpenAI/Groq ~25MB" pode estar defasada; confirmar em console.groq.com/docs
antes de mudar. Reverifique modelos, preços, endpoints e SDK na próxima manutenção._
