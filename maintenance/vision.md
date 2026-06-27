# Vision — o que checar

**Código:** tradução de `ImagePart` em cada adapter; `message.py` (`Image`)

## Pesquisar periodicamente

- [ ] Formato de imagem por provider:
  - OpenAI/Groq: `image_url` com data URI. https://platform.openai.com/docs/guides/vision
  - Anthropic: bloco `image` / `source` base64. https://docs.claude.com/en/docs/build-with-claude/vision
  - Gemini: `types.Part.from_bytes`. https://ai.google.dev/gemini-api/docs/image-understanding
- [ ] Limites (tamanho/resolução/formatos aceitos) e quais modelos têm visão.
- [ ] **Groq**: vision depende do modelo (família Llama vision) — reconfirmar.

## Pontos sensíveis

- Só bytes circulam (`Image.from_path/bytes/base64`). Sem URLs remotas no core.
- **`images=` rotulado**: além de `str`/`ImagePart`, `client._messages` aceita
  tuplas `(rótulo, imagem)` e intercala `TextPart(rótulo)+imagem` na ordem dada
  (rotular recortes sem montar `Message` à mão). Cobre o caso comum; ordem total
  ainda via `Message`/`history`.

## Como validar

`tests/test_adapters.py` (vision vira o formato nativo correto por provider) e
`tests/test_client_files.py` (`images=` rotulado/misto).

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
