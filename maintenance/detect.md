# Detecção de objetos — o que checar

**Código:** `jangada_ai/detect.py`

## Pesquisar periodicamente

- [ ] **Formato de bounding box do Gemini** (a referência): `box_2d`
  `[ymin, xmin, ymax, xmax]` normalizado **0–1000**. Confirmar se mudou.
  https://ai.google.dev/gemini-api/docs/image-understanding#object-detection
- [ ] Modelos com melhor detecção (Gemini é o mais preciso por treino nesse formato).
- [ ] Se outros providers ganharam detecção nativa (hoje é vision+structured genérico).

## Pontos sensíveis

- É **vision + structured output** por baixo — depende do schema (`objects: [...]`).
  Modelos fracos podem devolver chave localizada (ex.: `objetos`) ou box com
  tamanho ≠ 4 → o parse fica vazio. Avaliar tornar mais tolerante.
- Leitor de dimensões é **sem deps** (PNG/JPEG/GIF/BMP/WEBP). Outros formatos →
  `image_size=`.

## Como validar

`tests/test_detect.py` (leitura de dimensões, conversão 0–1000→pixels, e2e fake).
