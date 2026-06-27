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
  ✅ Já é **tolerante** (`_parse_detections`): se o structured vier vazio, parseia
  o texto cru aceitando chaves alternativas (`objetos`/`items`/lista) e **descarta
  boxes com tamanho ≠ 4** (modelos fracos às vezes localizam a chave / cortam o box).
- Leitor de dimensões é **sem deps** (PNG/JPEG/GIF/BMP/WEBP). Outros formatos →
  `image_size=`.
- **Custo**: `detect_objects`/`adetect_objects` retornam só `list[Detection]`. Para
  custo/uso use `detect_objects_full`/`adetect_objects_full` → `DetectionResult`
  (`.detections` + `.completion`/`.cost`/`.usage`). As versões curtas delegam às
  `*_full`. Ver `maintenance/pricing.md`.

## Como validar

`tests/test_detect.py` (leitura de dimensões, conversão 0–1000→pixels, e2e fake).

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
