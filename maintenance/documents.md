# Documentos (docx/pdf/csv/xlsx) — o que checar

**Código:** `jangada_ai/files.py` (`Document`/`to_part`)
**Deps:** extra `jangada[files]` = `pypdf`, `python-docx`, `openpyxl` (import preguiçoso)

## Pesquisar periodicamente

- [ ] APIs das libs de extração (mudanças quebram os extractors):
  - pypdf: `PdfReader().pages[i].extract_text()`. https://pypdf.readthedocs.io
  - python-docx: `Document().paragraphs/tables`. https://python-docx.readthedocs.io
  - openpyxl: `load_workbook(read_only, data_only).worksheets`. https://openpyxl.readthedocs.io
- [ ] Versões mínimas no `pyproject.toml` (extra `files`).

## Pontos sensíveis

- Regra padrão `mode="auto"`: **extrai texto, não usa vision**. PDF escaneado
  (sem camada de texto) → `DocumentError` sugerindo `mode="vision"` (nunca bloco vazio).
- xlsx percorre **todas as abas**. csv detecta delimitador.
- Conversão acontece **na fronteira do client** (`to_part`) — adapters não veem
  formato de documento (invariante de tipos).

## Como validar

`tests/test_files.py` (fixtures geram xlsx/docx/pdf em memória).

---
_Última verificação: jun/2026 (busca web/context7). Reverifique modelos, preços, endpoints, headers e versões de SDK na próxima manutenção — ver CLAUDE.md._
