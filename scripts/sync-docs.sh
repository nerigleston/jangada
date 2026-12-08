#!/usr/bin/env bash
# Sincroniza a documentação deste repo (privado) com o repo PÚBLICO jangada-docs.
#
# O que faz:
#   1. Copia docs/*.md + llms.txt para um clone de nerigleston/jangada-docs.
#   2. Reaponta os links raw/blob de jangada/master -> jangada-docs/main.
#   3. Remove links para arquivos de CÓDIGO (privados): vira texto simples.
#   4. Regenera llms-full.txt a partir dos docs já corrigidos.
#   5. Commita e dá push em jangada-docs (branch main).
#
# Rode a partir da raiz deste repositório: bash scripts/sync-docs.sh
set -euo pipefail
export COPYFILE_DISABLE=1   # evita arquivos AppleDouble ._* em volume externo

SRC="$(git rev-parse --show-toplevel)"
WORK="$(mktemp -d)/jangada-docs"

# Ordem canônica dos docs no llms-full.txt (fonte única para os dois repos).
DOCS_ORDER="getting-started javascript \
tutorial-primeiros-passos tutorial-extracao-estruturada tutorial-rag tutorial-agente-mcp \
providers capabilities llm-openai llm-groq llm-gemini llm-anthropic llm-ollama \
parameters structured-output tools native-tools mcp vision detect stepback audio documents rag \
streaming retry-fallback cost cache observability errors flows agents interactions guardrails debug extending best-practices"

# Regenera o llms-full.txt do REPO DE CÓDIGO (evita defasagem com o público).
# Você commita esse arquivo no fluxo normal de docs.
{
  echo "# jangada — documentação completa (llms-full.txt)"
  echo
  echo "> Camada fina e adaptável sobre os SDKs oficiais de LLM (Anthropic, OpenAI,"
  echo "> Groq, Gemini, Mistral, Ollama...). Troque provider/model/api_key sem mudar o resto do código."
  echo "> Este arquivo concatena toda a documentação de docs/ para consumo em um"
  echo "> único fetch. Instalação: pip install jangada-ai (importa-se como import jangada_ai)."
  echo
  echo "Fonte: https://github.com/nerigleston/jangada — índice curto em llms.txt."
  echo "Desenvolvido e mantido por Neri Filho: https://nerifilho.com.br"
  for f in $DOCS_ORDER; do echo; echo "---"; echo; cat "$SRC/docs/$f.md"; done
} > "$SRC/llms-full.txt"

git clone -q git@github.com:nerigleston/jangada-docs.git "$WORK"
mkdir -p "$WORK/docs" "$WORK/examples"
cp "$SRC"/docs/*.md "$WORK/docs/"
cp "$SRC"/llms.txt "$WORK/llms.txt"
# espelha os exemplos (referência pública). Limpa removidos e ignora AppleDouble.
rm -f "$WORK"/examples/*.py
cp "$SRC"/examples/*.py "$WORK/examples/"
# subpastas: cookbook (receitas) e notebooks (Colab)
mkdir -p "$WORK/examples/cookbook" "$WORK/examples/notebooks"
rm -f "$WORK"/examples/cookbook/* "$WORK"/examples/notebooks/*
cp "$SRC"/examples/cookbook/*.py "$SRC"/examples/cookbook/*.md "$WORK/examples/cookbook/"
cp "$SRC"/examples/notebooks/*.ipynb "$WORK/examples/notebooks/"
# nas receitas/notebook, reaponta links de código privado -> repo público
sed -i '' \
  -e 's#nerigleston/jangada/blob/master/#nerigleston/jangada-docs/blob/main/#g' \
  -e 's#nerigleston/jangada/tree/master/#nerigleston/jangada-docs/tree/main/#g' \
  "$WORK"/examples/cookbook/*.md "$WORK"/examples/notebooks/*.ipynb 2>/dev/null || true

cd "$WORK"

# 2) reaponta links de documentação para o repo público
sed -i '' \
  -e 's#nerigleston/jangada/master/docs/#nerigleston/jangada-docs/main/docs/#g' \
  -e 's#nerigleston/jangada/master/examples/#nerigleston/jangada-docs/main/examples/#g' \
  -e 's#nerigleston/jangada/master/llms-full.txt#nerigleston/jangada-docs/main/llms-full.txt#g' \
  -e 's#nerigleston/jangada/blob/master/#nerigleston/jangada-docs/blob/main/#g' \
  -e 's#nerigleston/jangada/tree/master/#nerigleston/jangada-docs/tree/main/#g' \
  llms.txt docs/*.md

# 3) remove links para arquivos de código (não existem no repo público)
sed -i '' 's#\[`tests/conftest.py`\](https://github.com/nerigleston/jangada/blob/master/tests/conftest.py)#o módulo `tests/conftest.py` do pacote#g' docs/extending.md
sed -i '' 's#\[`examples/graph_example.py`\](https://github.com/nerigleston/jangada/blob/master/examples/graph_example.py)#os exemplos do pacote (`examples/graph_example.py`)#g' docs/flows.md

# 3b) sanitiza o llms.txt: remapeia README/repo e remove links de código privado
sed -i '' \
  -e 's#nerigleston/jangada/master/README.md#nerigleston/jangada-docs/main/README.md#g' \
  -e 's#(https://github.com/nerigleston/jangada)#(https://github.com/nerigleston/jangada-docs)#g' \
  llms.txt
sed -i '' \
  -e '/master\/CLAUDE.md/d' \
  -e '/tree\/master\/examples/d' \
  -e '/tree\/master\/tests/d' \
  -e '/providers\/openai_compat.py/d' \
  llms.txt

# 4) regenera llms-full.txt
{
  echo "# jangada — documentação completa (llms-full.txt)"
  echo
  echo "> Camada fina e adaptável sobre os SDKs oficiais de LLM (Anthropic, OpenAI,"
  echo "> Groq, Gemini, Mistral, Ollama...). Troque provider/model/api_key sem mudar o resto do código."
  echo "> Este arquivo concatena toda a documentação de docs/ para consumo em um"
  echo "> único fetch. Instalação: pip install jangada-ai (importa-se como import jangada_ai)."
  echo
  echo "Pacote no PyPI: https://pypi.org/project/jangada-ai/ — índice curto em llms.txt."
  echo "Desenvolvido e mantido por Neri Filho: https://nerifilho.com.br"
  for f in $DOCS_ORDER; do echo; echo "---"; echo; cat "docs/$f.md"; done
} > llms-full.txt

# 5) commita e publica se houve mudança
if [[ -n "$(git status --porcelain)" ]]; then
  git add -A
  git commit -q -m "docs: sync a partir do repositório de código"
  git push -q origin main
  echo "jangada-docs atualizado e publicado."
else
  echo "Nada a sincronizar — jangada-docs já está atualizado."
fi
