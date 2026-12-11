# Agent Skills (`SKILL.md`)

Uma *skill* é uma pasta com instruções especializadas que o agente carrega só
quando precisa. O formato é a especificação aberta
[Agent Skills](https://agentskills.io/specification): um arquivo `SKILL.md` com
frontmatter YAML (`name` e `description`) seguido das instruções em Markdown,
mais arquivos opcionais (`references/`, `scripts/`, `assets/`). As mesmas pastas
funcionam em outras ferramentas que adotam o formato.

Disponível a partir da 1.21.0 (Python) e da 1.8.0 (`jangada-ai` no npm).

## Como funciona

O carregamento é progressivo, para não gastar contexto com o que não vai ser usado:

1. O modelo vê só o **nome e a descrição** de cada skill, no system prompt do agente.
2. Quando a tarefa combina com uma skill, ele chama a tool `load_skill(name)` e
   recebe as instruções completas do `SKILL.md` e a lista de arquivos da pasta.
3. Se as instruções citam um arquivo, ele chama `load_skill(name, file="references/x.md")`.

A jangada só **lê** arquivos de texto de dentro da pasta da skill. Ela nunca
executa os scripts da skill, e caminhos que saem da pasta (`../`, caminho
absoluto) são recusados.

## Estrutura de uma skill

```
skills/
└── nota-fiscal/
    ├── SKILL.md
    └── references/
        └── cfop.md
```

`skills/nota-fiscal/SKILL.md`:

```markdown
---
name: nota-fiscal
description: Confere notas fiscais eletrônicas (NF-e). Use quando o usuário mandar uma NF-e ou perguntar sobre CFOP.
license: MIT
metadata:
  author: minha-empresa
  version: "1.0"
---
# Conferência de NF-e

1. Confira se o CNPJ do emitente tem 14 dígitos.
2. Confira o CFOP de cada item na [tabela](references/cfop.md).
3. Responda com uma lista de pendências, ou "NF-e sem pendências".
```

Regras do formato, validadas ao carregar:

- `name`: 1 a 64 caracteres, letras minúsculas, números e hífens, sem hífen no
  início, no fim ou repetido. Precisa ser igual ao nome da pasta.
- `description`: obrigatória, até 1024 caracteres. Diga o que a skill faz e
  quando usar: é só isso que o modelo vê antes de decidir.
- Opcionais: `license`, `compatibility`, `metadata` (mapa de texto) e
  `allowed-tools`. A jangada lê esses campos e os guarda no objeto `Skill`, mas
  não aplica `allowed-tools`.

## Com o `Agent`

```python
from jangada_ai import LLM, Agent

agente = Agent(
    LLM("openai", "gpt-4o-mini"),
    role="Assistente fiscal",
    skills="./skills",          # pasta com várias skills, ou a pasta de uma skill
)
res = agente.run("Confira esta NF-e: emitente 12.345.678/0001-90, item com CFOP 5102.")
print(res.text)

# o que o modelo carregou
for passo in res.tool_trace:
    print(passo["call"].name, passo["call"].args)
```

`skills=` aceita um caminho, uma lista de caminhos ou objetos `Skill`. A tool
`load_skill` entra junto com as suas `tools=` e funciona no `run`, no `arun` e
no `astream`.

## Carregar e montar skills à mão

```python
from jangada_ai import Skill, load_skills

skills = load_skills("./skills")                 # todas as subpastas com SKILL.md
uma = Skill.from_dir("./skills/nota-fiscal")     # uma pasta
print(uma.name, uma.description, uma.metadata)
print(uma.list_files())                          # ['references/cfop.md']
print(uma.read_file("references/cfop.md"))

# skill sem pasta, com arquivos em memória
memoria = Skill.from_markdown(
    open("./skills/nota-fiscal/SKILL.md", encoding="utf-8").read(),
    files={"references/cfop.md": "5102: venda de mercadoria"},
)
```

Nomes repetidos, `name` diferente do nome da pasta e frontmatter inválido
levantam `ValueError`.

## Sem o `Agent` (loop próprio com `complete`)

`skills_prompt()` gera o trecho de system prompt e `skill_tool()` devolve a
função `load_skill`. Use os dois no seu próprio loop de tool calling:

```python
from jangada_ai import LLM, Message, load_skills, skill_tool, skills_prompt

skills = load_skills("./skills")
load_skill = skill_tool(skills)
llm = LLM("anthropic", "claude-sonnet-4-6")

historico = [Message("user", "Qual o CFOP de venda dentro do estado?")]
for _ in range(5):
    comp = llm.complete(None, history=historico, system=skills_prompt(skills),
                        tools=[load_skill])
    if not comp.tool_calls:
        break
    historico.append(comp.assistant_message())
    historico.append(Message.tool_results(
        *[c.result(load_skill(**c.args)) for c in comp.tool_calls]
    ))
print(comp.text)
```

## JavaScript / TypeScript

No npm o núcleo não lê disco (roda em edge), então as pastas são lidas por
`loadSkills()` de `jangada-ai/node`. Em edge, monte com `Skill.fromMarkdown()` e
passe os arquivos em `files`.

```ts
import { Agent, LLM } from "jangada-ai";
import { loadSkills } from "jangada-ai/node";

const skills = await loadSkills("./skills");
const agente = new Agent(new LLM("openai", "gpt-4o-mini"), {
  role: "Assistente fiscal",
  skills,
});
const r = await agente.run("Confira esta NF-e: item com CFOP 5102.");
console.log(r.text, r.toolTrace);
```

`skillsPrompt(skills)` e `skillTool(skills)` existem com o mesmo papel do Python.

## Limites

- Arquivos maiores que 100 mil caracteres são truncados na leitura.
- A lista de arquivos de uma skill vai até 200 itens; arquivos e pastas que
  começam com `.` ficam de fora.
- Arquivo que não é texto UTF-8 volta como erro de tool.
- O parser de frontmatter cobre o que a spec usa (escalares, aspas, blocos `|`
  e `>`, o mapa `metadata`), não YAML completo.

Veja também [Agentes e times](agents.md) e [Tools](tools.md).
