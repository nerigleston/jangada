# Tools (function calling)

O modelo pode pedir para chamar **ferramentas** (funções). A API é de **baixo
nível**: o `complete()` devolve as chamadas pedidas em `Completion.tool_calls`,
**você executa** e reenvia o resultado. Suportado em **OpenAI, Groq, Anthropic
e Gemini** — a mesma interface nos quatro.

```python
from jangada_ai import LLM, Message

def get_weather(city: str, units: str = "metric") -> str:
    """Retorna o clima atual de uma cidade."""
    return "25°C, ensolarado"

llm = LLM("openai", "gpt-4o-mini")

# 1) o modelo decide chamar a ferramenta
comp = llm.complete("Como está o tempo em Recife?", tools=[get_weather])

# 2) você executa cada chamada e monta os resultados
results = []
for call in comp.tool_calls:        # call.name, call.args (dict)
    saida = get_weather(**call.args)
    results.append(call.result(saida))

# 3) reenvia: histórico = pergunta + resposta-com-tool-calls + resultados
comp2 = llm.complete(
    "Como está o tempo em Recife?",
    history=[comp.assistant_message(), Message.tool_results(*results)],
    tools=[get_weather],
)
print(comp2.text)
```

## Definindo ferramentas

`tools=[...]` aceita:

- **função Python** — o schema sai da assinatura (type hints) + docstring;
- **modelo Pydantic** — vira o schema dos argumentos;
- **dict** `{"name", "description", "parameters"}` (JSON Schema) já pronto;
- um **`Tool`** (via `to_tool(...)`).

`tool_choice` controla a escolha: `"auto"` (padrão), `"none"`, `"required"`, ou
o **nome** de uma ferramenta para forçá-la.

## Uma tool call por vez (`parallel_tool_calls`)

Por padrão o modelo pode pedir várias tools na mesma resposta. Quando uma
ferramenta depende do resultado da outra (buscar o cliente e depois o pedido
dele, por exemplo), passe `parallel_tool_calls=False`: o modelo pede no máximo
uma tool call por resposta. `None` (padrão) mantém o comportamento do provider.

```python
from jangada_ai import LLM

def buscar_cliente(nome: str) -> str:
    """Retorna o id do cliente pelo nome."""
    return "c-42"

def pedidos_do_cliente(cliente_id: str) -> str:
    """Lista os pedidos de um cliente pelo id."""
    return "pedido 1001: entregue"

llm = LLM("openai", "gpt-4o-mini")
comp = llm.complete(
    "Qual o status do último pedido da Maria?",
    tools=[buscar_cliente, pedidos_do_cliente],
    parallel_tool_calls=False,
)
print(len(comp.tool_calls))  # no máximo 1
```

Vale em `complete`, `acomplete`, `stream_complete` e `astream_complete`, no
`Agent(..., parallel_tool_calls=False)` e no `run_agent(..., parallel_tool_calls=False)`.
Sem `tools`, o parâmetro é ignorado. Tradução por provider:

| Provider | O que vai na API |
|----------|------------------|
| OpenAI, Azure, Groq, OpenRouter, DeepSeek, OmniRoute | `parallel_tool_calls` (chat.completions e Responses API) |
| Anthropic | `tool_choice.disable_parallel_tool_use=True` (com `tool_choice="none"` nada muda) |
| Mistral | `parallel_tool_calls` no `chat.complete`; descartado na Conversations API |
| Gemini, Vertex, Bedrock, Ollama | descartado (a API não tem controle equivalente) |

`True` só vai explícito para os providers que têm o campo no topo; na Anthropic
o padrão já é paralelo, então nada é enviado.

## Args sempre válidos no schema (`strict`)

Sem strict, o modelo às vezes manda `"dois"` ou `"2"` num campo `integer`, ou
esquece um campo obrigatório. Com `strict=True` na ferramenta, o provider usa
decodificação restrita e os argumentos da tool call seguem o JSON Schema à risca.

```python
from jangada_ai import LLM, to_tool

def reservar(destino: str, passageiros: int) -> str:
    """Reserva um voo."""
    return f"reserva para {passageiros} em {destino}"

llm = LLM("anthropic", "claude-opus-4-8")
comp = llm.complete(
    "Reserve um voo para Recife para duas pessoas.",
    tools=[to_tool(reservar, strict=True)],
)
for call in comp.tool_calls:
    print(call.name, call.args)  # {"destino": "Recife", "passageiros": 2}
```

`to_tool(spec, strict=True)` aceita função, modelo Pydantic, dict ou `Tool`.
Num dict, a chave `"strict": True` faz o mesmo; num `Tool`, o campo `strict`.
`None` (padrão) mantém o comportamento do provider e `False` vai explícito.
A lib ajusta o schema ao que cada API exige (`additionalProperties: false` em
todo objeto). Funciona igual no `Agent(tools=[to_tool(f, strict=True)])`.

| Provider | O que vai na API |
|----------|------------------|
| Anthropic | `strict: true` na tool; campos opcionais seguem opcionais |
| OpenAI, Azure, OpenRouter | `function.strict` (chat.completions) e `strict` (Responses API); todas as propriedades entram em `required` |
| Mistral | `function.strict` (chat e Conversations API); todas as propriedades entram em `required` |
| Groq, DeepSeek, OmniRoute, Gemini, Vertex, Bedrock, Ollama | descartado (sem o campo, ou só em endpoint beta) |

Na OpenAI e na Mistral o strict exige todas as propriedades em `required`: um
parâmetro com valor padrão passa a ser sempre enviado pelo modelo.

## Exemplos de entrada (`input_examples`)

Para tool com formato chato (datas, códigos, objetos aninhados, parâmetros
opcionais), dois ou três exemplos de argumentos ensinam o modelo mais do que
uma descrição longa. Passe `input_examples=` com uma lista de dicts, cada um
com os argumentos de uma chamada válida.

```python
from jangada_ai import LLM, to_tool

def agendar(paciente: str, data: str, turno: str = "manha") -> str:
    """Agenda uma consulta. `data` no formato AAAA-MM-DD."""
    return f"consulta de {paciente} em {data} ({turno})"

ferramenta = to_tool(agendar, input_examples=[
    {"paciente": "Ana Souza", "data": "2026-12-15"},
    {"paciente": "João Lima", "data": "2027-01-08", "turno": "tarde"},
])

llm = LLM("anthropic", "claude-opus-4-8")
comp = llm.complete("Marque a Maria Alves para dia 20 de dezembro à tarde.",
                    tools=[ferramenta])
for call in comp.tool_calls:
    print(call.name, call.args)  # {"paciente": "Maria Alves", "data": "2026-12-20", "turno": "tarde"}
```

`to_tool(spec, input_examples=[...])` aceita função, modelo Pydantic, dict ou
`Tool`, e combina com `strict=True`. Num dict, a chave `"input_examples"` faz o
mesmo; num `Tool`, o campo `input_examples`. Cada exemplo precisa seguir o
schema da tool: a Anthropic devolve 400 para exemplo inválido. Cada exemplo
custa tokens de entrada (uns 100 por exemplo simples), então dois ou três
bastam. Funciona igual no `Agent(tools=[...])`.

| Provider | O que vai na API |
|----------|------------------|
| Anthropic | campo nativo `input_examples` na tool; a descrição fica intacta |
| OpenAI, Azure, OpenRouter, Groq, DeepSeek, OmniRoute, Mistral, Gemini, Vertex, Bedrock, Ollama | os exemplos entram no fim da `description`, um JSON por linha, depois de `Exemplos de entrada:` |

Sem exemplos (padrão), nada muda na definição da tool.

## Peças

- `Completion.tool_calls`: lista de `ToolCall(id, name, args)`. Cada call também
  carrega um `metadata: dict` opaco — dados específicos do provider que a lib
  apenas preserva (não interpreta) e propaga de volta no histórico. É o que
  mantém, por exemplo, o `thought_signature` do Gemini 3.x vivo entre rodadas;
  você normalmente não precisa tocar nele.
- `comp.assistant_message()`: reconstrói a mensagem do assistant (texto + tool
  calls, incluindo o `metadata` de cada call) para o histórico.
- `call.result(saida)`: cria o `ToolResultPart` correspondente.
- `Message.tool_results(*parts)`: empacota os resultados numa mensagem.

## Ferramentas pré-prontas

A jangada traz tools prontas em `jangada_ai.prebuilt`:

```python
from jangada_ai.prebuilt import tavily_search   # busca na web (Tavily)

llm.complete("Qual a cotação do dólar hoje?", tools=[tavily_search])
# execute: tavily_search(**call.args)  (precisa de TAVILY_API_KEY no ambiente)
```

**Sem dependência e sem chave:**

| Tool | O que faz |
|------|-----------|
| `calculator` | avalia expressões aritméticas (seguro, via `ast`) |
| `current_datetime` | data/hora atuais (fuso IANA) |
| `fetch_url` | baixa uma página e devolve o texto legível (bloqueia rede interna por padrão) |
| `wikipedia_search` | resumo da Wikipedia (sem chave) |
| `http_request` | requisição HTTP genérica (GET/POST/...; bloqueia rede interna por padrão) |

**Com chave (lê do ambiente, ou passe `api_key=`):**

| Tool | Chave |
|------|-------|
| `tavily_search` | `TAVILY_API_KEY` (ou `tavily_tool(api_key=...)`) |
| `brave_search` | `BRAVE_API_KEY` |
| `openweather` | `OPENWEATHER_API_KEY` |

> Parâmetros **keyword-only** (após `*`, como `api_key`/`timeout`) são config de
> runtime e **não** aparecem no schema que o modelo vê.

### Conectores Brasil (`jangada_ai.prebuilt.br`)

Serviços brasileiros muito usados, **sem dependência e sem chave**:

```python
from jangada_ai.prebuilt import consultar_cep, validar_cpf

llm.complete("O CEP 01310-100 é de qual cidade?", tools=[consultar_cep])
```

| Tool | O que faz |
|------|-----------|
| `validar_cpf` / `validar_cnpj` / `validar_documento` | valida dígitos verificadores (texto pro modelo); `validar_documento` detecta o tipo pelo nº de dígitos |
| `cpf_valido` / `cnpj_valido` | mesma validação, mas devolve `bool` (uso de biblioteca, não como tool) |
| `formatar_cpf` / `formatar_cnpj` | formata dígitos como `000.000.000-00` / `00.000.000/0000-00` |
| `consultar_cep` | endereço + coordenadas de um CEP ([BrasilAPI](https://brasilapi.com.br)) |
| `consultar_cnpj` | cadastro na Receita (razão social, situação, CNAE, endereço, sócios) — diferente de `validar_cnpj`, que só confere os dígitos |
| `consultar_banco` | banco por código de compensação ou por nome |
| `feriados_nacionais` | feriados nacionais de um ano |
| `consultar_ddd` | UF e cidades atendidas por um DDD |
| `taxas_juros` | SELIC/CDI/IPCA e demais índices oficiais |

As consultas de rede (`consultar_*`, `feriados_nacionais`, `taxas_juros`) usam a
[BrasilAPI](https://brasilapi.com.br) (pública, sem autenticação); a validação de
CPF/CNPJ é local (algoritmo puro, sem rede).

As tools que chamam API externa tratam **todos os casos de resposta**: rate
limit (429, respeitando `Retry-After`), auth (401/403), 404, 5xx, timeout/
conexão e corpo não-JSON. Erros transitórios (429/5xx/timeout) têm **retry leve
com backoff**; ao esgotar, a tool **devolve uma mensagem de erro como texto**
(em vez de levantar exceção), para o modelo decidir o que fazer.

Veja também [Structured output](structured-output.md) (que no Anthropic já usa
tool-forcing por baixo) e [Observabilidade](observability.md) (as tool calls
aparecem no trace).

## O que mudou na 1.9.0

- **Tipos de parâmetro.** `int | None` (sintaxe do Python 3.10+) vira o tipo
  opcional correto no schema também no Python 3.10–3.13; `Union` de vários tipos
  vira `anyOf`; um parâmetro anotado com um `BaseModel` do Pydantic vira o schema
  do modelo, e `jangada_ai.coerce_args(fn, args)` converte o dict recebido na
  instância (o `Agent` já faz isso sozinho). Anotações que não resolvem (forward
  ref quebrada) não derrubam mais a função inteira.
- **Argumentos com JSON inválido** não viram `{}` em silêncio: o `ToolCall` traz
  `metadata["raw_arguments"]` e `metadata["args_error"] = True`.
- **Tools nativas** (web search, code execution…) entram na mesma lista `tools=`
  — veja [Tools nativas](native-tools.md).

### Ferramentas prontas mais seguras

- **`fetch_url` / `http_request` bloqueiam rede interna por padrão.** Só `http`/
  `https`; o host é resolvido e loopback, rede privada, link-local (inclui o
  metadata da nuvem, `169.254.169.254`), reservado e multicast são recusados —
  também em cada redirect (máx. 5). O corpo é lido até 5 MB. Isso impede que um
  prompt injection numa página faça o agente ler seu `.env` ou a rede da empresa.
  Para chamar um serviço interno de propósito: `allow_private=True` na chamada ou
  a env `JANGADA_HTTP_ALLOW_PRIVATE=1`.
- **Erros de rede viram mensagem para o modelo** (URL malformada, conexão
  resetada, resposta incompleta), em vez de exceção que derruba o loop.
- **`fetch_url`** respeita o charset do servidor e decodifica entidades HTML.
- **`calculator`** limita expoente (±1000) e tamanho dos números (10 mil dígitos) —
  `9**9**9` não trava mais o processo.
- **CNPJ alfanumérico.** `validar_cnpj`, `formatar_cnpj`, `validar_documento` e
  `consultar_cnpj` aceitam o formato novo da Receita (letras nas 12 primeiras
  posições, dígitos verificadores numéricos), ex.: `12.ABC.345/01DE-35`.

## Exemplo

[`examples/tools_example.py`](https://raw.githubusercontent.com/nerigleston/jangada/master/examples/tools_example.py) — script executável.
