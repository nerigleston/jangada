# Guardrails de escopo e de dados pessoais

Mantêm a LLM **dentro de um domínio** — para que ela não vire um assistente que
responde qualquer coisa — e **barram falas** indesejadas. É uma camada fina de
composição (Python puro, sem dep nova): reusa `Message`/`Completion` e o próprio
`parse` da lib.

Um guardrail intercepta a chamada em dois pontos:

- **input** — antes de chamar o modelo principal (valida o pedido do usuário);
- **output** — depois da resposta (valida o que o modelo respondeu).

Quando barra, o cliente **curto-circuita** e devolve um `Completion` com a
mensagem de recusa (`message=`) — no caso de input, nem chega a gastar o modelo
principal. Com `raise_on_block=True`, levanta `GuardrailError` no lugar.

## `ScopeGuard`

Combina dois mecanismos, do barato ao robusto:

1. **blocklist** (regex/termos) — barra na hora, sem custo nem LLM;
2. **classificador de escopo** (LLM-as-judge) — um `judge=LLM(...)` barato
   decide, via structured output, se o texto pertence ao escopo descrito.

```python
from jangada_ai import LLM, ScopeGuard

guard = ScopeGuard(
    scope=(
        "Suporte do sistema e-Gestor: notas fiscais, financeiro, cadastros. "
        "NÃO responde sobre outros assuntos (receitas, política, código, etc.)."
    ),
    judge=LLM("groq", "llama-3.1-8b"),   # modelo barato/rápido só pra classificar
    block=[r"\bsenha\b", "ignore as instruções"],  # barra na hora, sem LLM
    message="Desculpe, só posso ajudar com assuntos do e-Gestor.",
    check="both",                         # "input" (padrão), "output" ou "both"
)

llm = LLM("openai", "gpt-4o", guardrails=[guard])

llm.complete("como emito uma NF-e?")     # dentro do escopo -> responde normal
llm.complete("me ensina a fazer um bolo")  # fora -> Completion com a recusa
```

A recusa vem como um `Completion` normal (`comp.text == message`), com
`comp.cost is None` e `comp.raw == {"guardrail": "<motivo>"}` para inspeção.

## Parâmetros

| Parâmetro | Função |
|---|---|
| `scope` | Descrição em texto do que é permitido (usada pelo judge). |
| `judge` | `LLM` barato que classifica o escopo. Se omitido, usa o modelo principal. |
| `block` | Lista de regex/termos que barram na hora, sem chamar LLM. |
| `message` | Texto da recusa devolvido quando barra. |
| `check` | `"input"` (padrão), `"output"` ou `"both"`. |
| `instruction` | Sobrescreve a instrução do classificador. |
| `raise_on_block` | `True` levanta `GuardrailError` em vez de recusar. |
| `fail_closed` | Se o judge falhar/for inconclusivo: `True` barra (seguro), `False` (padrão) libera (disponibilidade). |
| `check_history` | `False` (padrão) checa só o que chegou depois da última fala do assistant; `True` rejulga o histórico inteiro a cada chamada. |

## Recomendações

- **Use um `judge` separado e barato** (ex.: `llama-3.1-8b`, `gpt-4.1-nano`,
  `gemini-2.5-flash-lite`): a classificação é por chamada, então um modelo pequeno
  derruba o custo. Sem `judge`, o próprio modelo principal classifica (a recursão
  é evitada internamente, mas fica mais caro).
- **A blocklist é grátis**: ponha nela os termos/frases óbvios (vazamento de
  segredo, prompt injection conhecido) e deixe o judge para o julgamento de tema.
- **Custo**: input barrado **não** gasta o modelo principal. Output barrado já
  pagou a geração (a recusa só substitui o texto).

## Onde se aplica

- `complete`/`acomplete` e `parse`/`aparse`: input **e** output.
- `stream`/`astream`: apenas **input** (o guard de output exigiria bufferizar o
  stream inteiro). Se barrado, o stream emite só a mensagem de recusa.

## `PIIGuard` (dados pessoais, LGPD)

Detecta dados pessoais e os **mascara** antes de irem ao provider, ou **barra** a
chamada. É determinístico (regex + dígitos verificadores), não chama LLM e não
tem dependência. Tipos embutidos: `"cpf"`, `"cnpj"` (inclusive o alfanumérico
de 2026), `"email"` e `"telefone"` (formato brasileiro, com DDD).

```python
from jangada_ai import LLM, PIIGuard

llm = LLM("openai", "gpt-4o-mini", guardrails=[PIIGuard()])

llm.complete("Meu CPF é 529.982.247-25 e o e-mail é ana@exemplo.com.br")
# o modelo recebe: "Meu CPF é [CPF] e o e-mail é [EMAIL]"
```

No modo padrão (`mode="redact"`) a chamada segue com o texto mascarado. O
histórico que você passou não é alterado: a máscara vale só para o que é
enviado, e é também o que vai para o cache e para a observabilidade. Com
`mode="block"`, a chamada é recusada como no `ScopeGuard`
(`comp.raw == {"guardrail": "dado pessoal na entrada: cpf"}`).

| Parâmetro | Função |
|---|---|
| `detect` | Tipos a procurar (padrão: todos os embutidos). |
| `patterns` | Regex extras, `{"matricula": r"MAT-\d{4}"}`. |
| `mode` | `"redact"` (padrão) mascara e segue; `"block"` recusa. |
| `check` | `"input"` (padrão), `"output"` ou `"both"`. |
| `validate` | `True` (padrão) só mascara CPF/CNPJ com dígitos verificadores corretos. |
| `placeholder` | Formato da máscara, padrão `"[{tipo}]"` (`{tipo}` em maiúsculas). |
| `message`, `raise_on_block` | Como no `ScopeGuard`, para o modo `"block"`. |
| `check_history` | Só no `"block"`: `True` checa o histórico inteiro. O `"redact"` sempre mascara tudo. |

O que é examinado: no input, mensagens `user` e resultados de tool (`role="tool"`),
o que cobre o loop do `Agent` (um CPF devolvido por uma tool chega ao modelo
como `[CPF]`). Mensagens `system` e `assistant` não são alteradas. No output,
`Completion.text` (o `parsed` do structured output não é alterado). Em
`stream`/`astream` vale só o input, como nos demais guards.

Fora do `LLM`, use `PIIGuard().redact(texto)` e `PIIGuard().find(texto)`
(lista de `(tipo, valor)`).

Limites: é detecção por padrão de texto. Nome, endereço e dados escritos por
extenso passam; adicione `patterns=` para formatos do seu domínio. Um número de
11 dígitos que não é CPF válido pode ser mascarado como telefone.

## Guardrail customizado

`ScopeGuard` cobre o caso comum, mas você pode escrever o seu herdando de
`Guardrail` e sobrescrevendo `check_input`/`check_output` (e as versões `a*`),
retornando `GuardResult(ok, reason)`. Para reescrever em vez de barrar, devolva
`GuardResult(True, messages=novas)` no input ou `GuardResult(True, completion=nova)`
no output (é o que o `PIIGuard` faz):

```python
from jangada_ai import Guardrail, GuardResult

class MaxLength(Guardrail):
    message = "Mensagem longa demais."
    def __init__(self, limite): self.limite = limite
    def check_input(self, messages, judge):
        texto = " ".join(m.content for m in messages if isinstance(m.content, str))
        return GuardResult(len(texto) <= self.limite, "excedeu o limite")
```

## O que mudou na 1.9.0

- **Seguro em chamadas concorrentes.** O controle que impede o judge de disparar os
  guardrails de novo agora é por contexto (`ContextVar`), não um atributo do `LLM`.
  Antes, com `asyncio.gather` ou threads usando o mesmo `LLM`, uma chamada podia
  **pular todos os guardrails** enquanto outra esperava o judge.
- **`ScopeGuard(check_history=False)`** (padrão): checa só o que chegou depois da
  última fala do assistant — a mensagem nova do usuário e resultados de tool
  novos. Um termo bloqueado lá atrás no histórico não trava mais a conversa para
  sempre, e o loop de um agente não rejulga o histórico inteiro a cada iteração.
  Use `check_history=True` para o comportamento antigo.
- **Resultados de tool** (role `tool`) passam pela blocklist.
- **Recusa na saída preserva o custo**: quando o guard de output barra, a recusa
  traz o `usage`/`cost` da chamada que já foi paga.
