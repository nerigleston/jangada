# Providers e chaves de API

A jangada suporta sete providers, cada um isolado em um *adapter* que traduz
os tipos normalizados (`Message`/`Completion`) para o SDK nativo.

| Provider    | `provider=`  | Variável de ambiente | Extra para instalar         |
|-------------|--------------|----------------------|-----------------------------|
| Anthropic   | `anthropic`  | `ANTHROPIC_API_KEY`  | `jangada-ai[anthropic]`     |
| OpenAI      | `openai`     | `OPENAI_API_KEY`     | `jangada-ai[openai]`        |
| Groq        | `groq`       | `GROQ_API_KEY`       | `jangada-ai[groq]`          |
| Gemini      | `gemini`     | `GEMINI_API_KEY`     | `jangada-ai[gemini]`        |
| Mistral     | `mistral`    | `MISTRAL_API_KEY`    | `jangada-ai[mistral]`       |
| OpenRouter  | `openrouter` | `OPENROUTER_API_KEY` | `jangada-ai[openai]`        |
| DeepSeek    | `deepseek`   | `DEEPSEEK_API_KEY`   | `jangada-ai[openai]`        |
| Ollama      | `ollama`     | `OLLAMA_API_KEY` (opcional; local não usa) | `jangada-ai[ollama]` |
| OmniRoute   | `omniroute`  | `OMNIROUTE_API_KEY` (opcional) + `OMNIROUTE_BASE_URL` | `jangada-ai[openai]` |

## OpenRouter (gateway para centenas de modelos)

[OpenRouter](https://openrouter.ai) é um *gateway* compatível com o dialeto
`chat.completions` da OpenAI — por isso reusa o **mesmo SDK `openai`** (extra
`jangada-ai[openai]`), só apontando para outro `base_url`. Dá acesso a centenas
de modelos de vários provedores com uma única chave.

```python
LLM("openrouter", "openai/gpt-4o")                       # usa OPENROUTER_API_KEY
LLM("openrouter", "anthropic/claude-sonnet-4.6")
LLM("openrouter", "google/gemini-2.5-flash", api_key="sk-or-...")
```

O modelo é **qualificado por provedor** (`provedor/modelo`). Cabeçalhos opcionais
de ranking vão pelo cliente; argumentos exclusivos do OpenRouter (ex.: `models`
para roteamento com fallback) vão por `extra=`:

```python
LLM(
    "openrouter", "openai/gpt-4o",
    default_headers={"HTTP-Referer": "https://meusite.com", "X-Title": "Meu App"},
    extra={"models": ["openai/gpt-4o", "anthropic/claude-sonnet-4.6"]},
)
```

Suporta texto, streaming, structured output (json_schema com fallback automático
para JSON Object mode), vision, tools/function calling, **transcrição de áudio**
(modelos `openai/whisper-*`, `openai/gpt-4o-transcribe`, ...) e **embeddings**
(`openai/text-embedding-3-*`, `google/gemini-embedding-001`, `qwen/qwen3-embedding-*`,
...). O único recurso não suportado é **MCP server-side**: ele depende da Responses
API da OpenAI, que o OpenRouter não expõe — esse caminho levanta `UnsupportedError`.

## OmniRoute (gateway self-hosted)

[OmniRoute](https://github.com/diegosouzapw/OmniRoute) (JangadaRouter, no
ecossistema jangada) é um gateway que você hospeda. As chaves dos providers ficam
no painel dele, e a jangada fala com ele pelo SDK `openai`:

```python
LLM("omniroute", "openai/gpt-5.5")                     # localhost:20128/v1, sem chave
LLM("omniroute", "combo-padrao",
    base_url="https://router.minhaempresa.com/v1", api_key="sk-...")
```

O `model` é um id do catálogo do router (`provider/modelo`, alias ou combo).
Detalhes em [OmniRoute](llm-omniroute.md).

## DeepSeek (raciocínio + thinking mode)

[DeepSeek](https://api-docs.deepseek.com) também fala `chat.completions` num
`base_url` próprio — mesma receita do OpenRouter, reusa o SDK `openai`.

```python
LLM("deepseek", "deepseek-v4-flash")   # rápido/barato
LLM("deepseek", "deepseek-v4-pro")     # raciocínio (thinking mode)
```

O modo `thinking` do `deepseek-v4-pro`/`-flash` é um campo fora do schema
típado do SDK oficial da OpenAI — o SDK exige `extra_body` pra aceitá-lo. Passe
por `extra=` normalmente; o adapter empacota em `extra_body` sozinho:

```python
LLM("deepseek", "deepseek-v4-pro", extra={
    "thinking": {"type": "enabled", "reasoning_effort": "high"},  # low/high/max
})
```

Nesse modo a API rejeita `temperature`/`top_p`/`presence_penalty`/
`frequency_penalty` — não passe esses params junto.

Suporta texto, streaming, vision (`deepseek-v4-flash-vision-exp`, mesmo caminho
de `images=` dos outros providers OpenAI-compatíveis) e tools/function calling.
**Não** suporta: JSON Schema estrito (a doc é explícita — "does not offer a
schema-based mode"; `parse`/`aparse` vão direto pro JSON Object mode), MCP
server-side (a Responses API do DeepSeek só tem `function`/`web_search`) e
transcrição de áudio (sem endpoint documentado) — os três levantam
`UnsupportedError`/erro claro em vez de falhar silenciosamente.

## Resolução da chave

```python
LLM("openai", "gpt-4o-mini", api_key="sk-...")   # explícito
LLM("openai", "gpt-4o-mini")                       # usa OPENAI_API_KEY ou .env
```

Precedência: **`api_key=` explícito > variável de ambiente > arquivo `.env`**.
O `.env` é detectado de forma não-destrutiva na importação (desative com
`JANGADA_NO_DOTENV=1`).

## Como cada adapter trata structured output

- **OpenAI**: `chat.completions.parse(response_format=Modelo)` → `.message.parsed`
- **Groq**: `response_format={"type":"json_schema",...}` + `model_validate_json`
- **Gemini**: `config.response_schema=Modelo` → `resp.parsed`
- **Anthropic**: tool-forcing (`tool_choice` fixo) → valida `tool_use.input`
- **Mistral**: helper nativo `chat.parse(response_format=Modelo)` → `.message.parsed`
- **OpenRouter** e **OmniRoute**: igual ao Groq (json_schema com fallback p/ JSON Object mode)
- **DeepSeek**: sem json_schema — vai direto pro JSON Object mode (sem tentar
  json_schema primeiro, diferente do fallback do Groq/OpenRouter)

Veja [Structured output](structured-output.md) para o uso uniforme.

## Adicionando um provider novo

Se ele falar o dialeto `chat.completions` da OpenAI, herde de
`_OpenAICompatible` e ajuste `sdk_module`/`sync_class`/`async_class`. Caso
contrário, implemente os 6 métodos do contrato `Provider`. Detalhes em
[Estendendo](extending.md).
