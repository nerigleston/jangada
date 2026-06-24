"""Step-back prompting: gera uma pergunta conceitualmente mais ampla.

Técnica de transformação de query para RAG: a partir de uma pergunta específica,
o modelo abstrai um passo "para trás" e formula uma pergunta mais geral, que
recupera **documentos de contexto amplo** além dos trechos específicos. Buscar
com as duas (a original + a step-back) costuma melhorar a recuperação.

    "Quais são as opções de tratamento para catarata?"
    → "Quais são as abordagens cirúrgicas e farmacológicas para o manejo da
       opacidade do cristalino?"

É só LLM + structured output (via `parse`), então funciona em qualquer provider.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:  # evita ciclo de import; o llm é duck-typed
    from .client import LLM

_PROMPT = (
    "Você é um especialista em recuperação de informação. Aplique a técnica de "
    "**step-back prompting**: dada a PERGUNTA específica abaixo, formule UMA "
    "pergunta conceitualmente mais ampla e genérica, que capture os princípios, "
    "categorias ou contexto de fundo por trás da pergunta original. A pergunta "
    "mais ampla deve continuar respondível e relevante — nem vaga demais, nem "
    "apenas uma reformulação da original.\n\n"
    "PERGUNTA: {query}"
)


class _StepBack(BaseModel):
    """Saída estruturada do step-back."""

    pergunta: str = Field(description="A pergunta conceitualmente mais ampla.")


def _build_prompt(query: str, prompt: str | None, instructions: str | None) -> str:
    base = prompt or _PROMPT.format(query=query)
    if instructions:
        base = f"{base}\n\n{instructions}"
    return base


def step_back(
    llm: "LLM",
    query: str,
    *,
    prompt: str | None = None,
    instructions: str | None = None,
    params: dict[str, Any] | None = None,
) -> str:
    """Gera uma pergunta conceitualmente mais ampla a partir de `query`.

        from jangada_ai import LLM, step_back

        llm = LLM("openai", "gpt-4o-mini")
        ampla = step_back(llm, "Quais são as opções de tratamento para catarata?")
        # busque o contexto com as DUAS: a original e a `ampla`.

    - `instructions`: texto **acrescentado** ao prompt padrão (ex.: domínio,
      idioma, o que enfatizar).
    - `prompt`: sobrescreve a instrução inteira (`{query}` é interpolado se o
      prompt padrão for usado; ao sobrescrever, inclua a pergunta você mesmo). O
      formato de saída continua garantido pelo schema.
    """
    text = _build_prompt(query, prompt, instructions)
    comp = llm.parse(text, _StepBack, params=params)
    return _extract(comp, query)


async def astep_back(
    llm: "LLM",
    query: str,
    *,
    prompt: str | None = None,
    instructions: str | None = None,
    params: dict[str, Any] | None = None,
) -> str:
    """Versão async de :func:`step_back`."""
    text = _build_prompt(query, prompt, instructions)
    comp = await llm.aparse(text, _StepBack, params=params)
    return _extract(comp, query)


def _extract(comp: Any, query: str) -> str:
    """Lê a pergunta do structured output; cai no texto cru e, por fim, na
    própria query — nunca devolve vazio (modelos fracos às vezes ignoram o schema)."""
    parsed = getattr(comp, "parsed", None)
    if isinstance(parsed, _StepBack) and parsed.pergunta.strip():
        return parsed.pergunta.strip()
    texto = (getattr(comp, "text", "") or "").strip()
    return texto or query
