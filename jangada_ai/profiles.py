"""Perfis por modelo: normalizam o payload conforme as quirks de cada modelo.

Modelos diferentes do MESMO provider têm contratos diferentes. Exemplos reais:
- OpenAI gpt-5 (raciocínio): não aceita `temperature`; usa `max_completion_tokens`
  no lugar de `max_tokens`. Mandar `temperature` retorna 400.
- Gemini 3.x (incl. 3.5): desencoraja `temperature`/`top_p`/`top_k`; troca
  `thinking_budget` (int) por `thinking_level` (str). Misturar os dois dá 400.

Cada perfil casa por (provider, regex de modelo) e descreve operações no
vocabulário de parâmetros DAQUELE provider (já que cada provider monta o
payload com nomes próprios). O perfil roda logo antes de construir a chamada.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

Transform = Callable[..., list[str]]  # (params) ou (params, model): muta e devolve avisos


@dataclass
class Profile:
    drop: tuple[str, ...] = ()
    rename: dict[str, str] = field(default_factory=dict)
    transform: Transform | None = None
    note: str = ""


_RULES: list[tuple[str, re.Pattern[str], Profile]] = []


def register_profile(provider: str, pattern: str, profile: Profile) -> None:
    """Adiciona (no início, tem prioridade) uma regra de perfil."""
    _RULES.insert(0, (provider.lower(), re.compile(pattern), profile))


# Providers que falam o MESMO vocabulário de params de outro (mesmo adapter/API):
# herdam as regras dele. Vertex é o Gemini no Google Cloud; no Azure o `model` é o
# nome do deployment — casa quando o deployment leva o nome do modelo (o comum);
# para deployments com nome livre, passe `profile_model=`.
_ALIASES: dict[str, str] = {"vertex": "gemini", "azure": "openai"}


def register_alias(provider: str, target: str) -> None:
    """Faz `provider` herdar as regras de perfil de `target`."""
    _ALIASES[provider.lower()] = target.lower()


def _call_transform(fn: Transform, params: dict[str, Any], model: str) -> list[str]:
    import inspect

    try:
        n = len(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        n = 1
    return fn(params, model) if n >= 2 else fn(params)


def apply_profile(
    provider: str, model: str, params: dict[str, Any], *, profile_model: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Aplica todas as regras que casam com (provider, model). Retorna (params, avisos).

    `profile_model` sobrepõe o nome usado para casar as regras (útil no Azure, onde
    `model` é o nome do deployment, não o do modelo base)."""
    out = dict(params)
    warnings: list[str] = []
    prov_in = provider.lower()
    provs = {prov_in, _ALIASES.get(prov_in, prov_in)}
    alvo = profile_model or model
    for prov, rx, prof in list(_RULES):
        if prov not in provs or not rx.search(alvo):
            continue
        for key in prof.drop:
            if out.get(key) is not None:
                out.pop(key, None)
                warnings.append(f"{model}: '{key}' removido ({prof.note})")
        for old, new in prof.rename.items():
            if out.get(old) is not None:
                out[new] = out.pop(old)
                warnings.append(f"{model}: '{old}' -> '{new}' ({prof.note})")
        if prof.transform is not None:
            warnings.extend(_call_transform(prof.transform, out, alvo))
    return out, warnings


# ---------- transformações especiais ----------
# Mapeamentos thinking entre as duas convenções (o cliente passa só uma; a
# jangada adapta à versão do modelo). Gemini 3.x em diante (inclui o Gemini 4
# Argon) SÓ aceita thinking_level; Gemini 2.5 SÓ aceita thinking_budget
# (misturar dá 400).
_LEVEL_TO_BUDGET = {"MINIMAL": 0, "LOW": 1024, "MEDIUM": 8192, "HIGH": 24576}


_MIN_BUDGET_25_PRO = 128  # gemini-2.5-pro não desliga o thinking (budget mínimo)


def _gemini3_thinking(params: dict[str, Any], model: str = "") -> list[str]:
    """Gemini 3.x+ (inclui Gemini 4) rejeita `thinking_budget`: converte para `thinking_level`."""
    if "thinking_budget" not in params:
        return []
    budget = params.pop("thinking_budget")
    if params.get("thinking_level") is None:
        # Gradua o budget: <=1024 LOW, <=8192 MEDIUM, senão HIGH. MEDIUM só existe
        # nos Flash (LOW/HIGH valem em todos os 3.x) — fora deles, sobe p/ HIGH.
        if not budget or budget < 0 or budget <= 1024:
            level = "LOW"
        elif budget <= 8192 and "flash" in model.lower():
            level = "MEDIUM"
        else:
            level = "HIGH"
        params["thinking_level"] = level
    return [f"thinking_budget -> thinking_level='{params['thinking_level']}' (Gemini 3.x não aceita budget)"]


def _gemini25_thinking(params: dict[str, Any], model: str = "") -> list[str]:
    """Gemini 2.5 rejeita `thinking_level`: converte para `thinking_budget`."""
    if "thinking_level" not in params:
        return []
    level = str(params.pop("thinking_level")).upper()
    if params.get("thinking_budget") is None:
        budget = _LEVEL_TO_BUDGET.get(level, -1)  # -1 = automático
        if budget == 0 and re.search(r"2\.5-pro", model):
            budget = _MIN_BUDGET_25_PRO  # 0 dá 400 no 2.5-pro (não desliga thinking)
        params["thinking_budget"] = budget
    return [f"thinking_level='{level}' -> thinking_budget={params['thinking_budget']} (Gemini 2.5 não aceita level)"]


# ---------- regras embutidas ----------
# OpenAI: modelos de raciocínio da família gpt-5 EM DIANTE (gpt-5.x, gpt-6-*,
# ...), exceto as variantes *-chat-*. Antes a regra só casava `gpt-5`: o
# gpt-6-sol recebia `max_tokens` e a API devolvia 400 ("Use
# 'max_completion_tokens' instead") — achado no Jangada Studio, set/2026.
register_profile(
    "openai",
    r"^gpt-(?:[5-9]|[1-9]\d)(?!\d)(?!.*chat)",
    Profile(
        drop=("temperature", "top_p", "presence_penalty", "frequency_penalty", "logprobs", "logit_bias", "n"),
        rename={"max_tokens": "max_completion_tokens"},
        note="modelo de raciocínio gpt-5+",
    ),
)

# OpenAI série o (o1/o3/o4-mini...): raciocínio — mesmo contrato do gpt-5.
register_profile(
    "openai",
    r"^o[134](-|$)",
    Profile(
        drop=("temperature", "top_p", "presence_penalty", "frequency_penalty", "logprobs", "logit_bias", "n"),
        rename={"max_tokens": "max_completion_tokens"},
        note="modelo de raciocínio série o",
    ),
)

# Gemini 3.x em diante (inclui 3.5, o Gemini 4 Argon GA 2026-10-13 e o
# Gemini Helium GA 2026-12-18): sampling ignorado/rejeitado + thinking_level
# (thinking_budget retorna 400). A regex abrange gemini-3..9, majors de dois
# dígitos E os codinomes de elemento SEM prefixo de versão (hoje `gemini-helium`,
# que é da geração Gemini 4 mas não traz o "4-" como argon/carbon/neon/hydrogen).
# Mesma lição do gpt-5+ e do gemini-4-argon: um modelo da MESMA família não pode
# escapar do profile e cair em `thinking_budget` cru (400) nem receber sampling
# que a API ignora/recusa. Codinome de elemento prefix-less novo → adicionar aqui.
# Fontes: ai.google.dev/gemini-api/docs/thinking (gemini-helium usa thinking_level
# minimal/low/medium/high/xhigh, thinking on por default; gemini-3.x/4 rejeitam
# thinking_budget) e .../docs/latest-model (sampling ignorado no Gemini 4).
register_profile(
    "gemini",
    r"gemini-(?:(?:[3-9]|[1-9]\d)(?!\d)|helium)",
    Profile(
        drop=("temperature", "top_p", "top_k", "candidate_count"),
        transform=_gemini3_thinking,
        note="Gemini 3.x+/4 usa defaults de sampling",
    ),
)

# Gemini 2.5: aceita thinking_budget nativo; se vier thinking_level, converte.
register_profile(
    "gemini",
    r"gemini-2\.5",
    Profile(
        transform=_gemini25_thinking,
        note="Gemini 2.5 usa thinking_budget",
    ),
)
