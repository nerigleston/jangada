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

Transform = Callable[[dict[str, Any]], list[str]]  # muta params, devolve avisos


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


def apply_profile(provider: str, model: str, params: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Aplica todas as regras que casam com (provider, model). Retorna (params, avisos)."""
    out = dict(params)
    warnings: list[str] = []
    for prov, rx, prof in _RULES:
        if prov != provider.lower() or not rx.search(model):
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
            warnings.extend(prof.transform(out))
    return out, warnings


# ---------- transformações especiais ----------
# Mapeamentos thinking entre as duas convenções (o cliente passa só uma; a
# jangada adapta à versão do modelo). Gemini 3.x SÓ aceita thinking_level;
# Gemini 2.5 SÓ aceita thinking_budget (misturar dá 400).
_LEVEL_TO_BUDGET = {"MINIMAL": 0, "LOW": 1024, "MEDIUM": 8192, "HIGH": 24576}


def _gemini3_thinking(params: dict[str, Any]) -> list[str]:
    """Gemini 3.x rejeita `thinking_budget`: converte para `thinking_level`."""
    if "thinking_budget" not in params:
        return []
    budget = params.pop("thinking_budget")
    if params.get("thinking_level") is None:
        # aproxima o budget para um nível válido (LOW/HIGH cobrem todos os 3.x).
        params["thinking_level"] = "LOW" if not budget or budget < 0 else "HIGH"
    return [f"thinking_budget -> thinking_level='{params['thinking_level']}' (Gemini 3.x não aceita budget)"]


def _gemini25_thinking(params: dict[str, Any]) -> list[str]:
    """Gemini 2.5 rejeita `thinking_level`: converte para `thinking_budget`."""
    if "thinking_level" not in params:
        return []
    level = str(params.pop("thinking_level")).upper()
    if params.get("thinking_budget") is None:
        params["thinking_budget"] = _LEVEL_TO_BUDGET.get(level, -1)  # -1 = automático
    return [f"thinking_level='{level}' -> thinking_budget={params['thinking_budget']} (Gemini 2.5 não aceita level)"]


# ---------- regras embutidas ----------
# OpenAI: modelos da família gpt-5 de raciocínio (exclui as variantes *-chat-*).
register_profile(
    "openai",
    r"^gpt-5(?!.*chat)",
    Profile(
        drop=("temperature", "top_p", "presence_penalty", "frequency_penalty", "logprobs", "logit_bias", "n"),
        rename={"max_tokens": "max_completion_tokens"},
        note="modelo de raciocínio gpt-5",
    ),
)

# Gemini 3.x (inclui 3.5): sampling desencorajado + thinking_level.
register_profile(
    "gemini",
    r"gemini-3",
    Profile(
        drop=("temperature", "top_p", "top_k", "candidate_count"),
        transform=_gemini3_thinking,
        note="Gemini 3.x usa defaults de sampling",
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
