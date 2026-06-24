"""Registro de providers com carregamento preguiçoso (sem exigir todos os SDKs)."""
from __future__ import annotations

from collections.abc import Callable

from .base import Provider

_REGISTRY: dict[str, Callable[[], type[Provider]]] = {}


def register(name: str, loader: Callable[[], type[Provider]]) -> None:
    _REGISTRY[name.lower()] = loader


def get_provider(name: str) -> type[Provider]:
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(
            f"Provider '{name}' desconhecido. Disponíveis: {', '.join(sorted(_REGISTRY))}"
        )
    return _REGISTRY[key]()


def available_providers() -> list[str]:
    return sorted(_REGISTRY)


def _anthropic() -> type[Provider]:
    from .anthropic import AnthropicProvider

    return AnthropicProvider


def _openai() -> type[Provider]:
    from .openai_compat import OpenAIProvider

    return OpenAIProvider


def _groq() -> type[Provider]:
    from .openai_compat import GroqProvider

    return GroqProvider


def _gemini() -> type[Provider]:
    from .gemini import GeminiProvider

    return GeminiProvider


def _openrouter() -> type[Provider]:
    from .openai_compat import OpenRouterProvider

    return OpenRouterProvider


register("anthropic", _anthropic)
register("openai", _openai)
register("groq", _groq)
register("gemini", _gemini)
register("openrouter", _openrouter)
