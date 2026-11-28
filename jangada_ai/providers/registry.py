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


def _azure() -> type[Provider]:
    from .openai_compat import AzureOpenAIProvider

    return AzureOpenAIProvider


def _bedrock() -> type[Provider]:
    from .bedrock import BedrockProvider

    return BedrockProvider


def _vertex() -> type[Provider]:
    from .gemini import VertexProvider

    return VertexProvider


def _mistral() -> type[Provider]:
    from .mistral import MistralProvider

    return MistralProvider


def _deepseek() -> type[Provider]:
    from .openai_compat import DeepSeekProvider

    return DeepSeekProvider


def _omniroute() -> type[Provider]:
    from .openai_compat import OmniRouteProvider

    return OmniRouteProvider


def _ollama() -> type[Provider]:
    from .ollama import OllamaProvider

    return OllamaProvider


register("anthropic", _anthropic)
register("openai", _openai)
register("groq", _groq)
register("gemini", _gemini)
register("openrouter", _openrouter)
register("azure", _azure)        # Azure OpenAI (deployment como model)
register("bedrock", _bedrock)    # AWS Bedrock (Converse API)
register("vertex", _vertex)      # Vertex AI (Gemini no Google Cloud)
register("mistral", _mistral)    # Mistral (SDK oficial mistralai)
register("deepseek", _deepseek)  # DeepSeek (chat.completions compatível, base_url próprio)
register("ollama", _ollama)      # Ollama local (localhost:11434) ou Cloud (host="https://ollama.com")
register("omniroute", _omniroute)  # OmniRoute/JangadaRouter self-hosted (localhost:20128/v1 ou base_url=)
