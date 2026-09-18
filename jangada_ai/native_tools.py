"""Tools NATIVAS (server-side / built-in) dos providers, com API canônica.

Diferente das function tools (`tools.py`), que o SEU código executa, estas o
provider executa do lado dele — busca na web, leitura de URL, execução de código,
busca em arquivos, mapas, computer use, geração de imagem. Você só as liga:

    from jangada_ai import LLM, web_search, code_execution

    llm = LLM("gemini", "gemini-3.8-flash")
    comp = llm.complete("Quem ganhou o último jogo do Sport?", tools=[web_search()])
    comp.text, comp.citations          # resposta + fontes normalizadas

Elas se misturam com function tools na mesma lista (`tools=[web_search(), minha_func]`)
onde o provider permite (Gemini 3, Anthropic, OpenAI Responses). A tradução para o
formato nativo fica em cada adapter; um provider que não suporta a tool levanta
`UnsupportedError` (nunca ignora em silêncio).

Escape hatch: `native_tool("gemini", types.Tool(...))` / `native_tool("anthropic",
{"type": "web_search_20260318", ...})` repassa o objeto nativo SEM tradução — para
opções/versões que a camada canônica ainda não cobre.

Opções desconhecidas (`**opts`) passam direto para o payload nativo do provider.
`provider_overrides={"anthropic": {...}}` mescla opções só naquele provider.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: tipos canônicos suportados pela camada (cada adapter decide quais implementa)
KINDS = (
    "web_search", "web_fetch", "code_execution", "file_search",
    "google_maps", "computer_use", "image_generation", "native",
)


@dataclass
class NativeTool:
    """Tool nativa do provider. `kind` é o tipo canônico (ou `"native"` para o
    escape hatch, com `provider`/`spec`). `options` são as opções canônicas +
    extras (`None` = não enviar). `provider_overrides` mescla opções por provider."""
    kind: str
    options: dict[str, Any] = field(default_factory=dict)
    provider_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    provider: str | None = None  # só no kind="native"
    spec: Any = None             # só no kind="native"

    def opts_for(self, provider: str) -> dict[str, Any]:
        """Opções efetivas para um provider (sem `None`), com os overrides dele."""
        out = {k: v for k, v in self.options.items() if v is not None}
        out.update(self.provider_overrides.get(provider, {}))
        return out

    @property
    def name(self) -> str:  # compat com código que lista `t.name` das tools
        return self.kind if self.kind != "native" else f"native:{self.provider}"


def _nt(kind: str, overrides: dict | None, **options: Any) -> NativeTool:
    return NativeTool(kind=kind, options=options, provider_overrides=dict(overrides or {}))


def web_search(
    *, max_uses: int | None = None, allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None, user_location: dict[str, Any] | None = None,
    provider_overrides: dict[str, dict[str, Any]] | None = None, **opts: Any,
) -> NativeTool:
    """Busca na web feita pelo provider (Gemini `google_search`, Anthropic
    `web_search`, OpenAI `web_search`). `user_location` = `{"city", "region",
    "country", "timezone"}`. Anthropic: `version=` escolhe a versão da tool."""
    return _nt("web_search", provider_overrides, max_uses=max_uses,
               allowed_domains=allowed_domains, blocked_domains=blocked_domains,
               user_location=user_location, **opts)


def web_fetch(
    *, max_uses: int | None = None, allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
    provider_overrides: dict[str, dict[str, Any]] | None = None, **opts: Any,
) -> NativeTool:
    """Leitura do conteúdo de URLs citadas no prompt (Gemini `url_context`,
    Anthropic `web_fetch`)."""
    return _nt("web_fetch", provider_overrides, max_uses=max_uses,
               allowed_domains=allowed_domains, blocked_domains=blocked_domains, **opts)


def url_context(**opts: Any) -> NativeTool:
    """Alias de :func:`web_fetch` (nome usado pelo Gemini)."""
    return web_fetch(**opts)


def code_execution(
    *, container: str | None = None, files: list[str] | None = None,
    provider_overrides: dict[str, dict[str, Any]] | None = None, **opts: Any,
) -> NativeTool:
    """Execução de código no sandbox do provider (Gemini `code_execution`,
    Anthropic `code_execution`, OpenAI `code_interpreter`). `container` reusa um
    container existente (Anthropic/OpenAI); `files` = ids de arquivos (OpenAI)."""
    return _nt("code_execution", provider_overrides, container=container, files=files, **opts)


def file_search(
    stores: list[str] | None = None, *, top_k: int | None = None, filter: Any = None,
    provider_overrides: dict[str, dict[str, Any]] | None = None, **opts: Any,
) -> NativeTool:
    """Busca em arquivos indexados no provider. `stores` = `vector_store_ids`
    (OpenAI) / `file_search_store_names` (Gemini)."""
    return _nt("file_search", provider_overrides, stores=list(stores) if stores else None,
               top_k=top_k, filter=filter, **opts)


def google_maps(
    *, lat: float | None = None, lng: float | None = None, enable_widget: bool | None = None,
    provider_overrides: dict[str, dict[str, Any]] | None = None, **opts: Any,
) -> NativeTool:
    """Grounding com Google Maps (só Gemini). `lat`/`lng` = localização do usuário."""
    return _nt("google_maps", provider_overrides, lat=lat, lng=lng,
               enable_widget=enable_widget, **opts)


def computer_use(
    *, environment: str | None = None, display_width: int | None = None,
    display_height: int | None = None,
    provider_overrides: dict[str, dict[str, Any]] | None = None, **opts: Any,
) -> NativeTool:
    """Computer use (o modelo pede ações de tela; SEU código executa e devolve
    screenshots). Gemini `computer_use`, OpenAI `computer_use_preview`."""
    return _nt("computer_use", provider_overrides, environment=environment,
               display_width=display_width, display_height=display_height, **opts)


def image_generation(
    *, provider_overrides: dict[str, dict[str, Any]] | None = None, **opts: Any,
) -> NativeTool:
    """Geração de imagem como tool (OpenAI Responses `image_generation`)."""
    return _nt("image_generation", provider_overrides, **opts)


def native_tool(provider: str, spec: Any) -> NativeTool:
    """Escape hatch: repassa `spec` (dict ou objeto do SDK) sem tradução, só no
    `provider` indicado (ex.: `"gemini"`, `"anthropic"`, `"openai"`). Em outro
    provider levanta `UnsupportedError`."""
    return NativeTool(kind="native", provider=provider.lower(), spec=spec)


def is_native(obj: Any) -> bool:
    return isinstance(obj, NativeTool)


__all__ = [
    "NativeTool", "web_search", "web_fetch", "url_context", "code_execution",
    "file_search", "google_maps", "computer_use", "image_generation", "native_tool",
    "is_native", "KINDS",
]
