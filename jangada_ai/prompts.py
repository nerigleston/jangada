"""Prompt registry (opt-in): versionar prompts no painel e referenciá-los pelo
nome — convivendo com prompt no código.

Usa a MESMA config da observabilidade (chave do projeto + endpoint):
  JANGADA_OBSERVABILITY_API_KEY  (alias ..._TOKEN)
  JANGADA_OBSERVABILITY_ENDPOINT (default api.jangada.dev.br)

    from jangada_ai import LLM, PromptVersion

    # prompt no código (continua funcionando, padrão):
    LLM("openai", "gpt-4o-mini").complete("Você é um assistente fiscal...")

    # OU prompt do registry (opt-in):
    p = PromptVersion.pull("assistente-fiscal")        # versão de produção
    LLM("openai", "gpt-4o-mini").complete(p.render(cliente="ACME"))

    # publicar uma nova versão por código (também dá pra fazer pelo painel):
    PromptVersion.push("assistente-fiscal", "Você é... {{ cliente }}", tag="production")
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from typing import Any

from .template import Template


def _config() -> tuple[str, str]:
    key = os.getenv("JANGADA_OBSERVABILITY_API_KEY") or os.getenv("JANGADA_OBSERVABILITY_TOKEN")
    if not key:
        raise RuntimeError(
            "PromptVersion requer JANGADA_OBSERVABILITY_API_KEY (chave do projeto) no ambiente"
        )
    endpoint = os.getenv(
        "JANGADA_OBSERVABILITY_ENDPOINT", "https://api.jangada.dev.br"
    ).rstrip("/")
    return key, endpoint


def _request(method: str, path: str, body: dict | None = None, timeout: float = 10.0) -> dict:
    key, endpoint = _config()
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"{endpoint}{path}",
        data=data,
        headers={"content-type": "application/json", "x-api-key": key},
        method=method,
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8") or "{}")


class PromptVersion:
    """Uma versão de prompt resolvida do registry. `render` aplica o template {{ }}."""

    def __init__(self, name: str, version: int, template: str, tag: str | None = None) -> None:
        self.name = name
        self.version = version
        self.template = template
        self.tag = tag

    def render(self, **context: Any) -> str:
        return Template(self.template).render(**context)

    def use(self):
        """Context manager: marca as chamadas de LLM do `with` como geradas por
        este prompt — o trace registra `promptName`/`promptVersion`.

            p = PromptVersion.pull("assistente-fiscal")
            with p.use():
                llm.complete(p.render(tema="ICMS"))   # trace sabe o prompt
        """
        from .observability import use_prompt

        return use_prompt(self.name, self.version)

    def __str__(self) -> str:  # usar direto onde se espera o texto
        return self.template

    # -- registry --

    @classmethod
    def pull(cls, name: str, *, tag: str | None = None, timeout: float = 10.0) -> "PromptVersion":
        """Busca a versão a usar: `tag` pedida; senão "production"; senão a mais nova."""
        qs = f"?tag={urllib.parse.quote(tag)}" if tag else ""
        data = _request("GET", f"/v1/prompts/{urllib.parse.quote(name)}/resolve{qs}", timeout=timeout)
        return cls(data["name"], data["version"], data["template"], data.get("tag"))

    @classmethod
    def push(
        cls,
        name: str,
        template: str,
        *,
        tag: str | None = None,
        timeout: float = 10.0,
    ) -> "PromptVersion":
        """Publica uma nova versão (imutável). Com `tag`, move-a para esta versão."""
        body: dict[str, Any] = {"template": template}
        if tag:
            body["tag"] = tag
        data = _request(
            "POST", f"/v1/prompts/{urllib.parse.quote(name)}/versions", body, timeout=timeout
        )
        return cls(name, data["version"], template, data.get("tag"))
