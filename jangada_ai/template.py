"""Motor de template ``{{ variavel }}`` com acesso por ponto e modo strict."""
from __future__ import annotations

import re
from typing import Any

_PATTERN = re.compile(r"\{\{\s*([a-zA-Z_][\w.]*)\s*\}\}")


class _PrivateAccess(Exception):
    """Segmento privado (`_x`/`__class__`) num placeholder — bloqueado."""


def _resolve(key: str, context: dict[str, Any]) -> Any:
    parts = key.split(".")
    # `{{ obj.__class__ }}`/`{{ obj._segredo }}`: se texto de usuário entra no
    # template, ele leria internals dos objetos do contexto. Só atributos públicos.
    if any(part.startswith("_") for part in parts[1:]):
        raise _PrivateAccess(key)
    value: Any = context[parts[0]]
    for part in parts[1:]:
        value = value[part] if isinstance(value, dict) else getattr(value, part)
    return value


class Template:
    def __init__(self, text: str, *, strict: bool = True) -> None:
        self.text = text
        self.strict = strict

    def variables(self) -> list[str]:
        return list(dict.fromkeys(_PATTERN.findall(self.text)))

    def render(self, **context: Any) -> str:
        def repl(match: re.Match[str]) -> str:
            key = match.group(1)
            try:
                return str(_resolve(key, context))
            except _PrivateAccess:
                if self.strict:
                    raise ValueError(
                        f"Placeholder '{key}' acessa atributo privado (segmento iniciado "
                        "por '_') — não permitido em templates"
                    ) from None
                return match.group(0)
            except (KeyError, AttributeError, IndexError, TypeError):
                if self.strict:
                    raise KeyError(
                        f"Variável '{key}' não fornecida ao renderizar o template"
                    ) from None
                return match.group(0)

        return _PATTERN.sub(repl, self.text)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Template({self.text!r})"
