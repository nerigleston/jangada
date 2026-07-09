"""Definição normalizada de ferramentas (function/tool calling).

Uma ferramenta tem `name`, `description` e `parameters` (JSON Schema do objeto
de argumentos). Você pode passar em `tools=[...]`:

- uma **função Python** (o schema é derivado da assinatura + type hints + docstring);
- um **modelo Pydantic** (vira o schema dos argumentos);
- um **dict** já no formato `{"name", "description", "parameters"}`;
- um `Tool` já pronto.

A tradução para o formato nativo de cada provider fica nos adapters — aqui só
existe o tipo normalizado.
"""
from __future__ import annotations

import inspect
import typing
from dataclasses import dataclass
from typing import Any, Callable, get_args, get_origin

_PY_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (type=object)
    func: Callable[..., Any] | None = None  # opcional (execução automática futura)


def _json_type(annotation: Any) -> dict[str, Any]:
    """Mapeia uma anotação Python para um nó de JSON Schema (básico)."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    origin = get_origin(annotation)
    if origin is None:
        return {"type": _PY_TO_JSON.get(annotation, "string")}
    # Literal["a", "b"] -> enum (o modelo passa a ver os valores permitidos)
    if origin is typing.Literal:
        valores = list(get_args(annotation))
        tipos = {_PY_TO_JSON.get(type(v)) for v in valores}
        node: dict[str, Any] = {"enum": valores}
        if len(tipos) == 1 and (t := tipos.pop()):  # literais homogêneos
            node = {"type": t, "enum": valores}
        return node
    # Optional[X] / Union[X, None] -> usa X
    if origin is typing.Union:
        args = [a for a in get_args(annotation) if a is not type(None)]
        return _json_type(args[0]) if len(args) == 1 else {}
    if origin in (list, tuple):
        args = get_args(annotation)
        item = _json_type(args[0]) if args else {}
        return {"type": "array", "items": item}
    if origin is dict:
        return {"type": "object"}
    return {"type": _PY_TO_JSON.get(origin, "string")}


def _schema_from_callable(fn: Callable[..., Any]) -> Tool:
    sig = inspect.signature(fn)
    hints = typing.get_type_hints(fn)
    props: dict[str, Any] = {}
    required: list[str] = []
    for nome, param in sig.parameters.items():
        # keyword-only (após `*`) é config de runtime (ex.: api_key, timeout) —
        # não fica visível para o modelo.
        if nome in ("self", "cls") or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            continue
        props[nome] = _json_type(hints.get(nome, param.annotation))
        if param.default is inspect.Parameter.empty:
            required.append(nome)
    parameters = {"type": "object", "properties": props}
    if required:
        parameters["required"] = required
    doc = inspect.getdoc(fn) or ""
    return Tool(
        name=fn.__name__,
        description=doc.strip().split("\n\n")[0],  # 1º parágrafo da docstring
        parameters=parameters,
        func=fn,
    )


def to_tool(spec: Any) -> Tool:
    """Normaliza um spec de ferramenta (callable / Pydantic / dict / Tool) em `Tool`."""
    if isinstance(spec, Tool):
        return spec
    # modelo Pydantic (classe com model_json_schema)
    if isinstance(spec, type) and hasattr(spec, "model_json_schema"):
        schema = spec.model_json_schema()
        return Tool(
            name=spec.__name__,
            description=(spec.__doc__ or "").strip(),
            parameters={k: v for k, v in schema.items() if k != "title"},
        )
    if isinstance(spec, dict):
        return Tool(
            name=spec["name"],
            description=spec.get("description", ""),
            parameters=spec.get("parameters", {"type": "object", "properties": {}}),
        )
    if callable(spec):
        return _schema_from_callable(spec)
    raise TypeError(f"Spec de ferramenta inválido: {type(spec)!r}")


def normalize_tools(tools: Any) -> list[Tool] | None:
    if not tools:
        return None
    return [to_tool(t) for t in tools]
