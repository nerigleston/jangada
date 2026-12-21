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

import dataclasses
import inspect
import types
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
    # anotações MCP (readOnlyHint, destructiveHint, idempotentHint, openWorldHint, title):
    # clientes como Claude e ChatGPT pedem confirmação ao usuário pelas que alteram dados
    annotations: dict[str, Any] | None = None
    # strict tool use: o provider garante que os args seguem o schema (constrained
    # decoding). None = padrão do provider. Anthropic, OpenAI/Azure/OpenRouter e
    # Mistral honram; os demais descartam (ver docs/tools.md).
    strict: bool | None = None
    # exemplos de entrada (dicts de args) que mostram ao modelo como usar a tool.
    # Anthropic recebe no campo nativo `input_examples`; nos demais providers os
    # exemplos entram no fim da descrição (ver `description_with_examples`).
    input_examples: list[dict[str, Any]] | None = None
    # prazo (segundos) de cada chamada desta tool quando o `Agent` a executa.
    # Vence o `tool_timeout` do Agent. None = usa o do Agent. Não vai ao provider.
    timeout: float | None = None


@dataclass
class ToolApproved:
    """Resposta de `on_tool_call` que aprova a tool call, opcionalmente com
    outros argumentos. `override_args` substitui os args pedidos pelo modelo
    (ex.: o usuário corrigiu o valor antes de aprovar). `None` = roda com os
    args originais, igual a devolver `True`/`None`."""
    override_args: dict[str, Any] | None = None


VETO_PADRAO = "chamada de tool vetada por on_tool_call"


@dataclass
class ToolDenied:
    """Resposta de `on_tool_call` que nega a tool call. `message` vai ao modelo
    como tool_result de erro, para ele saber o motivo e reagir (pedir outra
    coisa, explicar ao usuário). Devolver `False` continua valendo e usa a
    mensagem padrão."""
    message: str = VETO_PADRAO


def apply_approval(call: Any, decisao: Any) -> tuple[Any, Any]:
    """Interpreta o retorno de `on_tool_call`. Devolve `(call, negada)`: se a
    chamada foi negada, `negada` é o tool_result de erro e `call` não deve
    rodar; senão `negada` é `None` e `call` é a chamada a executar (com os
    `override_args` aplicados, se vieram)."""
    if decisao is False:
        return call, call.result(VETO_PADRAO, is_error=True)
    if isinstance(decisao, ToolDenied):
        return call, call.result(decisao.message or VETO_PADRAO, is_error=True)
    if isinstance(decisao, ToolApproved) and decisao.override_args is not None:
        if not isinstance(decisao.override_args, dict):
            raise TypeError(
                f"ToolApproved.override_args precisa ser dict, veio "
                f"{type(decisao.override_args).__name__}")
        return dataclasses.replace(call, args=dict(decisao.override_args)), None
    return call, None


# `X | None` (PEP 604) tem origin `types.UnionType` no Python 3.10–3.13 (só no
# 3.14 ele passou a ser `typing.Union`) — os dois precisam ser reconhecidos.
_UNION_ORIGINS: tuple[Any, ...] = (typing.Union, getattr(types, "UnionType", typing.Union))


def _is_model(annotation: Any) -> bool:
    return isinstance(annotation, type) and hasattr(annotation, "model_json_schema")


def _inline_refs(node: Any, defs: dict[str, Any], _seen: tuple[str, ...] = ()) -> Any:
    """Resolve `$ref: #/$defs/X` no lugar — um schema aninhado numa propriedade
    não pode carregar `$defs` próprio (os providers só olham a raiz)."""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            nome = ref.rsplit("/", 1)[-1]
            if nome in defs and nome not in _seen:  # recursivo: para no 2º nível
                resto = {k: v for k, v in node.items() if k != "$ref"}
                return {**_inline_refs(defs[nome], defs, (*_seen, nome)), **resto}
            return {"type": "object"}
        return {k: _inline_refs(v, defs, _seen) for k, v in node.items() if k != "$defs"}
    if isinstance(node, list):
        return [_inline_refs(x, defs, _seen) for x in node]
    return node


def _model_schema(model: Any) -> dict[str, Any]:
    schema = model.model_json_schema()
    out = _inline_refs(schema, schema.get("$defs", {}))
    out.pop("title", None)
    return out


def _json_type(annotation: Any) -> dict[str, Any]:
    """Mapeia uma anotação Python para um nó de JSON Schema (básico)."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    if isinstance(annotation, str):  # forward ref não resolvida: sem tipo, não derruba
        return {}
    if _is_model(annotation):  # parâmetro Pydantic -> schema do modelo (objeto)
        return _model_schema(annotation)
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
    # Optional[X] / Union[X, None] / X | None -> usa X; vários tipos -> anyOf
    if origin in _UNION_ORIGINS:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return _json_type(args[0])
        nos = [n for n in (_json_type(a) for a in args) if n]
        return {"anyOf": nos} if len(nos) == len(args) and nos else {}
    if origin in (list, tuple):
        args = get_args(annotation)
        item = _json_type(args[0]) if args else {}
        return {"type": "array", "items": item}
    if origin is dict:
        return {"type": "object"}
    return {"type": _PY_TO_JSON.get(origin, "string")}


def _safe_hints(fn: Callable[..., Any]) -> dict[str, Any]:
    """`get_type_hints` sem derrubar: forward ref quebrada / import sob
    `TYPE_CHECKING` levanta `NameError` — aí caímos nas anotações cruas (as que
    forem string viram "sem tipo" em `_json_type`)."""
    try:
        return typing.get_type_hints(fn)
    except Exception:
        pass
    # resolve uma a uma: só a anotação quebrada perde o tipo, não a função inteira
    # (com `from __future__ import annotations` TODAS as anotações são strings).
    ns = {**vars(typing), **getattr(fn, "__globals__", {})}
    out: dict[str, Any] = {}
    for nome, ann in (getattr(fn, "__annotations__", {}) or {}).items():
        if isinstance(ann, str):
            try:
                ann = eval(ann, ns)  # noqa: S307 — mesma avaliação que get_type_hints faz
            except Exception:
                pass
        out[nome] = ann
    return out


def coerce_args(fn: Callable[..., Any], args: dict[str, Any]) -> dict[str, Any]:
    """Converte `dict` -> modelo Pydantic nos parâmetros anotados com `BaseModel`
    (o modelo manda JSON; a função espera a instância). Demais args passam direto.
    Erro de validação sobe (o executor o devolve ao modelo como tool_result)."""
    if not args:
        return args
    hints = _safe_hints(fn)
    out = dict(args)
    for nome, valor in args.items():
        ann = hints.get(nome)
        if get_origin(ann) in _UNION_ORIGINS:  # Optional[Modelo]
            cand = [a for a in get_args(ann) if a is not type(None)]
            ann = cand[0] if len(cand) == 1 else None
        if _is_model(ann) and isinstance(valor, dict):
            out[nome] = ann.model_validate(valor)
    return out


def _schema_from_callable(fn: Callable[..., Any]) -> Tool:
    sig = inspect.signature(fn)
    hints = _safe_hints(fn)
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


def to_tool(spec: Any, *, strict: bool | None = None,
            input_examples: list[dict[str, Any]] | None = None,
            timeout: float | None = None) -> Tool:
    """Normaliza um spec de ferramenta (callable / Pydantic / dict / Tool) em `Tool`.

    `strict=True` liga o strict tool use (args sempre válidos no schema) nos
    providers que suportam. Num dict, a chave `"strict"` faz o mesmo.

    `input_examples=[{...}, ...]` anexa exemplos de argumentos à tool (cada um é
    um dict que precisa seguir o schema). Num dict, a chave `"input_examples"`
    faz o mesmo.

    `timeout=` (segundos) é o prazo de cada chamada desta tool quando o `Agent`
    a executa; vence o `tool_timeout` do Agent. Num dict, a chave `"timeout"`
    faz o mesmo.

    Uma tool NATIVA do provider (`NativeTool`, de `web_search()` etc.) passa
    intacta — ela não vira function; quem a traduz é o adapter."""
    if strict is not None or input_examples is not None or timeout is not None:
        from .native_tools import NativeTool

        if isinstance(spec, NativeTool):
            opcao = ("strict=" if strict is not None
                     else "input_examples=" if input_examples is not None else "timeout=")
            raise TypeError(f"{opcao} só vale para function tools, não para tools nativas.")
        base = to_tool(spec)
        mudancas: dict[str, Any] = {}
        if strict is not None:
            mudancas["strict"] = strict
        if input_examples is not None:
            mudancas["input_examples"] = _check_examples(input_examples, base.name)
        if timeout is not None:
            mudancas["timeout"] = check_timeout(timeout, base.name)
        return dataclasses.replace(base, **mudancas)
    if isinstance(spec, Tool):
        return spec
    from .native_tools import NativeTool

    if isinstance(spec, NativeTool):
        return spec  # type: ignore[return-value]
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
            strict=spec.get("strict"),
            input_examples=(_check_examples(spec["input_examples"], spec["name"])
                            if spec.get("input_examples") is not None else None),
            timeout=(check_timeout(spec["timeout"], spec["name"])
                     if spec.get("timeout") is not None else None),
        )
    if callable(spec):
        return _schema_from_callable(spec)
    raise TypeError(f"Spec de ferramenta inválido: {type(spec)!r}")


def check_timeout(timeout: Any, name: str) -> float:
    """Valida o `timeout` (segundos) de uma tool: número maior que zero."""
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not timeout > 0:
        raise ValueError(
            f"timeout da tool {name!r} precisa ser um número maior que zero "
            f"(recebido: {timeout!r}).")
    return timeout


def _check_examples(examples: Any, name: str) -> list[dict[str, Any]]:
    if not isinstance(examples, (list, tuple)) or not all(isinstance(e, dict) for e in examples):
        raise TypeError(
            f"input_examples da tool {name!r} precisa ser uma lista de dicts "
            "(cada dict são os argumentos de um exemplo).")
    return [dict(e) for e in examples]


def description_with_examples(tool: Any) -> str:
    """Descrição da tool com os `input_examples` anexados no fim, um JSON por
    linha. É o caminho dos providers sem campo nativo para exemplos (OpenAI,
    Gemini, Groq, Mistral, Bedrock, Ollama...). Sem exemplos, devolve a
    descrição original."""
    import json

    examples = getattr(tool, "input_examples", None)
    if not examples:
        return tool.description
    linhas = "\n".join(json.dumps(e, ensure_ascii=False) for e in examples)
    base = (tool.description or "").rstrip()
    sep = "\n\n" if base else ""
    return f"{base}{sep}Exemplos de entrada:\n{linhas}"


def normalize_tools(tools: Any) -> list[Tool] | None:
    """Lista normalizada: `Tool` para function tools; `NativeTool` passa intacta."""
    if not tools:
        return None
    return [to_tool(t) for t in tools]


def strict_schema(node: Any, *, all_required: bool = False) -> Any:
    """Schema no formato que o strict tool use exige: `additionalProperties: false`
    em todo objeto (o Pydantic e a derivação por assinatura não põem).
    `all_required=True` também lista todas as propriedades em `required`
    (exigência da OpenAI e da Mistral; a Anthropic aceita campos opcionais)."""
    if isinstance(node, dict):
        out = {k: strict_schema(v, all_required=all_required) for k, v in node.items()}
        if out.get("type") == "object" and "additionalProperties" not in out:
            out["additionalProperties"] = False
        if all_required and out.get("type") == "object":
            props = out.get("properties")
            if isinstance(props, dict) and props:
                out["required"] = list(props)
        return out
    if isinstance(node, list):
        return [strict_schema(x, all_required=all_required) for x in node]
    return node


def split_tools(tools: Any) -> tuple[list[Tool], list[Any]]:
    """Separa `(function_tools, native_tools)` de uma lista já normalizada (ou
    crua). Function tools saem como `Tool`; nativas como `NativeTool`."""
    from .native_tools import NativeTool

    funcs: list[Tool] = []
    natives: list[Any] = []
    for t in tools or []:
        if isinstance(t, NativeTool):
            natives.append(t)
        else:
            funcs.append(to_tool(t))
    return funcs, natives
