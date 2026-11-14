"""Code Mode para o servidor MCP (opt-in): em vez de expor N ferramentas, o
servidor expõe só **meta-ferramentas** — `search` (acha tools por texto),
`get_schema` (parâmetros de tools específicas) e `execute` (roda um trecho de
Python que chama as tools via `await call_tool(nome, params)`).

O modelo descobre só o que precisa (contexto não cresce com o catálogo) e
encadeia várias chamadas num único `execute` — resultados intermediários não
passam pelo contexto. Mesmo padrão do Code Mode da Cloudflare/FastMCP.

O código roda no **Monty** (`pydantic-monty`, extra `jangada-ai[code-mode]`):
um interpretador Python em Rust, isolado em subprocesso, sem acesso a
filesystem/rede/env — só alcança as tools do servidor via `call_tool`.

    from jangada_ai import serve_mcp, CodeMode

    serve_mcp("crm", tools=[buscar_cliente, listar_pedidos, ...], code_mode=True)
    serve_mcp("crm", tools=[...], code_mode=CodeMode(limits={"max_feed_duration_secs": 10}))
"""
from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import Any, Callable, Iterable, Literal

from .tools import Tool, to_tool

Detail = Literal["brief", "detailed", "full"]

DEFAULT_LIMITS: dict[str, Any] = {
    "max_feed_duration_secs": 30,   # tempo total de um `execute`
    "max_memory": 100_000_000,      # bytes
}

_EXECUTE_DOC = (
    "Executa código Python num sandbox e devolve o resultado. Chame as ferramentas "
    "do servidor com `await call_tool(nome, params)` (params = dict). Termine com "
    "`return valor` (ou uma expressão final) para devolver o resultado; `print()` "
    "também aparece na saída. Encadeie várias chamadas, filtre e agregue os dados "
    "AQUI dentro e devolva só o que importa. Sem acesso a arquivos, rede ou "
    "variáveis de ambiente; só a biblioteca padrão básica (ex.: `asyncio.gather` "
    "para chamadas em paralelo)."
)


_MSG_DIRETA = (
    "ferramenta direta, fora do execute. Chame-a como uma ferramenta normal do servidor "
    "(ao lado do execute), não com call_tool."
)


def _first_line(text: str | None) -> str:
    return (text or "").strip().splitlines()[0] if (text or "").strip() else ""


def _type_str(schema: dict) -> str:
    if "enum" in schema:
        return " | ".join(json.dumps(v, ensure_ascii=False) for v in schema["enum"])
    for key in ("anyOf", "oneOf"):
        if key in schema:
            return " | ".join(_type_str(s) for s in schema[key])
    t = schema.get("type", "any")
    if isinstance(t, list):
        return " | ".join(t)
    if t == "array" and isinstance(schema.get("items"), dict):
        return f"list[{_type_str(schema['items'])}]"
    if t == "object" and isinstance(schema.get("properties"), dict):
        return "{" + ", ".join(schema["properties"]) + "}"
    return t


def _render(spec: Tool, detail: str) -> str:
    """Uma tool no nível de detalhe pedido (brief < detailed < full)."""
    if detail == "full":
        return json.dumps(
            {"name": spec.name, "description": spec.description, "parameters": spec.parameters},
            ensure_ascii=False, indent=2,
        )
    if detail != "detailed":
        return f"- {spec.name}: {_first_line(spec.description)}"
    props = spec.parameters.get("properties") or {}
    required = set(spec.parameters.get("required") or [])
    linhas = [f"### {spec.name}", spec.description.strip() or "(sem descrição)"]
    if props:
        linhas.append("Parâmetros:")
    for nome, sch in props.items():
        extra = " (obrigatório)" if nome in required else ""
        if "default" in sch:
            extra += f" (padrão: {json.dumps(sch['default'], ensure_ascii=False)})"
        desc = f" — {sch['description']}" if sch.get("description") else ""
        linhas.append(f"- `{nome}`: {_type_str(sch)}{extra}{desc}")
    return "\n".join(linhas)


def _tokens(text: str) -> list[str]:
    from .rag.store import tokenize  # puro (sem deps)

    return [t for tok in tokenize(text) for t in (tok, *tok.split("_")) if t]


def _bm25(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """BM25 mínimo (sem deps) — o catálogo de tools é pequeno."""
    corpus = [_tokens(d) for d in docs]
    n = len(corpus)
    avgdl = sum(map(len, corpus)) / n if n else 0.0
    df: dict[str, int] = {}
    for toks in corpus:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    scores = []
    for toks in corpus:
        s = 0.0
        for q in set(_tokens(query)):
            f = toks.count(q)
            if not f:
                continue
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(toks) / (avgdl or 1)))
        scores.append(s)
    return scores


def _plain(out: Any) -> Any:
    """Converte o retorno de uma tool num valor que o sandbox aceita (JSON-like)."""
    if out is None or isinstance(out, (str, int, float, bool)):
        return out
    text = getattr(out, "text", None)  # Completion-like
    if isinstance(text, str):
        return text
    dump = getattr(out, "model_dump", None)  # Pydantic
    if callable(dump):
        return dump(mode="json")
    try:
        return json.loads(json.dumps(out, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return str(out)


class CodeMode:
    """Configuração do Code Mode do `serve_mcp`/`build_mcp_server`/`build_mcp_app`.

    - `limits`: limites do sandbox Monty (`max_feed_duration_secs`, `max_memory`,
      `max_recursion_depth`...). Padrão: 30 s e 100 MB por `execute`.
    - `search_limit`: máximo de resultados do `search`.
    - `discovery=False`: sem `search`/`get_schema` — o catálogo vai na descrição do
      `execute` (bom para poucas tools), montado a cada requisição com o `tool_filter`
      e o `tool_description` dela.
    - `execute_description`: substitui a descrição padrão do `execute`.
    - `direct`: nomes de tools que ficam FORA do sandbox, como tools comuns ao lado
      das meta-ferramentas. O `execute` não as chama e o `search` não as lista. É o
      jeito de manter um humano no circuito: o cliente (Claude, ChatGPT) pede
      aprovação a cada chamada de uma tool que altera dados (veja `Tool.annotations`),
      o que não acontece com chamadas dentro de um `execute` já aprovado.
    - `execute_annotations`: anotações MCP do `execute` — ex.: `{"readOnlyHint": True}`
      quando tudo que ficou no sandbox só lê. `search`/`get_schema` já são só leitura.
    """

    def __init__(
        self,
        *,
        limits: dict[str, Any] | None = None,
        search_limit: int = 8,
        discovery: bool = True,
        execute_description: str | None = None,
        direct: Iterable[str] | None = None,
        execute_annotations: dict[str, Any] | None = None,
    ) -> None:
        self.limits = {**DEFAULT_LIMITS, **(limits or {})}
        self.direct = frozenset(direct or ())
        self.execute_annotations = execute_annotations
        self.search_limit = search_limit
        self.discovery = discovery
        self.execute_description = execute_description

    def __repr__(self) -> str:
        return f"CodeMode(limits={self.limits!r}, search_limit={self.search_limit}, discovery={self.discovery})"

    def wrap(
        self,
        specs: list[Tool],
        funcs: dict[str, Callable[..., Any]],
        executar: Callable[[Callable[..., Any], dict | None], Any],
        *,
        tool_filter: Callable[[], Any] | None = None,
        tool_description: Callable[[str, str], str | None] | None = None,
    ) -> tuple[list[Tool], dict[str, Callable[..., Any]]]:
        """Troca o catálogo real pelas meta-ferramentas. `executar(fn, args)` é
        quem roda a tool de verdade (o mesmo do servidor: sync vai pra thread).
        `tool_filter()` (por chamada) devolve os nomes liberados ou `None` (todos);
        `tool_description(nome, descrição)` (por chamada) troca a descrição mostrada no
        `search`/`get_schema` (ex.: instruções do tenant)."""
        try:
            import pydantic_monty  # noqa: F401  (lazy; falha cedo, no build)
        except ImportError as exc:
            raise ImportError('Code Mode requer: pip install "jangada-ai[code-mode]"') from exc

        diretas = [s for s in specs if s.name in self.direct]
        specs = [s for s in specs if s.name not in self.direct]
        funcs = {n: f for n, f in funcs.items() if n not in self.direct}
        todas = list(specs)
        nomes_diretos = {s.name for s in diretas}
        limits, limite_busca = dict(self.limits), self.search_limit

        def _direta_liberada(nome: str) -> bool:
            # Tools `direct` ficam fora do sandbox. Avisar isso (em vez de "desconhecida")
            # evita o modelo insistir no call_tool; só para quem o filtro deixa ver.
            if nome not in nomes_diretos:
                return False
            nomes = tool_filter() if tool_filter is not None else None
            return nomes is None or nome in set(nomes)

        def _visiveis() -> list[Tool]:
            nomes = tool_filter() if tool_filter is not None else None
            lista = todas if nomes is None else [s for s in todas if s.name in set(nomes)]
            if tool_description is None:
                return lista
            return [replace(s, description=tool_description(s.name, s.description) or s.description)
                    for s in lista]

        async def search(query: str, limit: int | None = None, detail: Detail = "brief") -> str:
            """Procura ferramentas do servidor por texto (nome/descrição). Comece aqui; depois use get_schema e execute."""
            specs = _visiveis()
            scores = _bm25(query, [f"{s.name} {s.description}" for s in specs])
            ranked = [s for sc, s in sorted(zip(scores, specs), key=lambda p: -p[0]) if sc > 0]
            achados = ranked[: limit or limite_busca]
            if not achados:
                return f"Nenhuma ferramenta encontrada para {query!r} ({len(specs)} no total)."
            head = f"{len(achados)} de {len(specs)} ferramentas:"
            return "\n".join([head, *(_render(s, detail) for s in achados)])

        async def get_schema(tool_names: list[str], detail: Detail = "detailed") -> str:
            """Parâmetros (nomes, tipos, obrigatórios, padrões) das ferramentas informadas."""
            by_name = {s.name: s for s in _visiveis()}
            partes = []
            for nome in tool_names:
                s = by_name.get(nome)
                if s:
                    partes.append(_render(s, detail))
                elif _direta_liberada(nome):
                    partes.append(f"- {nome}: {_MSG_DIRETA}")
                else:
                    partes.append(f"- {nome}: ferramenta desconhecida")
            return "\n\n".join(partes)

        async def call_tool(name: str, params: dict | None = None) -> Any:
            fn = funcs.get(name) if any(s.name == name for s in _visiveis()) else None
            if fn is None:
                if _direta_liberada(name):
                    raise ValueError(f"{name}: {_MSG_DIRETA}")
                raise ValueError(f"ferramenta desconhecida: {name}")
            out = await executar(fn, params)
            return _plain(out)

        async def execute(code: str) -> str:
            from pydantic_monty import AsyncMonty, CollectString, MontyError

            saida = CollectString()
            try:
                async with AsyncMonty() as pool:
                    async with pool.checkout(limits=limits) as session:
                        res = await session.feed_run(
                            code, external_lookup={"call_tool": call_tool}, print_callback=saida,
                        )
            except MontyError as exc:
                prints = saida.output.strip()
                msg = exc.display() if hasattr(exc, "display") else str(exc)
                raise RuntimeError(f"{prints}\n\n{msg}".strip()) from None
            partes = [saida.output.rstrip()] if saida.output.strip() else []
            if res is not None:
                partes.append(res if isinstance(res, str) else json.dumps(
                    res, ensure_ascii=False, indent=2, default=str))
            return "\n".join(partes) or "(sem retorno — termine com `return valor`)"

        doc = self.execute_description or _EXECUTE_DOC
        exec_spec = to_tool(execute)
        if not self.discovery and self.execute_description is None:
            def _doc_execute() -> str:
                # Sem search/get_schema o catálogo vai na descrição do execute: monta a
                # cada requisição com o mesmo filtro (e as descrições por tenant) do
                # search/get_schema, senão uma tool bloqueada para o usuário apareceria.
                return doc + "\n\nFerramentas disponíveis:\n\n" + "\n\n".join(
                    _render(s, "detailed") for s in _visiveis())

            # Fora de uma requisição (sem filtro ativo) vale o catálogo inteiro, como antes.
            exec_spec.description = doc + "\n\nFerramentas disponíveis:\n\n" + "\n\n".join(
                _render(s, "detailed") for s in specs)
            setattr(exec_spec, _DESCRICAO_DINAMICA, _doc_execute)
        else:
            exec_spec.description = doc
        exec_spec.annotations = self.execute_annotations
        busca, esquema = to_tool(search), to_tool(get_schema)
        busca.annotations = esquema.annotations = {"readOnlyHint": True}

        meta = [busca, esquema, exec_spec] if self.discovery else [exec_spec]
        return meta + diretas, {s.name: s.func for s in meta + diretas}


# Atributo (interno) de uma meta-ferramenta cuja descrição depende da requisição:
# o servidor chama a função a cada `tools/list` em vez de usar `description`.
_DESCRICAO_DINAMICA = "_jangada_descricao_dinamica"


def descricao_atual(tool: Tool) -> str:
    """Descrição da tool para a requisição atual (dinâmica no Code Mode sem discovery)."""
    fn = getattr(tool, _DESCRICAO_DINAMICA, None)
    return fn() if callable(fn) else tool.description


def as_code_mode(code_mode: Any) -> CodeMode | None:
    """Normaliza o parâmetro `code_mode=` (False/None, True ou um `CodeMode`)."""
    if not code_mode:
        return None
    if code_mode is True:
        return CodeMode()
    if isinstance(code_mode, CodeMode):
        return code_mode
    raise TypeError(f"code_mode deve ser bool ou CodeMode, não {type(code_mode).__name__}")


__all__ = ["CodeMode", "DEFAULT_LIMITS", "as_code_mode", "descricao_atual"]
