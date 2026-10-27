# MCP Code Mode — o que checar

**Código:** `jangada_ai/mcp_code_mode.py` (`CodeMode`, `as_code_mode`), ligado em
`jangada_ai/mcp_server.py` (`code_mode=` em `build_mcp_server`/`build_mcp_app`/
`serve_mcp`). Testes: `tests/test_mcp_code_mode.py` (unidade + e2e stdio com o
`examples/mcp_code_mode_example.py`).

## Como funciona (resumo)

`CodeMode.wrap(specs, funcs, _executar)` troca o catálogo por `search` (BM25
próprio, sem deps), `get_schema` e `execute`. O `execute` abre um `AsyncMonty()`
por chamada (~8 ms: pool de subprocessos), faz `checkout(limits=...)` e
`feed_run(code, external_lookup={"call_tool": ...}, print_callback=CollectString())`.
`MontyError` vira `RuntimeError` com `exc.display()` (traceback) → o servidor
devolve resultado `isError`.

## Pesquisar SEMPRE antes de mexer

- [ ] **`pydantic-monty`** (https://github.com/pydantic/monty, Context7
  `/pydantic/monty`) — biblioteca nova, API ainda mexe. Confirmado na **1.4.0**
  (2026-10-27):
  - `AsyncMonty()` (async context manager) → `pool.checkout(*, limits=...)` →
    `session.feed_run(code, *, inputs=, external_lookup=, print_callback=, ...)`.
  - Chaves aceitas em `limits`: `max_feed_duration_secs`, `max_turn_duration_secs`,
    `max_memory`, `gc_interval`, `max_recursion_depth`, `max_suspensions`,
    `max_total_sleep_secs`. ⚠️ A doc/README ainda cita `max_duration_secs`, que
    **levanta `ValueError`** na 1.4.0 — confira na API instalada, não na doc.
  - `return` no nível do módulo e `await` top-level funcionam; `asyncio.gather`
    também. Objetos não-primitivos devolvidos pelas host functions levantam
    `TypeError` (por isso o `_plain()` converte tudo para JSON-like).
  - Filesystem negado por padrão (`PermissionError`); confira se `os_policy`/
    `mount` mudaram de padrão.
- [ ] **FastMCP Code Mode** (referência de UX, `fastmcp.experimental.transforms.code_mode`,
  https://gofastmcp.com/servers/transforms/code-mode): nomes das meta-tools
  (`search`/`get_schema`/`execute`), níveis `brief`/`detailed`/`full`, discovery
  tools extras (`ListTools`, `GetTags`). Se o padrão de mercado mudar, alinhe.
- [ ] **Cloudflare Code Mode / Anthropic "code execution with MCP"** — o padrão
  em si (search + execute). Ver se surgiu convenção oficial no spec MCP.
- [ ] **Pacote `mcp`** 1.x e 2.x: o e2e (`test_e2e_stdio_via_mcpclient`) deve
  passar nas duas — rode com `mcp<2` também.

## Ideias não feitas (decidir antes de implementar)

- Reusar um `AsyncMonty` por servidor (lifespan) em vez de um por `execute`.
- Type-check do código antes de rodar (`type_check=True` + stubs gerados dos schemas).
- Tags/categorias nas tools (`GetTags` do FastMCP).
