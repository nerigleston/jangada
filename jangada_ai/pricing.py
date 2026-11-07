"""Tabela de preços (aproximada) e cálculo de custo por chamada.

ATENÇÃO: preços de API mudam com frequência. Os valores aqui são um retrato
aproximado (USD por 1M de tokens) e servem de ponto de partida. Verifique a
página de preços do provider e sobrescreva com `register_price()` quando
precisar de exatidão para billing.

A tabela embutida abaixo é o **fallback offline** (sempre disponível, sem rede no
import). Os preços mais recentes (publicados sem precisar atualizar a lib) chegam
de duas formas:

- **Automático** (padrão): a primeira vez que um custo é calculado (logo abaixo de
  cada chamada de provider, em `compute_cost`), a lib dispara **em background** um
  refresh do catálogo remoto, cacheado por **1 dia**. O usuário não escreve nada; o
  `import` não toca a rede; a chamada não trava (as primeiras usam o embutido até o
  refresh terminar). Desligue com a env `JANGADA_NO_PRICE_REFRESH=1`.
- **Manual** (`refresh_prices()`): para controle explícito/síncrono (ex.: garantir
  preços frescos no boot, ou forçar com `force=True`).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import warnings
from pathlib import Path

# URL padrão do catálogo de preços publicado (atualizado pela manutenção diária,
# sem exigir release da lib). Pode ser trocada por env JANGADA_PRICES_URL.
DEFAULT_PRICES_URL = "https://jangada.dev.br/prices.json"

# Auto-refresh: dispara no máximo UMA vez por processo (e a rede em si, no máximo
# 1x/dia por causa do cache em disco). Em background, nunca trava a chamada.
_auto_refresh_started = False
_auto_refresh_lock = threading.Lock()

# Cada regra de token é a tupla `(regex, (input_per_mtok, output_per_mtok) | None,
# extras, origem)`. Primeira regra que casa vence. `None` no preço = "modelo
# conhecido, mas SEM preço por token" (ex.: geração de imagem cobrada por imagem) —
# devolve `None` em vez de herdar o preço errado da regra genérica. `extras` traz
# campos opcionais (`cache_read`, `cache_write`, `above_200k`). `origem` é
# "user" | "remote" | "embedded" (o refresh remoto SUBSTITUI só as regras remotas).
_PRICES: list[tuple] = []

# (regex do modelo, usd_por_minuto, origem). Transcrição Whisper/gpt-4o-transcribe é
# cobrada por MINUTO de áudio, não por token. Só entra no custo quando o usage
# traz 'audio_seconds' (ver os providers de transcrição). Primeira regra vence.
_AUDIO_PRICES: list[tuple] = []

# Taxas POR CHAMADA de tools nativas (server-side): busca na web, file search...
# Cobradas À PARTE dos tokens, a partir de `usage["server_tool_requests"]`
# (`{"web_search": n, ...}`, preenchido pelos adapters). Cada regra é a tupla
# `(tool, regex_do_modelo | None, providers | None, usd_por_chamada, unidade,
# origem)`. `unidade`: "request" (cobra por chamada) ou "prompt" (cobra UMA vez
# por resposta que usou a tool — ex.: grounding do Gemini 2.5). Primeira que casa
# vence. Cotas gratuitas (ex.: Gemini) NÃO são descontadas — conservador.
_TOOL_FEES: list[tuple] = []
_FEE_UNITS = ("request", "prompt")

_tables_lock = threading.Lock()  # escrita; leitura itera sobre um snapshot da lista

# Limites defensivos para catálogos (o remoto é conteúdo de rede).
_MAX_PAYLOAD_BYTES = 2_000_000
_MAX_RULES = 5_000
_MAX_PATTERN_LEN = 200
_MAX_PRICE = 100_000.0
# quantificador aninhado tipo (a+)+ / (a*)* / (a{1,9})+ — o clássico de ReDoS
_NESTED_QUANT = re.compile(r"[+*}]\)[+*{]|[+*][+*]")
_EXTRA_KEYS = ("cache_read", "cache_write")


def _num(v, *, allow_none: bool = False) -> float | None:
    """Converte para float finito em [0, _MAX_PRICE]; levanta ValueError se inválido."""
    if v is None:
        if allow_none:
            return None
        raise ValueError("preço ausente")
    if isinstance(v, bool):
        raise ValueError("preço booleano")
    f = float(v)
    if f != f or f in (float("inf"), float("-inf")) or f < 0 or f > _MAX_PRICE:
        raise ValueError(f"preço fora da faixa: {v!r}")
    return f


def _compile(pattern, *, catalog: bool) -> re.Pattern[str]:
    """Compila o padrão de um modelo.

    Em CATÁLOGOS (`load_prices`: embutido/remoto) o padrão ganha fronteiras
    implícitas: não pode estar colado a outra letra/dígito à esquerda, nem seguido
    de letra/dígito/ponto à direita. Assim `o3` não casa `foo3`, `gpt-5` não casa
    `gpt-5.7` (versão ainda sem regra → `None`, honesto) e `glm-4.5` não casa
    `glm-4.5v` — mas sufixos com `-`/`:`/`@` (datas, `-latest`, `-v1:0`) seguem
    casando. Casamento sem diferenciar maiúsculas (`Llama-3.3-70B`). Padrões de
    `register_price` (do usuário) ficam como vieram, só com IGNORECASE a menos.
    """
    if not isinstance(pattern, str) or not pattern:
        raise ValueError("pattern vazio/não-string")
    if not catalog:
        return re.compile(pattern)
    if len(pattern) > _MAX_PATTERN_LEN or _NESTED_QUANT.search(pattern):
        raise ValueError("pattern rejeitado (longo demais ou quantificador aninhado)")
    body = pattern
    if not body.startswith("^"):
        body = r"(?<![A-Za-z0-9])(?:" + body
    else:
        body = "(?:" + body
    body += ")"
    if not pattern.endswith("$"):
        body += r"(?![\w.])"
    rx = re.compile(body, re.IGNORECASE)
    _RX_SRC[rx] = pattern
    return rx


# regex compilada -> padrão original (o `.pattern` de uma regra de catálogo traz as
# fronteiras implícitas; export/avisos usam o original).
_RX_SRC: dict[re.Pattern[str], str] = {}


def _src(rx: re.Pattern[str]) -> str:
    return _RX_SRC.get(rx, rx.pattern)


def _extras(item: dict) -> dict:
    out: dict = {}
    for k in _EXTRA_KEYS:
        if item.get(k) is not None:
            out[k] = _num(item[k])
    above = item.get("above_200k")
    if above is not None:
        out["above_200k"] = (_num(above[0]), _num(above[1]))
    return out


def register_price(
    pattern: str,
    input_per_mtok: float | None,
    output_per_mtok: float | None,
    *,
    cache_read: float | None = None,
    cache_write: float | None = None,
    above_200k: tuple[float, float] | None = None,
) -> None:
    """Registra/sobrescreve preço por token (no início, tem prioridade).

    `input_per_mtok=None` marca o modelo como "sem preço por token" (custo `None`).
    Opcionais (USD por 1M): `cache_read`/`cache_write` (tokens de cache) e
    `above_200k=(input, output)` (faixa de contexto longo, prompts > 200k tokens).
    """
    global _PRICES
    price = None if input_per_mtok is None else (float(input_per_mtok), float(output_per_mtok or 0.0))
    extras = _extras({"cache_read": cache_read, "cache_write": cache_write, "above_200k": above_200k})
    entry = (_compile(pattern, catalog=False), price, extras, "user")
    with _tables_lock:
        _PRICES = [entry, *_PRICES]


def register_tool_fee(
    tool: str,
    usd_per_1k: float,
    *,
    model: str | None = None,
    provider: str | list[str] | None = None,
    unit: str = "request",
) -> None:
    """Registra/sobrescreve a taxa por chamada de uma tool NATIVA (no início, tem
    prioridade). `usd_per_1k` = USD por 1000 chamadas. `model` = regex do modelo
    (opcional); `provider` = nome(s) do provider (opcional — só casa quando o custo
    é calculado com `provider=`). `unit="prompt"` cobra 1x por resposta."""
    global _TOOL_FEES
    if unit not in _FEE_UNITS:
        raise ValueError(f"unit deve ser um de {_FEE_UNITS}")
    rx = _compile(model, catalog=False) if model else None
    provs = _providers(provider)
    entry = (str(tool), rx, provs, _num(usd_per_1k) / 1000.0, unit, "user")
    with _tables_lock:
        _TOOL_FEES = [entry, *_TOOL_FEES]


def _providers(v) -> frozenset[str] | None:
    if v is None:
        return None
    if isinstance(v, str):
        return frozenset({v.lower()})
    if isinstance(v, (list, tuple, set, frozenset)) and all(isinstance(x, str) for x in v):
        return frozenset(x.lower() for x in v)
    raise ValueError("provider deve ser str ou lista de str")


def _parse_tool_fees(data, source: str) -> list[tuple]:
    """`tool_fees` do catálogo -> regras em ordem de PRIORIDADE (a última do arquivo
    primeiro). Entradas malformadas são ignoradas; nunca levanta."""
    if not isinstance(data, dict):
        return []
    items = data.get("tool_fees") or []
    out: list[tuple] = []
    for item in (items if isinstance(items, list) else [])[:_MAX_RULES]:
        try:
            tool = item["tool"]
            if not isinstance(tool, str) or not tool:
                continue
            unit = item.get("unit") or "request"
            if unit not in _FEE_UNITS:
                continue
            pat = item.get("model")
            rx = _compile(pat, catalog=True) if pat else None
            out.append((tool, rx, _providers(item.get("provider")),
                        _num(item["usd_per_1k"]) / 1000.0, unit, source))
        except (KeyError, TypeError, ValueError, re.error, AttributeError):
            continue
    out.reverse()
    return out


def tool_fee_for(tool: str, model: str, provider: str | None = None) -> tuple[float, str] | None:
    """(USD por chamada, unidade) da tool nativa para o modelo/provider, ou `None`."""
    prov = (provider or "").lower() or None
    for entry in _TOOL_FEES:  # lista trocada por inteiro (nunca mutada) → iteração segura
        t, rx, provs, fee, unit = entry[:5]
        if t != tool:
            continue
        if provs is not None and (prov is None or prov not in provs) and rx is None:
            continue  # regra só por provider: exige saber o provider
        if provs is not None and prov is not None and prov not in provs:
            continue
        if rx is not None and not rx.search(model or ""):
            continue
        return fee, unit
    return None


def _tool_fees_cost(model: str, usage: dict, provider: str | None) -> float:
    reqs = usage.get("server_tool_requests")
    if not isinstance(reqs, dict):
        return 0.0
    total = 0.0
    for tool, n in reqs.items():
        try:
            n = float(n)
        except (TypeError, ValueError):
            continue
        if not n or n != n or n < 0:
            continue
        found = tool_fee_for(str(tool), model, provider)
        if found is None:
            continue
        fee, unit = found
        total += fee if unit == "prompt" else fee * n
    return total


def register_audio_price(pattern: str, usd_per_minute: float) -> None:
    """Registra/sobrescreve preço de transcrição POR MINUTO (no início, tem prioridade)."""
    global _AUDIO_PRICES
    entry = (_compile(pattern, catalog=False), float(usd_per_minute), "user")
    with _tables_lock:
        _AUDIO_PRICES = [entry, *_AUDIO_PRICES]


def export_prices() -> dict:
    """Serializa a tabela atual num dict JSON-able (formato do `prices.json`).

    A ordem segue a de REGISTRO (genérico antes, específico depois) — replayar
    essa lista com `load_prices`/`register_price` reconstrói a precedência (a
    primeira regra que casa vence). É o que a manutenção diária usa para gerar o
    `prices.json` publicado a partir da tabela embutida.
    """
    token = []
    for entry in reversed(list(_PRICES)):
        rx, price, extras = entry[0], entry[1], (entry[2] if len(entry) > 2 else {})
        item: dict = {"pattern": _src(rx)}
        item["input"], item["output"] = (None, None) if price is None else price
        for k in _EXTRA_KEYS:
            if k in extras:
                item[k] = extras[k]
        if "above_200k" in extras:
            item["above_200k"] = list(extras["above_200k"])
        token.append(item)
    return {
        "version": 1,
        "token": token,
        "audio": [
            {"pattern": _src(e[0]), "per_minute": e[1]}
            for e in reversed(list(_AUDIO_PRICES))
        ],
        "tool_fees": [_fee_item(e) for e in reversed(list(_TOOL_FEES))],
    }


def _fee_item(e: tuple) -> dict:
    item: dict = {"tool": e[0], "usd_per_1k": round(e[3] * 1000.0, 10)}
    if e[1] is not None:
        item["model"] = _src(e[1])
    if e[2] is not None:
        provs = sorted(e[2])
        item["provider"] = provs[0] if len(provs) == 1 else provs
    if e[4] != "request":
        item["unit"] = e[4]
    return item


def _parse_catalog(data, source: str) -> tuple[list[tuple], list[tuple], list[str], list[str]]:
    """Valida um catálogo e devolve (regras_token, regras_audio, padrões_token,
    padrões_audio) já na ordem de PRIORIDADE (último do arquivo primeiro). Entradas
    malformadas são ignoradas; nunca levanta."""
    if not isinstance(data, dict):
        return [], [], [], []
    token: list[tuple] = []
    tpat: list[str] = []
    items = data.get("token") or []
    for item in (items if isinstance(items, list) else [])[:_MAX_RULES]:
        try:
            rx = _compile(item["pattern"], catalog=True)
            if item.get("skip") or item.get("input") is None:
                price = None  # modelo conhecido SEM preço por token
            else:
                price = (_num(item["input"]), _num(item["output"]))
            token.append((rx, price, _extras(item), source))
            tpat.append(item["pattern"])
        except (KeyError, TypeError, ValueError, IndexError, re.error, AttributeError):
            continue
    audio: list[tuple] = []
    apat: list[str] = []
    items = data.get("audio") or []
    for item in (items if isinstance(items, list) else [])[:_MAX_RULES]:
        try:
            audio.append((_compile(item["pattern"], catalog=True), _num(item["per_minute"]), source))
            apat.append(item["pattern"])
        except (KeyError, TypeError, ValueError, re.error, AttributeError):
            continue
    token.reverse()
    audio.reverse()
    return token, audio, tpat, apat


def load_prices(data: dict, *, _source: str = "user") -> int:
    """Sobrepõe a tabela com um dict no formato de `export_prices`.

    As regras entram NA FRENTE (prioridade sobre o que já existe), com a última do
    arquivo vencendo — mesma semântica de replayar `register_price`. Retorna quantas
    regras aplicou. Ignora entradas malformadas (tipo errado, preço negativo/NaN,
    regex inválida ou suspeita) — **não levanta**.

    Campos por regra de token: `pattern`, `input`, `output` (USD/1M) e, opcionais,
    `cache_read`, `cache_write`, `above_200k: [input, output]`. `input: null` (ou
    `skip: true`) marca "modelo sem preço por token" → custo `None`.

    `tool_fees` (opcional): taxas por chamada de tools nativas — `{"tool":
    "web_search", "usd_per_1k": 10, "model": "claude", "provider": "anthropic",
    "unit": "request"|"prompt"}` (ver `register_tool_fee`). Catálogos antigos sem a
    chave continuam válidos, e versões antigas da lib ignoram a chave.
    """
    global _PRICES, _AUDIO_PRICES, _TOOL_FEES
    token, audio, tpat, apat = _parse_catalog(data, _source)
    fees = _parse_tool_fees(data, _source)
    with _tables_lock:
        if fees or _source == "remote":
            if _source == "remote":
                fuser = [e for e in _TOOL_FEES if e[5] == "user"]
                frest = [e for e in _TOOL_FEES if e[5] == "embedded"]
                _TOOL_FEES = [*fuser, *fees, *frest]
            else:
                _TOOL_FEES = [*fees, *_TOOL_FEES]
        if _source == "remote":
            # SUBSTITUI o lote remoto anterior (refresh repetido não acumula) e
            # mantém a precedência: usuário > remoto > embutido.
            user = [e for e in _PRICES if len(e) < 4 or e[3] == "user"]
            rest = [e for e in _PRICES if len(e) >= 4 and e[3] == "embedded"]
            _PRICES = [*user, *token, *rest]
            auser = [e for e in _AUDIO_PRICES if len(e) < 3 or e[2] == "user"]
            arest = [e for e in _AUDIO_PRICES if len(e) >= 3 and e[2] == "embedded"]
            _AUDIO_PRICES = [*auser, *audio, *arest]
        else:
            _PRICES = [*token, *_PRICES]
            _AUDIO_PRICES = [*audio, *_AUDIO_PRICES]
    _warn_shadowed(tpat, "token")
    _warn_shadowed(apat, "áudio")
    return len(token) + len(audio) + len(fees)


def _warn_shadowed(patterns: list[str], kind: str) -> None:
    """Avisa quando um catálogo vem FORA DE ORDEM: uma regra específica ofuscada por
    uma genérica listada DEPOIS dela no mesmo lote.

    Convenção: genérico ANTES, específico DEPOIS. A entrada que vem DEPOIS no arquivo
    ganha prioridade — então uma genérica posterior a uma específica que ela casa faz
    o preço genérico ser cobrado no lugar, **silenciosamente** (ex.: `glm-4.7` depois
    de `glm-4.7-flash` → cobra `glm-4.7`).

    A checagem é feita **só sobre o lote carregado** (não sobre a tabela global): valida
    a ordenação interna do catálogo, sem falso-positivar por sobreposição entre catálogos
    (ex.: recarregar o embutido, ou o remoto sobrepondo o embutido).
    """
    compiladas: list[tuple[str, re.Pattern[str]]] = []
    for p in patterns:
        try:
            compiladas.append((p, _compile(p, catalog=True)))
        except (re.error, ValueError):
            continue
    for i, (pi, _) in enumerate(compiladas):
        if re.search(r"\(\?[=!<]", pi):
            continue  # padrão com lookaround: não dá pra derivar um "modelo representante"
        # "modelo representante" do padrão: desescapa (\. -> .) e tira âncoras, pra
        # testar sobreposição de forma robusta a metacaracteres de regex.
        amostra = re.sub(r"\\(.)", r"\1", pi).strip("^$")
        for pk, rk in compiladas[i + 1:]:  # posterior no arquivo = maior prioridade
            if pk != pi and rk.search(amostra):
                warnings.warn(
                    f"[jangada.pricing] regra de preço ({kind}) '{pi}' está ofuscada por "
                    f"'{pk}', listada depois no catálogo (logo, maior prioridade) e que "
                    f"também casa '{pi}' — o preço de '{pk}' será cobrado no lugar. Liste "
                    f"o padrão GENÉRICO antes do específico.",
                    stacklevel=3,
                )
                break  # um aviso por regra ofuscada basta


def _cache_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(base) / "jangada" / "prices.json"


def _url_segura(url: str) -> bool:
    """Só `https://` — ou `http://` para localhost (dev). Nada de `file://` etc."""
    try:
        from urllib.parse import urlparse

        u = urlparse(url)
    except Exception:
        return False
    if u.scheme == "https":
        return bool(u.hostname)
    return u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1", "::1")


def _catalogo_valido(data) -> bool:
    return isinstance(data, dict) and (
        isinstance(data.get("token"), list) or isinstance(data.get("audio"), list)
    )


def _ler_cache(cache: Path) -> dict | None:
    try:
        if cache.stat().st_size > _MAX_PAYLOAD_BYTES:
            return None
        data = json.loads(cache.read_text(encoding="utf-8"))
        return data if _catalogo_valido(data) else None
    except Exception:
        return None


def refresh_prices(
    url: str | None = None,
    *,
    ttl: float = 86400.0,
    timeout: float = 5.0,
    force: bool = False,
) -> bool:
    """Busca o `prices.json` publicado e sobrepõe a tabela embutida.

    Mantém a lib atualizada com os preços do dia SEM precisar dar `pip install -U`:
    a tabela embutida é só o fallback offline; esta função puxa o catálogo remoto
    (atualizado pela manutenção diária) e o aplica por cima. Cada refresh
    **substitui** o lote remoto anterior (não acumula regras); `register_price` do
    usuário continua com prioridade sobre o remoto.

    Por padrão a lib já faz isto **automaticamente** na primeira vez que calcula um
    custo (ver `_maybe_auto_refresh`: o cache local entra na hora e a rede roda em
    background); use esta função direto só para
    controle explícito/síncrono (boot do app, `force=True`, URL custom). Nunca roda
    no import.

    - `url`: de onde baixar. Default: env `JANGADA_PRICES_URL` ou `DEFAULT_PRICES_URL`.
      Precisa ser `https://` (ou `http://localhost`); outra coisa é ignorada.
    - `ttl`: usa o cache local (`~/.cache/jangada/prices.json`) sem rede enquanto
      estiver mais novo que `ttl` segundos (padrão 24h).
    - `timeout`: timeout da requisição (s).
    - `force`: ignora o cache e rebusca da rede.

    Resiliente: se a rede falhar, cai para o cache (mesmo vencido) e, se não houver,
    para a tabela embutida — **nunca levanta**. O payload é validado (tamanho, tipo,
    números finitos ≥ 0, regex curta e sem quantificador aninhado). Retorna `True`
    se aplicou preços (de rede ou cache), `False` se ficou só no embutido.
    """
    try:
        url = url or os.environ.get("JANGADA_PRICES_URL") or DEFAULT_PRICES_URL
        cache = _cache_path()
        data: dict | None = None

        if not force and cache.exists():
            try:
                if (time.time() - cache.stat().st_mtime) < ttl:
                    data = _ler_cache(cache)
            except Exception:
                data = None

        if data is None and _url_segura(url):
            try:
                import urllib.request  # preguiçoso (stdlib, sem dep nova)

                with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
                    blob = resp.read(_MAX_PAYLOAD_BYTES + 1)
                if len(blob) > _MAX_PAYLOAD_BYTES:
                    raise ValueError("prices.json remoto grande demais")
                raw = blob.decode("utf-8")
                parsed = json.loads(raw)
                if not _catalogo_valido(parsed):
                    raise ValueError("prices.json remoto com formato inesperado")
                data = parsed
                try:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cache.with_suffix(".tmp")
                    tmp.write_text(raw, encoding="utf-8")
                    os.replace(tmp, cache)  # escrita atômica (processos concorrentes)
                except Exception:
                    pass  # cache é best-effort
            except Exception:
                data = None
        if data is None and cache.exists():  # rede falhou/URL recusada: cache vencido
            data = _ler_cache(cache)

        if not data:
            return False
        return load_prices(data, _source="remote") > 0
    except Exception:
        return False


def _carregar_cache_local(ttl: float = 86400.0) -> bool:
    """Aplica o `prices.json` do cache em disco, de forma SÍNCRONA (só leitura local).

    Usado na 1ª chamada de `compute_cost` do processo, antes de calcular: sem isso,
    o 1º custo saía da tabela embutida (modelo novo → `None`, ou casando uma regra
    genérica errada) porque a thread de refresh ainda não tinha terminado, mesmo com
    um cache válido em disco. Aplica o cache mesmo vencido (é mais novo que o
    embutido). Retorna `True` se o cache existe, é válido e ainda está dentro do
    `ttl` (aí não precisa ir à rede); `False` caso contrário. Nunca levanta.
    """
    try:
        cache = _cache_path()
        if not cache.exists():
            return False
        data = _ler_cache(cache)
        if not data:
            return False
        load_prices(data, _source="remote")
        return (time.time() - cache.stat().st_mtime) < ttl
    except Exception:
        return False


def _maybe_auto_refresh() -> None:
    """Atualiza a tabela de preços na 1ª chamada do processo (no máximo 1x).

    Chamado de dentro de `compute_cost` (logo abaixo de cada chamada de provider).
    Duas etapas:

    1. **Síncrona e local**: se houver cache em disco válido
       (`~/.cache/jangada/prices.json`), aplica-o ANTES do 1º cálculo, mesmo vencido.
       É só leitura de arquivo, então não pesa; e evita que o 1º custo do processo
       saia da tabela embutida enquanto a busca remota ainda não terminou.
    2. **Rede em background**: só se o cache estiver vencido (TTL 1 dia) ou ausente,
       `refresh_prices()` roda numa thread daemon. Até ela terminar vale o cache (ou
       o embutido, se não houver cache).

    Threads concorrentes na 1ª chamada esperam a etapa 1 (lock), então nenhuma
    calcula com a tabela velha. Desligue tudo com a env `JANGADA_NO_PRICE_REFRESH=1`.
    """
    global _auto_refresh_started
    if _auto_refresh_started:
        return
    if os.environ.get("JANGADA_NO_PRICE_REFRESH", "").lower() in ("1", "true", "yes"):
        return
    with _auto_refresh_lock:
        if _auto_refresh_started:
            return
        try:
            cache_fresco = _carregar_cache_local()
        finally:
            _auto_refresh_started = True
    if cache_fresco:
        return

    def _run() -> None:
        try:
            refresh_prices()  # cache vencido/ausente: vai à rede; nunca levanta
        except Exception:
            pass

    threading.Thread(target=_run, name="jangada-price-refresh", daemon=True).start()


def _rule_for(model: str) -> tuple | None:
    for entry in _PRICES:  # a lista é trocada por inteiro (nunca mutada) → iteração segura
        if entry[0].search(model):
            return entry
    return None


def price_for(model: str) -> tuple[float, float] | None:
    """(input, output) em USD por 1M tokens, ou `None` (sem regra / modelo marcado
    como sem preço por token)."""
    entry = _rule_for(model or "")
    return entry[1] if entry else None


def audio_price_for(model: str) -> float | None:
    """Preço de transcrição em USD por minuto, se houver regra para o modelo."""
    for entry in _AUDIO_PRICES:
        if entry[0].search(model or ""):
            return entry[1]
    return None


# Multiplicadores de cache (× preço de input) usados quando a REGRA não traz
# `cache_read`/`cache_write` explícitos. Fontes (2026-09): Anthropic pricing (hit
# 0.1×, write 5m 1.25×); Gemini API pricing (context caching = 0.1× do input);
# OpenAI pricing (cached input: gpt-5* 0.1×; gpt-4o/o1/o3-mini 0.5×; gpt-4.1/o3/
# o4-mini 0.25×; modelos *-pro não têm desconto). Família desconhecida: 1.0× (sem
# desconto — conservador, nunca subestima). Primeira regra que casa vence.
_CACHE_MULT: list[tuple[re.Pattern[str], tuple[float, float]]] = [
    (re.compile(r"claude", re.I), (0.1, 1.25)),
    (re.compile(r"gemini", re.I), (0.1, 1.0)),
    (re.compile(r"(gpt-[5-9]|o\d)[\w.-]*-pro", re.I), (1.0, 1.0)),
    (re.compile(r"gpt-[5-9]", re.I), (0.1, 1.0)),
    (re.compile(r"gpt-4\.1|(?<![a-z0-9])o3(?!-mini)|(?<![a-z0-9])o4-mini", re.I), (0.25, 1.0)),
    (re.compile(r"gpt-4o|(?<![a-z0-9])o1|(?<![a-z0-9])o3-mini", re.I), (0.5, 1.0)),
]


def _cache_mult(model: str) -> tuple[float, float]:
    for rx, mult in _CACHE_MULT:
        if rx.search(model):
            return mult
    return (1.0, 1.0)


def _tok(usage: dict, key: str) -> float:
    v = usage.get(key)
    try:
        v = float(v) if v else 0.0
    except (TypeError, ValueError):
        return 0.0
    return v if v > 0 and v == v else 0.0


def compute_cost(model: str, usage: dict | None, *, provider: str | None = None) -> float | None:
    """Custo em USD a partir do usage.

    Dois regimes, sem dupla contagem:
    - **Áudio por minuto** (transcrição): quando `usage['audio_seconds']` existe e
      o modelo tem preço de áudio, cobra `segundos/60 * preço_por_minuto` e ignora
      tokens (modelos token-based de transcrição também caem aqui se trouxerem
      duração — ver providers).
    - **Tokens** (texto, e imagem que os providers já contam como input tokens).

    Contrato do `usage` (normalizado pelos adapters):
    - `input_tokens`: TOTAL de input, **incluindo** os tokens de cache.
    - `cache_read_tokens` / `cache_write_tokens` (opcionais): subconjuntos do input
      lidos do / gravados no cache de prompt.
    - `output_tokens`: TOTAL de output, **incluindo** raciocínio/thinking.
    - `reasoning_tokens` (opcional): subconjunto do output — só informativo, não é
      cobrado de novo.

    `custo = (input - cache_read - cache_write)*p_in + cache_read*p_cache_read +
    cache_write*p_cache_write + output*p_out`. Os preços de cache vêm da regra
    (`cache_read`/`cache_write`) ou, se ausentes, de um multiplicador por família
    (ver `_CACHE_MULT`; desconhecido = sem desconto). Regras com `above_200k` usam a
    faixa de contexto longo quando `input_tokens > 200_000`. Nunca negativo.

    **Tools nativas**: `usage["server_tool_requests"]` (`{"web_search": n}`) soma a
    taxa por chamada da tabela `tool_fees` (ver `register_tool_fee`). `provider=`
    desambigua regras por provider; sem ele, só regras com regex de modelo casam.
    Tool sem taxa conhecida não soma nada (o custo dos tokens continua).

    Retorna `None` quando não há como estimar (modelo fora das tabelas, ou usage
    sem tokens nem duração) — honesto, não inventa preço.
    """
    _maybe_auto_refresh()  # 1x por processo: cache local na hora, rede em background
    if not usage:
        return None
    model = model or ""
    secs = usage.get("audio_seconds")
    if secs:
        ap = audio_price_for(model)
        if ap is not None:
            return max(0.0, (float(secs) / 60.0) * ap)
        # tem duração mas sem preço de áudio: tenta cair para tokens, se houver.
    entry = _rule_for(model)
    if entry is None or entry[1] is None:
        return None
    p_in, p_out = entry[1]
    extras = entry[2] if len(entry) > 2 else {}
    inp = _tok(usage, "input_tokens")
    out = _tok(usage, "output_tokens")
    if not inp and not out:
        return None
    p_read = extras.get("cache_read")
    p_write = extras.get("cache_write")
    above = extras.get("above_200k")
    if above and inp > 200_000:
        escala = (above[0] / p_in) if p_in else 1.0
        p_in, p_out = above
        p_read = p_read * escala if p_read is not None else None
        p_write = p_write * escala if p_write is not None else None
    m_read, m_write = _cache_mult(model)
    if p_read is None:
        p_read = p_in * m_read
    if p_write is None:
        p_write = p_in * m_write
    c_read = min(_tok(usage, "cache_read_tokens"), inp)
    c_write = min(_tok(usage, "cache_write_tokens"), inp - c_read)
    plain = max(0.0, inp - c_read - c_write)
    total = plain * p_in + c_read * p_read + c_write * p_write + out * p_out
    return max(0.0, total) / 1_000_000 + _tool_fees_cost(model, usage, provider)


# ---------- catálogo embutido (fallback offline) — carregado do prices.json ----
# FONTE ÚNICA: os preços ficam num JSON, não mais hardcoded aqui. `prices.json`
# (empacotado junto da lib) é o **fallback offline** e é carregado no import via
# `load_prices`. Em runtime, o catálogo publicado em jangada.dev.br/prices.json
# (atualizado sem release) sobrepõe este embutido (ver refresh_prices/auto-refresh).
#
# Para ATUALIZAR preço/modelo: edite o JSON, NÃO este arquivo. O snapshot embutido
# (`jangada_ai/prices.json`) é sincronizado do JSON servido na LP a cada release da
# lib — ver maintenance/pricing.md (seção ARQUITETURA).
#
# Ordem das listas no JSON: GENÉRICO antes, ESPECÍFICO depois (load_prices PREPENDE,
# então o específico fica na frente e vence — ex.: gpt-4o-mini vence gpt-4o).

def _load_embedded_prices() -> None:
    """Carrega o `prices.json` empacotado como fallback offline (sem rede)."""
    try:
        from importlib.resources import files

        raw = files("jangada_ai").joinpath("prices.json").read_text(encoding="utf-8")
        load_prices(json.loads(raw), _source="embedded")
    except Exception:
        # sem o arquivo (cenário muito raro): a lib segue funcionando, só sem
        # tabela base — custo cai para None até um refresh_prices/register_price.
        pass


_load_embedded_prices()
