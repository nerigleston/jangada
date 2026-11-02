"""Exporta casos de conformidade da jangada (Python) para o port JS/TS.

Gera JSON com entradas e saídas esperadas das partes determinísticas da lib
(template, classify, compute_cost, apply_profile) e copia o catálogo de preços
embutido. Os testes do `jangada-js` leem esses arquivos: quando o comportamento
do Python muda, regenere e o teste do JS quebra até o port acompanhar.

Uso (da raiz do jangada/):
    python scripts/export-conformance.py [--saida ../jangada-js/conformance]

Não usa rede: desliga o refresh remoto de preços antes de importar a lib.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["JANGADA_NO_PRICE_REFRESH"] = "1"
os.environ["JANGADA_NO_DOTENV"] = "1"

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from jangada_ai import Template, __version__ as _versao  # noqa: E402
from jangada_ai import errors, pricing, profiles  # noqa: E402


# ---------- template ----------
_OBJ = {"nome": "Ana", "cliente": {"nome": "Bia", "endereco": {"cidade": "Recife"}}, "n": 3, "itens": ["a", "b"]}

_TEMPLATE_CASOS = [
    ("Olá, {{ nome }}!", _OBJ, True),
    ("Olá, {{nome}}!", _OBJ, True),
    ("{{  cliente.nome  }} mora em {{ cliente.endereco.cidade }}", _OBJ, True),
    ("Total: {{ n }}", _OBJ, True),
    ("{{ nome }} e {{ nome }}", _OBJ, True),
    ("sem placeholders", _OBJ, True),
    ("{{ falta }}", _OBJ, True),
    ("{{ falta }}", _OBJ, False),
    ("{{ cliente.falta }}", _OBJ, True),
    ("{{ cliente.falta }}", _OBJ, False),
    ("{{ cliente._segredo }}", _OBJ, True),
    ("{{ cliente.__class__ }}", _OBJ, False),
    ("{{ 1abc }}", _OBJ, True),
    ("{ nome }", _OBJ, True),
]


def _template() -> list[dict]:
    casos = []
    for texto, ctx, strict in _TEMPLATE_CASOS:
        t = Template(texto, strict=strict)
        caso: dict = {"template": texto, "context": ctx, "strict": strict, "variables": t.variables()}
        try:
            caso["expected"] = t.render(**ctx)
        except KeyError:
            caso["error"] = "missing"
        except ValueError:
            caso["error"] = "private"
        casos.append(caso)
    return casos


# ---------- classify ----------
_STATUS = [None, 400, 401, 403, 404, 408, 409, 413, 422, 429, 500, 502, 503, 529, 599, 302]
_NOMES = [
    "Exception", "RateLimitError", "APITimeoutError", "ReadTimeout", "APIConnectionError",
    "AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError",
    "UnprocessableEntityError", "InvalidRequestError", "OverloadedError",
    "InternalServerError", "ServiceUnavailableError", "ServerError", "ValueError",
]


def _classify() -> dict:
    casos = []
    for status in _STATUS:
        for nome in _NOMES:
            exc_cls = type(nome, (Exception,), {})
            exc = exc_cls("falhou")
            if status is not None:
                exc.status_code = status
            err = errors.classify(exc, "fake")
            casos.append({"status": status, "name": nome, "expected": type(err).__name__})
    return {
        "cases": casos,
        "transient": sorted(c.__name__ for c in errors.TRANSIENT),
        "default_failover": sorted(c.__name__ for c in errors.DEFAULT_FAILOVER),
        "hierarchy": {
            c.__name__: [b.__name__ for b in c.__mro__ if issubclass(b, errors.LLMError)]
            for c in vars(errors).values()
            if isinstance(c, type) and issubclass(c, errors.LLMError)
        },
    }


# ---------- pricing ----------
_MODELOS = [
    "gpt-4o", "gpt-4o-mini", "gpt-5", "gpt-5-mini", "o3", "claude-sonnet-4-5", "claude-opus-4-1",
    "claude-haiku-4-5", "gemini-2.5-pro", "gemini-2.5-flash", "gemini-3-pro-preview",
    "llama-3.3-70b-versatile", "mistral-large-latest", "deepseek-chat", "modelo-que-nao-existe",
    "whisper-1", "whisper-large-v3",
]
_USAGES = [
    {"input_tokens": 1000, "output_tokens": 500},
    {"input_tokens": 0, "output_tokens": 0},
    {"input_tokens": 10_000, "output_tokens": 2_000, "cache_read_tokens": 8_000},
    {"input_tokens": 10_000, "output_tokens": 2_000, "cache_write_tokens": 4_000, "cache_read_tokens": 3_000},
    {"input_tokens": 250_000, "output_tokens": 1_000},
    {"input_tokens": 1_000, "output_tokens": 3_000, "reasoning_tokens": 2_500},
    {"input_tokens": 500, "output_tokens": 100, "server_tool_requests": {"web_search": 2}},
    {"audio_seconds": 90},
    None,
]


def _pricing() -> list[dict]:
    casos = []
    for modelo in _MODELOS:
        for usage in _USAGES:
            for provider in (None, "openai", "anthropic", "gemini"):
                custo = pricing.compute_cost(modelo, usage, provider=provider)
                casos.append({"model": modelo, "provider": provider, "usage": usage, "expected": custo})
    return casos


# ---------- profiles ----------
_PARAMS = [
    {"temperature": 0.2, "max_tokens": 100, "top_p": 0.9},
    {"temperature": None, "max_tokens": 100},
    {"thinking_budget": 512},
    {"thinking_budget": 4000},
    {"thinking_budget": 20000},
    {"thinking_budget": 0},
    {"thinking_level": "LOW"},
    {"thinking_level": "minimal"},
    {"thinking_level": "HIGH", "thinking_budget": 100},
    {"top_k": 40, "candidate_count": 2, "temperature": 1.0},
]
_ALVOS = [
    ("openai", "gpt-4o"), ("openai", "gpt-5"), ("openai", "gpt-5-chat-latest"), ("openai", "gpt-6-sol"),
    ("openai", "o3-mini"), ("openai", "o1"), ("azure", "gpt-5"), ("openrouter", "openai/gpt-5"),
    ("gemini", "gemini-2.5-pro"), ("gemini", "gemini-2.5-flash"), ("gemini", "gemini-3-pro-preview"),
    ("gemini", "gemini-3-flash"), ("gemini", "gemini-4-argon"), ("vertex", "gemini-3-pro"),
    ("anthropic", "claude-sonnet-4-5"), ("groq", "openai/gpt-oss-120b"),
]


def _profiles() -> list[dict]:
    casos = []
    for provider, modelo in _ALVOS:
        for params in _PARAMS:
            out, avisos = profiles.apply_profile(provider, modelo, dict(params))
            casos.append({
                "provider": provider, "model": modelo, "params": params,
                "expected": out, "warnings": avisos,
            })
    return casos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--saida", default=str(RAIZ.parent / "jangada-js" / "conformance"))
    args = ap.parse_args()
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    arquivos = {
        "template.json": _template(),
        "classify.json": _classify(),
        "pricing.json": _pricing(),
        "profiles.json": _profiles(),
    }
    for nome, dados in arquivos.items():
        (saida / nome).write_text(json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(RAIZ / "jangada_ai" / "prices.json", saida / "prices.json")
    meta = {"jangada_python": _versao, "arquivos": sorted([*arquivos, "prices.json"])}
    (saida / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Conformidade exportada para {saida} (jangada {_versao}).")


if __name__ == "__main__":
    main()
