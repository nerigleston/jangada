"""Hierarquia de erros normalizada entre providers + classificador.

Os quatro SDKs (anthropic, openai, groq, google-genai) levantam exceções com
nomes e formas diferentes. Aqui traduzimos tudo para um conjunto único de
erros, com `status_code` quando disponível, para que a política de fallback
possa decidir de forma consistente quando vale trocar de modelo/provider.
"""
from __future__ import annotations


class LLMError(Exception):
    category = "error"

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        original: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.original = original


class AuthError(LLMError):
    category = "auth"  # 401/403 — trocar de provider não resolve credencial errada


class BadRequestError(LLMError):
    category = "bad_request"  # 400/422 — payload/schema inválido


class NotFoundError(LLMError):
    category = "not_found"  # 404 — modelo inexistente (bom candidato a fallback de modelo)


class RateLimitError(LLMError):
    category = "rate_limit"  # 429


class APITimeoutError(LLMError):
    category = "timeout"


class APIConnectionError(LLMError):
    category = "connection"


class ServerError(LLMError):
    category = "server"  # 5xx


class OverloadedError(ServerError):
    category = "overloaded"  # Anthropic 529


class ProviderError(LLMError):
    category = "provider"  # qualquer outra coisa


class UnsupportedError(LLMError):
    category = "unsupported"  # recurso não suportado pelo provider (ex.: áudio no Anthropic)


class GuardrailError(LLMError):
    category = "guardrail"  # entrada/saída barrada por um guardrail (política, não falha de SDK)


class TruncatedError(LLMError):
    category = "truncated"  # resposta cortada por max_tokens (finish_reason='length').
    # Não é falha de SDK nem transitório: repetir com o MESMO max_tokens corta de
    # novo. Fica fora de TRANSIENT/DEFAULT_FAILOVER de propósito — a correção é
    # aumentar max_tokens, não trocar de provider.


class CircuitOpenError(LLMError):
    category = "circuit_open"  # todos os candidatos com o circuit breaker aberto.
    # A chamada nem foi ao provider. Fica fora de TRANSIENT/DEFAULT_FAILOVER: num
    # LLM aninhado como fallback de outro, o candidato de fora decide o que fazer.


class BudgetExceededError(LLMError):
    category = "budget_exceeded"  # teto de gasto do Budget atingido na janela atual.
    # A chamada nem foi ao provider. Fica fora de TRANSIENT/DEFAULT_FAILOVER: trocar
    # de modelo não muda o orçamento; é política, como o GuardrailError.


class OutputValidationError(LLMError):
    category = "output_validation"  # parse() devolveu JSON que não casa com o schema.
    # Entra em DEFAULT_FAILOVER (tenta o PRÓXIMO modelo — outro pode acertar) mas
    # NÃO em TRANSIENT (repetir o mesmo modelo tende a repetir o JSON inválido).


# Erros transitórios: vale tentar de novo no MESMO provider (com backoff)
# antes de cair pro fallback. NotFoundError fica de fora (modelo errado não
# melhora com retry — vai direto pro fallback).
TRANSIENT: tuple[type[LLMError], ...] = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    ServerError,  # cobre OverloadedError por herança
)


# Erros em que, por padrão, vale tentar o próximo fallback.
DEFAULT_FAILOVER: tuple[type[LLMError], ...] = (
    RateLimitError,
    APITimeoutError,
    APIConnectionError,
    ServerError,        # cobre OverloadedError por herança
    NotFoundError,      # modelo ruim -> tenta o modelo de fallback
    OutputValidationError,  # JSON fora do schema -> tenta o próximo modelo
)


def classify(
    exc: BaseException, provider: str | None = None, *, request: bool = False
) -> LLMError:
    """Converte uma exceção nativa de SDK em um LLMError normalizado.

    `request=True` indica que a exceção veio da MONTAGEM/envio da requisição (não
    da validação da saída): aí um `ValidationError` do Pydantic é payload inválido
    (SDKs como google-genai/mistralai validam o request com Pydantic) e vira
    `BadRequestError` — sem failover indevido. O default (`False`) mantém o
    comportamento histórico: `ValidationError` = saída fora do schema.
    """
    if isinstance(exc, LLMError):
        return exc

    # Structured output inválido (Pydantic) — vira erro de failover (não transitório).
    from pydantic import ValidationError as _PydValidationError

    if isinstance(exc, _PydValidationError):
        if request:
            return BadRequestError(
                f"[{provider}] requisição inválida (validação do SDK): {exc}",
                provider=provider, original=exc,
            )
        return OutputValidationError(
            f"[{provider}] saída não casa com o schema: {exc}", provider=provider, original=exc
        )

    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)  # google-genai usa .code
    if status is None:
        # botocore/boto3 (Bedrock): o status fica em response['ResponseMetadata']
        resp = getattr(exc, "response", None)
        if isinstance(resp, dict):
            status = resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None

    message = f"[{provider}] {type(exc).__name__}: {exc}"

    def make(cls: type[LLMError]) -> LLMError:
        return cls(message, provider=provider, status_code=status, original=exc)

    # Por código HTTP (mais confiável).
    if status == 429:
        return make(RateLimitError)
    if status in (401, 403):
        return make(AuthError)
    if status in (400, 413, 422):  # 413 = payload grande demais (não melhora com retry)
        return make(BadRequestError)
    if status == 404:
        return make(NotFoundError)
    if status == 408:  # request timeout do servidor — transitório
        return make(APITimeoutError)
    if status == 409:  # conflito/lock no servidor (OpenAI: "retry") — transitório
        return make(ServerError)
    if status == 529:
        return make(OverloadedError)
    if status is not None and 500 <= status < 600:
        return make(ServerError)

    # Por nome da classe da exceção (fallback quando não há status).
    name = type(exc).__name__.lower()
    if "ratelimit" in name:
        return make(RateLimitError)
    if "timeout" in name:
        return make(APITimeoutError)
    if "connection" in name:
        return make(APIConnectionError)
    if "authentication" in name or "permission" in name:
        return make(AuthError)
    if "notfound" in name:
        return make(NotFoundError)
    if "badrequest" in name or "unprocessable" in name or "invalidrequest" in name:
        return make(BadRequestError)
    if "overloaded" in name:
        return make(OverloadedError)
    if any(s in name for s in ("internalserver", "serviceunavailable", "servererror")):
        return make(ServerError)

    return make(ProviderError)
