"""Contratos com os SDKs REAIS instalados (sem rede).

Os testes de adapter usam clientes falsos — não pegam quando um SDK muda a
assinatura (ex.: anthropic>=1.0 removeu `temperature` de `messages.create`).
Aqui introspectamos o SDK instalado e checamos exatamente o que os adapters usam.
Cada bloco pula se o SDK não estiver instalado; o CI roda com `.[all]` atualizado.
"""
from __future__ import annotations

import inspect

import pytest


def _params(fn) -> set[str]:
    return set(inspect.signature(fn).parameters)


def test_anthropic_messages_aceita_o_que_o_adapter_envia():
    pytest.importorskip("anthropic")
    from anthropic.resources.messages import AsyncMessages, Messages

    from jangada_ai.message import Message
    from jangada_ai.providers.anthropic import AnthropicProvider

    kw = AnthropicProvider("claude-x", api_key="k")._kwargs(
        [Message(role="user", content="oi")],
        {"temperature": 0.2, "top_p": 0.9, "top_k": 5, "max_tokens": 10, "stop": ["x"]},
    )
    for cls in (Messages, AsyncMessages):
        for meth in ("create", "stream"):
            aceitos = _params(getattr(cls, meth))
            desconhecidos = set(kw) - aceitos
            assert not desconhecidos, f"{cls.__name__}.{meth} não aceita {desconhecidos}"


def test_openai_chat_e_responses():
    pytest.importorskip("openai")
    from openai.resources.chat.completions import Completions
    from openai.resources.responses import Responses

    chat = _params(Completions.create)
    for p in ("model", "messages", "temperature", "top_p", "max_tokens",
              "max_completion_tokens", "seed", "stop", "tools", "tool_choice",
              "response_format", "stream_options", "parallel_tool_calls"):
        assert p in chat, p
    assert hasattr(Completions, "parse")
    resp = _params(Responses.create)
    for p in ("model", "input", "tools", "tool_choice", "include", "instructions",
              "parallel_tool_calls"):
        assert p in resp, p
    from openai import LengthFinishReasonError  # noqa: F401  (usado no parse)


def test_groq_chat():
    pytest.importorskip("groq")
    from groq.resources.chat.completions import Completions

    ps = _params(Completions.create)
    for p in ("model", "messages", "temperature", "max_tokens", "seed", "tools", "response_format",
              "parallel_tool_calls"):
        assert p in ps, p


def test_google_genai_tipos_usados():
    pytest.importorskip("google.genai")
    from google.genai import types

    assert "thought_signature" in types.Part.model_fields
    assert "parameters_json_schema" in types.FunctionDeclaration.model_fields
    tool = set(types.Tool.model_fields)
    for f in ("function_declarations", "google_search", "url_context", "code_execution",
              "file_search", "google_maps", "computer_use"):
        assert f in tool, f
    assert "include_server_side_tool_invocations" in types.ToolConfig.model_fields
    for f in ("thoughts_token_count", "cached_content_token_count", "tool_use_prompt_token_count"):
        assert f in types.GenerateContentResponseUsageMetadata.model_fields, f


def test_mistral_cliente_importavel():
    pytest.importorskip("mistralai")
    try:
        from mistralai import Mistral  # noqa: F401
    except ImportError:
        from mistralai.client import Mistral  # noqa: F401  (mistralai>=2)


def test_parallel_tool_calls_nos_sdks():
    """`parallel_tool_calls=False`: Anthropic põe no tool_choice; Mistral no topo."""
    pytest.importorskip("anthropic")
    import anthropic.types as at

    for tipo in (at.ToolChoiceAutoParam, at.ToolChoiceAnyParam, at.ToolChoiceToolParam):
        assert "disable_parallel_tool_use" in tipo.__annotations__, tipo.__name__


def test_mistral_chat_aceita_parallel_tool_calls():
    pytest.importorskip("mistralai")
    try:
        from mistralai import Mistral
    except ImportError:
        from mistralai.client import Mistral  # mistralai>=2

    chat = Mistral(api_key="k").chat
    for meth in ("complete", "complete_async", "stream", "stream_async"):
        assert "parallel_tool_calls" in _params(getattr(chat, meth)), meth


def test_ollama_caminho_privado_usado_pelo_adapter():
    pytest.importorskip("ollama")
    import ollama

    # o adapter chama client._request(ChatResponse, "POST", "/api/chat", ...) para
    # não perder schema aninhado das tools (ver maintenance/ollama.md)
    assert hasattr(ollama.Client, "_request") and hasattr(ollama.AsyncClient, "_request")
    assert hasattr(ollama, "ChatResponse")


def test_mcp_transportes():
    pytest.importorskip("mcp")
    import importlib

    sh = importlib.import_module("mcp.client.streamable_http")
    assert hasattr(sh, "streamablehttp_client") or hasattr(sh, "streamable_http_client")
    from mcp import ClientSession

    ps = _params(ClientSession.__init__)
    for p in ("sampling_callback", "list_roots_callback", "logging_callback"):
        assert p in ps, p


def test_input_examples_na_definicao_de_tool_da_anthropic():
    """`Tool(input_examples=[...])`: campo nativo (GA) do `ToolParam` da Anthropic."""
    pytest.importorskip("anthropic")
    from anthropic.types import ToolParam

    assert "input_examples" in ToolParam.__annotations__


def test_strict_na_definicao_de_tool_dos_sdks():
    """`Tool(strict=True)`: Anthropic, OpenAI (chat e Responses) e Mistral têm o campo."""
    if pytest.importorskip("anthropic"):
        from anthropic.types import ToolParam

        assert "strict" in ToolParam.__annotations__
    try:
        from openai.types.responses import FunctionToolParam
        from openai.types.shared_params import FunctionDefinition
    except ImportError:
        pass
    else:
        assert "strict" in FunctionDefinition.__annotations__
        assert "strict" in FunctionToolParam.__annotations__
    try:
        from mistralai.models import Function
    except ImportError:
        try:
            from mistralai.client.models import Function  # mistralai>=2
        except ImportError:
            return
    assert "strict" in Function.model_fields
