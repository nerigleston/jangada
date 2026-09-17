"""jangada — camada fina e adaptável sobre os SDKs de LLM.

Troque provider/model/api_key sem mudar o resto do código. Suporta texto e
vision, streaming e structured output (sync e async), fluxos encadeados e
fallback automático entre modelos/providers conforme o tipo de erro da API.
"""
from . import errors, pricing, profiles
from .cache import Cache, ExactCache, SemanticCache
from .client import LLM
from .env import _auto_load, load_env
from .detect import (
    Detection,
    DetectionResult,
    adetect_objects,
    adetect_objects_full,
    detect_objects,
    detect_objects_full,
)
from .files import Document, DocumentError
from .flow import Flow, FlowResult, Step
from .graph import Graph, GraphResult
from .message import (
    Audio,
    AudioPart,
    Completion,
    Image,
    ImagePart,
    Message,
    OCRImage,
    OCRPage,
    OCRResult,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
)
from .agents import Agent, AgentResult, Squad, SquadResult, SquadStep, RAGMemory, plan
from .guardrails import Guardrail, GuardResult, ScopeGuard
from .mcp import MCPClient, MCPServer, mcp_tools, run_agent, tool_result_text
from .mcp_server import build_mcp_app, build_mcp_server, serve_mcp
from .observability import feedback, observability_session
from .observability import flush as flush_observability
from .prompts import PromptVersion
from .stepback import astep_back, step_back
from .tools import Tool, to_tool
from .pricing import (
    audio_price_for,
    compute_cost,
    export_prices,
    load_prices,
    price_for,
    refresh_prices,
    register_audio_price,
    register_price,
)
from .profiles import Profile, apply_profile, register_profile
from .providers import Provider, available_providers, register
from .template import Template

_auto_load()  # detecta .env (não-destrutivo; desative com JANGADA_NO_DOTENV=1)

__all__ = [
    "LLM",
    "Flow",
    "Step",
    "FlowResult",
    "Graph",
    "GraphResult",
    "Agent",
    "AgentResult",
    "Squad",
    "SquadResult",
    "SquadStep",
    "RAGMemory",
    "plan",
    "ScopeGuard",
    "Guardrail",
    "GuardResult",
    "Cache",
    "ExactCache",
    "SemanticCache",
    "Template",
    "Message",
    "Completion",
    "OCRResult",
    "OCRPage",
    "OCRImage",
    "Image",
    "ImagePart",
    "TextPart",
    "Audio",
    "AudioPart",
    "Document",
    "DocumentError",
    "detect_objects",
    "adetect_objects",
    "detect_objects_full",
    "adetect_objects_full",
    "Detection",
    "DetectionResult",
    "step_back",
    "astep_back",
    "observability_session",
    "feedback",
    "flush_observability",
    "PromptVersion",
    "Tool",
    "to_tool",
    "ToolCall",
    "ToolCallPart",
    "ToolResultPart",
    "MCPServer",
    "MCPClient",
    "run_agent",
    "mcp_tools",
    "tool_result_text",
    "build_mcp_server",
    "serve_mcp",
    "build_mcp_app",
    "Provider",
    "register",
    "available_providers",
    "load_env",
    "register_price",
    "register_audio_price",
    "price_for",
    "audio_price_for",
    "compute_cost",
    "refresh_prices",
    "export_prices",
    "load_prices",
    "errors",
    "pricing",
    "profiles",
    "Profile",
    "apply_profile",
    "register_profile",
]
# Deriva do metadata do pacote instalado (fonte única = pyproject.toml), pra
# nunca dessincronizar. Fallback pro literal quando rodando fora de instalação.
try:
    from importlib.metadata import PackageNotFoundError, version as _pkg_version

    try:
        __version__ = _pkg_version("jangada-ai")
    except PackageNotFoundError:  # rodando do source sem instalar
        __version__ = "1.5.0"
    del _pkg_version, PackageNotFoundError
except ImportError:  # pragma: no cover
    __version__ = "1.5.0"
