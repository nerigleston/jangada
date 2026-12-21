"""jangada — camada fina e adaptável sobre os SDKs de LLM.

Troque provider/model/api_key sem mudar o resto do código. Suporta texto e
vision, streaming e structured output (sync e async), fluxos encadeados e
fallback automático entre modelos/providers conforme o tipo de erro da API.
"""
from . import errors, pricing, profiles
from .cache import Cache, ExactCache, SemanticCache
from .budget import Budget
from .circuit import CircuitBreaker
from .client import LLM, REMOVE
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
    Citation,
    Completion,
    StreamEvent,
    Image,
    ImagePart,
    Message,
    OCRImage,
    OCRPage,
    OCRResult,
    ServerToolCall,
    TextPart,
    ToolCall,
    ToolCallPart,
    ToolResultPart,
)
from .native_tools import (
    NativeTool,
    code_execution,
    computer_use,
    file_search,
    google_maps,
    image_generation,
    native_tool,
    url_context,
    web_fetch,
    web_search,
)
from .agents import Agent, AgentResult, Squad, SquadResult, SquadStep, RAGMemory, plan
from .skills import Skill, load_skills, skill_tool, skills_prompt
from .guardrails import Guardrail, GuardResult, PIIGuard, ScopeGuard
from .mcp import MCPClient, MCPServer, mcp_tools, run_agent, tool_result_text
from .mcp_code_mode import CodeMode
from .mcp_server import CurrentUser, build_mcp_app, build_mcp_server, current_user, request_headers, serve_mcp
from .observability import feedback, observability_session
from .observability import flush as flush_observability
from .prompts import PromptVersion
from .stepback import astep_back, step_back
from .tools import Tool, ToolApproved, ToolDenied, coerce_args, to_tool
from .interactions import (
    DEEP_RESEARCH_AGENT,
    GeminiInteractions,
    InteractionEvent,
    InteractionFunctionCall,
    InteractionResult,
)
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
    "Citation",
    "ServerToolCall",
    "NativeTool",
    "web_search",
    "web_fetch",
    "url_context",
    "code_execution",
    "file_search",
    "google_maps",
    "computer_use",
    "image_generation",
    "native_tool",
    "LLM",
    "REMOVE",
    "Flow",
    "Step",
    "FlowResult",
    "Graph",
    "GraphResult",
    "Agent",
    "Skill",
    "load_skills",
    "skill_tool",
    "skills_prompt",
    "AgentResult",
    "Squad",
    "SquadResult",
    "SquadStep",
    "RAGMemory",
    "plan",
    "ScopeGuard",
    "PIIGuard",
    "Guardrail",
    "GuardResult",
    "CircuitBreaker",
    "Budget",
    "Cache",
    "ExactCache",
    "SemanticCache",
    "Template",
    "Message",
    "Completion",
    "StreamEvent",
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
    "ToolApproved",
    "ToolDenied",
    "coerce_args",
    "GeminiInteractions",
    "InteractionResult",
    "InteractionEvent",
    "InteractionFunctionCall",
    "DEEP_RESEARCH_AGENT",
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
    "current_user",
    "request_headers",
    "CurrentUser",
    "CodeMode",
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
# nunca dessincronizar. Rodando do source sem instalar: lê o pyproject vizinho;
# sem ele, "0+unknown" (nunca um literal que envelhece).
def _source_version() -> str:
    try:
        import pathlib as _pl
        import re as _re

        _txt = (_pl.Path(__file__).resolve().parent.parent / "pyproject.toml").read_text("utf-8")
        _m = _re.search(r'(?m)^version\s*=\s*"([^"]+)"', _txt)
        return _m.group(1) if _m and 'name = "jangada-ai"' in _txt else "0+unknown"
    except Exception:
        return "0+unknown"


try:
    from importlib.metadata import PackageNotFoundError, version as _pkg_version

    try:
        __version__ = _pkg_version("jangada-ai")
    except PackageNotFoundError:  # rodando do source sem instalar
        __version__ = _source_version()
    del _pkg_version, PackageNotFoundError
except ImportError:  # pragma: no cover
    __version__ = _source_version()
del _source_version
