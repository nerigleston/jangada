"""Testes dos adapters com clientes nativos FALSOS injetados em _client/_aclient.

Não exigem rede nem os SDKs reais (OpenAI/Groq/Anthropic só importam o SDK em
_build_client, que é contornado). Gemini importa `google.genai.types` na
tradução, então seus testes são pulados se o SDK não estiver instalado.
"""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from jangada_ai.errors import (
    AuthError,
    BadRequestError,
    NotFoundError,
    RateLimitError,
    ServerError,
)
from jangada_ai.message import Image, Message, TextPart
from jangada_ai.providers.anthropic import AnthropicProvider
from jangada_ai.providers.openai_compat import GroqProvider, OpenAIProvider, OpenRouterProvider


class P(BaseModel):
    nome: str


class _Obj:
    """Saco de atributos genérico para imitar objetos de resposta de SDK."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeAPIError(Exception):
    def __init__(self, status_code):
        super().__init__(f"erro {status_code}")
        self.status_code = status_code


MSGS = [Message("system", "seja breve"), Message("user", "oi")]


# ======================= OpenAI / Groq (chat.completions) =======================

def _oa_client(resp):
    """Cliente fake com chat.completions.{create,parse} e audio.transcriptions."""
    class Endpoint:
        def __init__(self): self.calls = []
        def _ret(self, kw):
            self.calls.append(kw)
            if isinstance(resp, Exception):
                raise resp
            return resp
        def create(self, **kw): return self._ret(kw)
        def parse(self, **kw): return self._ret(kw)
    ep = Endpoint()
    audio = _Obj(transcriptions=ep)
    return _Obj(chat=_Obj(completions=ep), audio=audio), ep


def _oa_resp(content="olá", parsed=None, usage=True):
    msg = _Obj(content=content, parsed=parsed)
    u = _Obj(prompt_tokens=10, completion_tokens=4) if usage else None
    return _Obj(choices=[_Obj(message=msg)], usage=u)


def test_openai_complete_mapeia_texto_e_usage():
    prov = OpenAIProvider(model="gpt-4o-mini")
    prov._client, ep = _oa_client(_oa_resp("resposta"))
    comp = prov.complete(MSGS, temperature=0.5, top_k=9)
    assert comp.text == "resposta"
    assert comp.usage == {"input_tokens": 10, "output_tokens": 4}
    # top_k é descartado no dialeto chat.completions; temperature passa
    sent = ep.calls[-1]
    assert "top_k" not in sent and sent["temperature"] == 0.5
    assert sent["model"] == "gpt-4o-mini"


def test_openai_traduz_mensagens_system_e_vision():
    prov = OpenAIProvider(model="gpt-4o-mini")
    prov._client, ep = _oa_client(_oa_resp())
    img = Image.from_bytes(b"\x89PNG", "image/png")
    prov.complete([Message("user", [TextPart("o que é isto?"), img])])
    msgs = ep.calls[-1]["messages"]
    parts = msgs[-1]["content"]
    assert parts[0] == {"type": "text", "text": "o que é isto?"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_openai_parse_usa_helper_nativo():
    prov = OpenAIProvider(model="gpt-4o-mini")
    prov._client, ep = _oa_client(_oa_resp(parsed=P(nome="João")))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="João")
    # com helper, response_format é a própria classe
    assert ep.calls[-1]["response_format"] is P


def test_groq_parse_usa_json_schema():
    prov = GroqProvider(model="llama-3.3-70b")
    prov._client, ep = _oa_client(_oa_resp(content='{"nome": "Bia"}'))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Bia")
    rf = ep.calls[-1]["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["name"] == "P"


# ============================== OpenRouter ==============================

def test_openrouter_parse_usa_json_schema_como_groq():
    # OpenRouter herda o caminho sem .parse (json_schema + fallback)
    prov = OpenRouterProvider(model="openai/gpt-4o")
    prov._client, ep = _oa_client(_oa_resp(content='{"nome": "Léo"}'))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Léo")
    rf = ep.calls[-1]["response_format"]
    assert rf["type"] == "json_schema"
    assert ep.calls[-1]["model"] == "openai/gpt-4o"


def test_openrouter_complete_mapeia_texto():
    prov = OpenRouterProvider(model="anthropic/claude-sonnet-4.6")
    prov._client, ep = _oa_client(_oa_resp("oi"))
    comp = prov.complete(MSGS)
    assert comp.text == "oi" and comp.provider == "openrouter"


def test_openrouter_suporta_audio_e_embeddings():
    from jangada_ai.message import Audio
    # transcrição (endpoint audio.transcriptions, herdado de _OpenAICompatible)
    prov = OpenRouterProvider(model="openai/whisper-1")
    prov._client, ep = _oa_client(_Obj(text="oi", usage=None))
    assert prov.transcribe(Audio.from_bytes(b"snd", "audio/wav", name="a.wav")).text == "oi"
    assert ep.calls[-1]["model"] == "openai/whisper-1"
    # embeddings (endpoint /embeddings do OpenRouter)
    prov2 = OpenRouterProvider(model="openai/text-embedding-3-small")
    prov2._client = _Obj(embeddings=_Obj(create=lambda **kw: _Obj(
        data=[_Obj(embedding=[0.1, 0.2])])))
    assert prov2.embed(["oi"]) == [[0.1, 0.2]]


def test_openrouter_nao_suporta_mcp_server_side():
    from jangada_ai.errors import UnsupportedError
    from jangada_ai.mcp import MCPServer
    prov = OpenRouterProvider(model="openai/gpt-4o")
    with pytest.raises(UnsupportedError):  # sem Responses API
        prov.complete(MSGS, mcp_servers=[MCPServer(url="https://ex.com/mcp", name="ex")])


def test_openai_stream_emite_deltas():
    chunks = [_Obj(choices=[_Obj(delta=_Obj(content=c))]) for c in ["a", "b", "c"]]
    prov = OpenAIProvider(model="gpt-4o-mini")
    prov._client, ep = _oa_client(chunks)
    assert list(prov.stream(MSGS)) == ["a", "b", "c"]
    assert ep.calls[-1]["stream"] is True


def test_openai_transcribe_usa_endpoint_de_audio():
    from jangada_ai.message import Audio
    prov = OpenAIProvider(model="gpt-4o-transcribe")
    prov._client, ep = _oa_client(_Obj(text="transcrito", usage=None))
    comp = prov.transcribe(Audio.from_bytes(b"snd", "audio/wav", name="a.wav"), language="pt")
    assert comp.text == "transcrito"
    sent = ep.calls[-1]
    assert sent["model"] == "gpt-4o-transcribe"
    assert sent["language"] == "pt"
    assert sent["file"] == ("a.wav", b"snd", "audio/wav")


@pytest.mark.parametrize("status,exc", [
    (429, RateLimitError),
    (401, AuthError),
    (400, BadRequestError),
    (404, NotFoundError),
    (503, ServerError),
])
def test_openai_traduz_erros_por_status(status, exc):
    prov = OpenAIProvider(model="gpt-4o-mini")
    prov._client, _ = _oa_client(FakeAPIError(status))
    with pytest.raises(exc):
        prov.complete(MSGS)


# ============================ Anthropic (messages) ============================

def _anthropic_client(resp):
    class Messages:
        def __init__(self): self.calls = []
        def create(self, **kw):
            self.calls.append(kw)
            if isinstance(resp, Exception):
                raise resp
            return resp
        def stream(self, **kw):
            self.calls.append(kw)
            texts = resp
            class Ctx:
                def __enter__(self_): return _Obj(text_stream=iter(texts))
                def __exit__(self_, *a): return False
            return Ctx()
    m = Messages()
    return _Obj(messages=m), m


def _anthropic_resp(blocks, usage=True):
    u = _Obj(input_tokens=3, output_tokens=7) if usage else None
    return _Obj(content=blocks, usage=u)


def test_anthropic_split_system_e_max_tokens_default():
    prov = AnthropicProvider(model="claude-opus-4-8")
    prov._client, m = _anthropic_client(_anthropic_resp([_Obj(type="text", text="oi")]))
    prov.complete(MSGS, stop="FIM", seed=42)
    kw = m.calls[-1]
    assert kw["system"] == "seja breve"               # system extraído
    assert kw["messages"] == [{"role": "user", "content": "oi"}]
    assert kw["max_tokens"] == 8192                    # default obrigatório
    assert kw["stop_sequences"] == "FIM"               # stop -> stop_sequences
    assert "seed" not in kw                             # Anthropic não tem seed


def test_anthropic_vision_vira_bloco_base64():
    prov = AnthropicProvider(model="claude-opus-4-8")
    prov._client, m = _anthropic_client(_anthropic_resp([_Obj(type="text", text="x")]))
    img = Image.from_bytes(b"abc", "image/jpeg")
    prov.complete([Message("user", [TextPart("veja"), img])])
    blocks = m.calls[-1]["messages"][-1]["content"]
    assert blocks[0] == {"type": "text", "text": "veja"}
    assert blocks[1]["type"] == "image"
    assert blocks[1]["source"]["media_type"] == "image/jpeg"
    assert blocks[1]["source"]["type"] == "base64"


def test_anthropic_completion_junta_texto_e_usage():
    prov = AnthropicProvider(model="claude-opus-4-8")
    blocks = [_Obj(type="text", text="parte1 "), _Obj(type="text", text="parte2")]
    prov._client, _ = _anthropic_client(_anthropic_resp(blocks))
    comp = prov.complete(MSGS)
    assert comp.text == "parte1 parte2"
    assert comp.usage == {"input_tokens": 3, "output_tokens": 7}


def test_anthropic_parse_tool_forcing():
    prov = AnthropicProvider(model="claude-opus-4-8")
    blocks = [_Obj(type="tool_use", input={"nome": "Ana"})]
    prov._client, m = _anthropic_client(_anthropic_resp(blocks))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Ana")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "tool", "name": "extract"}
    assert kw["tools"][0]["input_schema"]["title"] == "P"


def _anthropic_aclient(resp):
    class Messages:
        def __init__(self): self.calls = []
        async def create(self, **kw):
            self.calls.append(kw)
            if isinstance(resp, Exception):
                raise resp
            return resp
    m = Messages()
    return _Obj(messages=m), m


def test_anthropic_parse_opus55_usa_auto_e_strict():
    # Opus 5.5 rejeita forced tool use (400): parse cai para auto + strict.
    prov = AnthropicProvider(model="claude-opus-5-5")
    blocks = [_Obj(type="tool_use", input={"nome": "Ana"})]
    prov._client, m = _anthropic_client(_anthropic_resp(blocks))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Ana")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}       # NÃO force (evita 400)
    assert kw["tools"][0]["strict"] is True             # strict tool use
    assert kw["tools"][0]["input_schema"]["additionalProperties"] is False


async def test_anthropic_aparse_opus55_usa_auto_e_strict():
    # paridade async do caminho auto+strict.
    prov = AnthropicProvider(model="claude-opus-5-5")
    blocks = [_Obj(type="tool_use", input={"nome": "Bia"})]
    prov._aclient, m = _anthropic_aclient(_anthropic_resp(blocks))
    comp = await prov.aparse(MSGS, P)
    assert comp.parsed == P(nome="Bia")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}
    assert kw["tools"][0]["strict"] is True


def test_anthropic_parse_fable51_tambem_sem_forced():
    prov = AnthropicProvider(model="claude-fable-5-1")
    blocks = [_Obj(type="tool_use", input={"nome": "Cca"})]
    prov._client, m = _anthropic_client(_anthropic_resp(blocks))
    prov.parse(MSGS, P)
    assert m.calls[-1]["tool_choice"] == {"type": "auto"}


def test_anthropic_parse_mythos51_tambem_sem_forced():
    prov = AnthropicProvider(model="claude-mythos-5-1")
    blocks = [_Obj(type="tool_use", input={"nome": "Cca"})]
    prov._client, m = _anthropic_client(_anthropic_resp(blocks))
    prov.parse(MSGS, P)
    assert m.calls[-1]["tool_choice"] == {"type": "auto"}


def test_anthropic_parse_fable52_usa_auto_e_strict():
    # Fable 5.2 (GA 2026-11-09) herda o break: forced tool use dá 400. parse cai
    # para auto + strict. Fonte: platform.claude.com/.../fable-5-2/migration-guide.
    prov = AnthropicProvider(model="claude-fable-5-2")
    blocks = [_Obj(type="tool_use", input={"nome": "Fla"})]
    prov._client, m = _anthropic_client(_anthropic_resp(blocks))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Fla")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}       # NÃO force (evita 400)
    assert kw["tools"][0]["strict"] is True             # strict tool use
    assert kw["tools"][0]["input_schema"]["additionalProperties"] is False


async def test_anthropic_aparse_fable52_usa_auto_e_strict():
    # paridade async do caminho auto+strict no Fable 5.2.
    prov = AnthropicProvider(model="claude-fable-5-2")
    blocks = [_Obj(type="tool_use", input={"nome": "Gil"})]
    prov._aclient, m = _anthropic_aclient(_anthropic_resp(blocks))
    comp = await prov.aparse(MSGS, P)
    assert comp.parsed == P(nome="Gil")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}
    assert kw["tools"][0]["strict"] is True


def test_anthropic_parse_mythos52_tambem_sem_forced():
    prov = AnthropicProvider(model="claude-mythos-5-2")
    blocks = [_Obj(type="tool_use", input={"nome": "Hel"})]
    prov._client, m = _anthropic_client(_anthropic_resp(blocks))
    prov.parse(MSGS, P)
    assert m.calls[-1]["tool_choice"] == {"type": "auto"}


def test_anthropic_complete_forced_tool_choice_fable52_levanta():
    # complete com tool_choice forçado no Fable 5.2 falha alto e claro (não 400 cru).
    from jangada_ai.errors import UnsupportedError
    prov = AnthropicProvider(model="claude-fable-5-2")
    prov._client, _ = _anthropic_client(_anthropic_resp([_Obj(type="text", text="x")]))
    with pytest.raises(UnsupportedError):
        prov.complete(MSGS, tools=[_tool_clima], tool_choice="required")


def test_anthropic_parse_sonnet55_usa_auto_e_strict():
    # Sonnet 5.5 (GA 2026-09-28) também rejeita forced tool use (400): parse cai
    # para auto + strict, como Opus 5.5. Fonte: platform.claude.com/.../sonnet-5-5.
    prov = AnthropicProvider(model="claude-sonnet-5-5")
    blocks = [_Obj(type="tool_use", input={"nome": "Dan"})]
    prov._client, m = _anthropic_client(_anthropic_resp(blocks))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Dan")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}       # NÃO force (evita 400)
    assert kw["tools"][0]["strict"] is True             # strict tool use
    assert kw["tools"][0]["input_schema"]["additionalProperties"] is False


async def test_anthropic_aparse_sonnet55_usa_auto_e_strict():
    # paridade async do caminho auto+strict no Sonnet 5.5.
    prov = AnthropicProvider(model="claude-sonnet-5-5")
    blocks = [_Obj(type="tool_use", input={"nome": "Eva"})]
    prov._aclient, m = _anthropic_aclient(_anthropic_resp(blocks))
    comp = await prov.aparse(MSGS, P)
    assert comp.parsed == P(nome="Eva")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}
    assert kw["tools"][0]["strict"] is True


def test_anthropic_parse_opus56_usa_auto_e_strict():
    # Opus 5.6 (GA 2026-12) herda o break: o what's-new afirma que ele "accepts the
    # same thinking, effort, and tool choice settings as Claude Opus 5.5" → forced
    # tool use dá 400. parse cai para auto + strict. Fonte:
    # platform.claude.com/docs/en/models/opus-5-6/whats-new-opus-5-6.
    prov = AnthropicProvider(model="claude-opus-5-6")
    blocks = [_Obj(type="tool_use", input={"nome": "Ivo"})]
    prov._client, m = _anthropic_client(_anthropic_resp(blocks))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Ivo")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}       # NÃO force (evita 400)
    assert kw["tools"][0]["strict"] is True             # strict tool use
    assert kw["tools"][0]["input_schema"]["additionalProperties"] is False


async def test_anthropic_aparse_opus56_usa_auto_e_strict():
    # paridade async do caminho auto+strict no Opus 5.6.
    prov = AnthropicProvider(model="claude-opus-5-6")
    blocks = [_Obj(type="tool_use", input={"nome": "Joa"})]
    prov._aclient, m = _anthropic_aclient(_anthropic_resp(blocks))
    comp = await prov.aparse(MSGS, P)
    assert comp.parsed == P(nome="Joa")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}
    assert kw["tools"][0]["strict"] is True


def test_anthropic_parse_sonnet56_usa_auto_e_strict():
    # Sonnet 5.6 (GA 2026-12) é a mesma geração do 5.5 e mantém o regime de
    # structured outputs (strict tool use em supportedModels) → forced tool use dá
    # 400. parse cai para auto + strict. Fonte:
    # platform.claude.com/docs/en/models/sonnet-5-6/whats-new-sonnet-5-6.
    prov = AnthropicProvider(model="claude-sonnet-5-6")
    blocks = [_Obj(type="tool_use", input={"nome": "Lia"})]
    prov._client, m = _anthropic_client(_anthropic_resp(blocks))
    comp = prov.parse(MSGS, P)
    assert comp.parsed == P(nome="Lia")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}
    assert kw["tools"][0]["strict"] is True
    assert kw["tools"][0]["input_schema"]["additionalProperties"] is False


async def test_anthropic_aparse_sonnet56_usa_auto_e_strict():
    # paridade async do caminho auto+strict no Sonnet 5.6.
    prov = AnthropicProvider(model="claude-sonnet-5-6")
    blocks = [_Obj(type="tool_use", input={"nome": "Mia"})]
    prov._aclient, m = _anthropic_aclient(_anthropic_resp(blocks))
    comp = await prov.aparse(MSGS, P)
    assert comp.parsed == P(nome="Mia")
    kw = m.calls[-1]
    assert kw["tool_choice"] == {"type": "auto"}
    assert kw["tools"][0]["strict"] is True


def _tool_clima(cidade: str) -> str:
    """Consulta o clima de uma cidade."""
    return cidade


def test_anthropic_complete_forced_tool_choice_opus55_levanta():
    # complete com tool_choice forçado no Opus 5.5 falha alto e claro (não 400 cru).
    from jangada_ai.errors import UnsupportedError
    prov = AnthropicProvider(model="claude-opus-5-5")
    prov._client, _ = _anthropic_client(_anthropic_resp([_Obj(type="text", text="x")]))
    with pytest.raises(UnsupportedError):
        prov.complete(MSGS, tools=[_tool_clima], tool_choice="required")


def test_anthropic_complete_tool_choice_auto_opus55_ok():
    # auto continua permitido no Opus 5.5.
    prov = AnthropicProvider(model="claude-opus-5-5")
    prov._client, m = _anthropic_client(_anthropic_resp([_Obj(type="text", text="x")]))
    prov.complete(MSGS, tools=[_tool_clima], tool_choice="auto")
    assert m.calls[-1]["tool_choice"] == {"type": "auto"}


def test_anthropic_complete_forced_tool_choice_opus56_levanta():
    # complete com tool_choice forçado no Opus 5.6 falha alto e claro (não 400 cru).
    from jangada_ai.errors import UnsupportedError
    prov = AnthropicProvider(model="claude-opus-5-6")
    prov._client, _ = _anthropic_client(_anthropic_resp([_Obj(type="text", text="x")]))
    with pytest.raises(UnsupportedError):
        prov.complete(MSGS, tools=[_tool_clima], tool_choice="required")


def test_anthropic_complete_forced_tool_choice_sonnet55_levanta():
    # complete com tool_choice forçado no Sonnet 5.5 falha alto e claro (não 400 cru).
    from jangada_ai.errors import UnsupportedError
    prov = AnthropicProvider(model="claude-sonnet-5-5")
    prov._client, _ = _anthropic_client(_anthropic_resp([_Obj(type="text", text="x")]))
    with pytest.raises(UnsupportedError):
        prov.complete(MSGS, tools=[_tool_clima], tool_choice="required")


def test_anthropic_stream():
    prov = AnthropicProvider(model="claude-opus-4-8")
    prov._client, _ = _anthropic_client(["foo", "bar"])
    assert list(prov.stream(MSGS)) == ["foo", "bar"]


def test_anthropic_overloaded_529_vira_server_error():
    prov = AnthropicProvider(model="claude-opus-4-8")
    prov._client, _ = _anthropic_client(FakeAPIError(529))
    with pytest.raises(ServerError):   # OverloadedError é subtipo de ServerError
        prov.complete(MSGS)


def test_anthropic_nao_suporta_audio():
    from jangada_ai.errors import UnsupportedError
    from jangada_ai.message import Audio
    prov = AnthropicProvider(model="claude-opus-4-8")
    with pytest.raises(UnsupportedError):
        prov.transcribe(Audio.from_bytes(b"x", "audio/wav"))


# ================================== Gemini ==================================

class TestGemini:
    @pytest.fixture(autouse=True)
    def _skip_sem_sdk(self):
        pytest.importorskip("google.genai", reason="google-genai não instalado")

    def _client(self, resp):
        class Models:
            def __init__(self): self.calls = []
            def generate_content(self, **kw):
                self.calls.append(kw)
                if isinstance(resp, Exception):
                    raise resp
                return resp
            def generate_content_stream(self, **kw):
                self.calls.append(kw)
                return resp
        m = Models()
        return _Obj(models=m), m

    def _resp(self, text="olá", parsed=None):
        meta = _Obj(prompt_token_count=2, candidates_token_count=5)
        return _Obj(text=text, parsed=parsed, usage_metadata=meta)

    def test_complete_traduz_params_e_usage(self):
        from jangada_ai.providers.gemini import GeminiProvider
        prov = GeminiProvider(model="gemini-2.5-flash")
        prov._client, m = self._client(self._resp("resp"))
        comp = prov.complete(MSGS, max_tokens=100, stop="X")
        assert comp.text == "resp"
        assert comp.usage == {"input_tokens": 2, "output_tokens": 5}
        cfg = m.calls[-1]["config"]
        # system vira system_instruction; max_tokens->max_output_tokens; stop->stop_sequences
        assert cfg.system_instruction == "seja breve"
        assert cfg.max_output_tokens == 100
        assert cfg.stop_sequences == ["X"]   # str é normalizado para lista

    def test_parse_response_schema(self):
        from jangada_ai.providers.gemini import GeminiProvider
        prov = GeminiProvider(model="gemini-2.5-flash")
        prov._client, m = self._client(self._resp(parsed=P(nome="Léo")))
        comp = prov.parse(MSGS, P)
        assert comp.parsed == P(nome="Léo")
        cfg = m.calls[-1]["config"]
        assert cfg.response_mime_type == "application/json"
        assert cfg.response_schema is P

    def test_stream(self):
        from jangada_ai.providers.gemini import GeminiProvider
        prov = GeminiProvider(model="gemini-2.5-flash")
        prov._client, _ = self._client([_Obj(text="a"), _Obj(text=""), _Obj(text="b")])
        assert list(prov.stream(MSGS)) == ["a", "b"]   # chunks vazios são ignorados

    def test_transcribe_multimodal(self):
        from jangada_ai.message import Audio
        from jangada_ai.providers.gemini import GeminiProvider
        prov = GeminiProvider(model="gemini-2.5-flash")
        prov._client, m = self._client(self._resp("transcrito"))
        comp = prov.transcribe(Audio.from_bytes(b"snd", "audio/mp3"), prompt="só o texto")
        assert comp.text == "transcrito"
        # áudio entra como Part inline + instrução (2 partes)
        assert len(m.calls[-1]["contents"]) == 2

    def test_resposta_vazia_com_tools_vira_servererror(self):
        # Regressão real (reportada por um usuário, ~8% das chamadas com
        # tools): o Gemini às vezes devolve parts=None/finish_reason=STOP/0
        # tokens de saída -- sem essa proteção, isso passava como se fosse a
        # resposta final (texto vazio). Com ServerError, o retry-com-backoff
        # e o with_fallback já existentes cuidam do caso sozinhos.
        from jangada_ai.errors import ServerError
        from jangada_ai.providers.gemini import GeminiProvider
        prov = GeminiProvider(model="gemini-2.5-flash")
        resp_vazia = _Obj(
            text=None, parsed=None,
            usage_metadata=_Obj(prompt_token_count=5, candidates_token_count=0),
            candidates=[_Obj(finish_reason=_Obj(name="STOP"), content=_Obj(parts=None))],
            function_calls=None,
        )
        prov._client, _ = self._client(resp_vazia)
        with pytest.raises(ServerError, match="resposta vazia"):
            prov.complete(MSGS)

    def test_resposta_vazia_por_bloqueio_de_seguranca_nao_e_erro_transitorio(self):
        # finish_reason fora de STOP/None (ex.: SAFETY) não é o mesmo caso --
        # repetir não ajuda, é bloqueio de política, não falha transitória.
        from jangada_ai.providers.gemini import GeminiProvider
        prov = GeminiProvider(model="gemini-2.5-flash")
        resp = _Obj(
            text=None, parsed=None, usage_metadata=None,
            candidates=[_Obj(finish_reason=_Obj(name="SAFETY"), content=_Obj(parts=None))],
            function_calls=None,
        )
        prov._client, _ = self._client(resp)
        comp = prov.complete(MSGS)   # não levanta
        assert comp.text == ""


# ================================ Profiles ================================

def test_profile_gpt5_dropa_temperature_e_renomeia_max_tokens():
    prov = OpenAIProvider(model="gpt-5")
    prov._client, ep = _oa_client(_oa_resp())
    prov.complete(MSGS, temperature=0.7, max_tokens=200)
    kw = ep.calls[-1]
    assert "temperature" not in kw
    assert kw["max_completion_tokens"] == 200
    assert "max_tokens" not in kw


def test_profile_gpt5_chat_nao_e_afetado():
    from jangada_ai.profiles import apply_profile
    out, _ = apply_profile("openai", "gpt-5-chat-latest", {"temperature": 0.7})
    assert out["temperature"] == 0.7   # variante *-chat-* mantém temperature


def test_profile_gemini3_thinking_budget_vira_level():
    from jangada_ai.profiles import apply_profile
    # budget <= 0 -> LOW; sampling descartado no 3.x
    out, warnings = apply_profile("gemini", "gemini-3-pro", {"thinking_budget": 0, "temperature": 0.5})
    assert out["thinking_level"] == "LOW"
    assert "thinking_budget" not in out
    assert "temperature" not in out
    assert warnings
    # graduado: <=1024 LOW; acima disso HIGH (MEDIUM só nos Flash)
    out2, _ = apply_profile("gemini", "gemini-3-pro", {"thinking_budget": 1024})
    assert out2["thinking_level"] == "LOW"
    assert "thinking_budget" not in out2
    out3, _ = apply_profile("gemini", "gemini-3-pro", {"thinking_budget": 4096})
    assert out3["thinking_level"] == "HIGH"
    out4, _ = apply_profile("gemini", "gemini-3-flash-preview", {"thinking_budget": 4096})
    assert out4["thinking_level"] == "MEDIUM"
    out5, _ = apply_profile("gemini", "gemini-3-flash-preview", {"thinking_budget": 24576})
    assert out5["thinking_level"] == "HIGH"


def test_profile_gemini4_argon_herda_regra_do_3x():
    """Gemini 4 Argon (GA 2026-10-13) usa o MESMO contrato do 3.x: thinking_level
    (thinking_budget dá 400) + sampling ignorado. A regex gemini-3+ precisa pegá-lo
    (senão `thinking_budget` cru vaza e estoura 400 — regressão do tipo gpt-6)."""
    from jangada_ai.profiles import apply_profile
    # thinking_budget -> thinking_level e sampling descartado
    out, warnings = apply_profile(
        "gemini", "gemini-4-argon", {"thinking_budget": 8192, "temperature": 0.7, "top_p": 0.9}
    )
    assert out["thinking_level"] == "HIGH"  # argon não é flash -> sobe p/ HIGH
    assert "thinking_budget" not in out
    assert "temperature" not in out
    assert "top_p" not in out
    assert warnings
    # budget baixo -> LOW
    out2, _ = apply_profile("gemini", "gemini-4-argon", {"thinking_budget": 0})
    assert out2["thinking_level"] == "LOW"
    # thinking_level explícito passa intacto
    out3, _ = apply_profile("gemini", "gemini-4-argon", {"thinking_level": "MEDIUM"})
    assert out3["thinking_level"] == "MEDIUM"


def test_profile_gemini25_nao_e_capturado_pela_regra_3mais():
    """A regex gemini-3+ NÃO pode capturar o 2.5 (que segue thinking_budget nativo)."""
    from jangada_ai.profiles import apply_profile
    out, _ = apply_profile("gemini", "gemini-2.5-flash", {"thinking_budget": 2048})
    assert out["thinking_budget"] == 2048       # mantido (regra do 2.5, não do 3+)
    assert "thinking_level" not in out


def test_profile_gemini25_mantem_budget_e_converte_level():
    from jangada_ai.profiles import apply_profile
    # 2.5 aceita budget nativo -> passa direto
    out, _ = apply_profile("gemini", "gemini-2.5-flash", {"thinking_budget": 1024})
    assert out["thinking_budget"] == 1024
    assert "thinking_level" not in out
    # se vier level (inválido no 2.5), converte para budget
    out2, warnings = apply_profile("gemini", "gemini-2.5-pro", {"thinking_level": "HIGH"})
    assert out2["thinking_budget"] == 24576
    assert "thinking_level" not in out2
    assert warnings


def test_gemini_wrap_thinking_empacota_em_thinking_config():
    pytest.importorskip("google.genai")
    from google.genai import types
    from jangada_ai.providers.gemini import GeminiProvider
    # budget (2.5) -> ThinkingConfig(thinking_budget=...)
    cfg = {"thinking_budget": 1024}
    GeminiProvider._wrap_thinking(cfg)
    assert isinstance(cfg["thinking_config"], types.ThinkingConfig)
    assert cfg["thinking_config"].thinking_budget == 1024
    assert "thinking_budget" not in cfg
    # level (3.x) -> ThinkingConfig(thinking_level=...)
    cfg2 = {"thinking_level": "HIGH"}
    GeminiProvider._wrap_thinking(cfg2)
    assert isinstance(cfg2["thinking_config"], types.ThinkingConfig)
    # thinking_config explícito (dict) é respeitado e vira objeto
    cfg3 = {"thinking_config": {"thinking_budget": 50}, "thinking_budget": 999}
    GeminiProvider._wrap_thinking(cfg3)
    assert isinstance(cfg3["thinking_config"], types.ThinkingConfig)
    assert cfg3["thinking_config"].thinking_budget == 50
    assert "thinking_budget" not in cfg3
