"""Provider Ollama (API nativa) — sem rede.

Dois níveis:
- cliente nativo FALSO injetado em `_client`/`_aclient` (verifica o payload);
- SDK `ollama` REAL com `httpx.MockTransport` (verifica que o caminho `_request`
  do SDK funciona de ponta a ponta: NDJSON, erros HTTP, ConnectError).
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
from pydantic import BaseModel

from jangada_ai import LLM
from jangada_ai.errors import (
    APIConnectionError,
    NotFoundError,
    OutputValidationError,
    ServerError,
    UnsupportedError,
)
from jangada_ai.message import Image, ImagePart, Message, TextPart
from jangada_ai.providers.ollama import OllamaProvider
from jangada_ai.providers.registry import get_provider

ollama = pytest.importorskip("ollama")
httpx = pytest.importorskip("httpx")


# ---------------------------------------------------------------- fakes
def _resp(content="", *, thinking=None, tool_calls=None, done_reason="stop",
          prompt=7, out=3, done=True):
    msg = {"role": "assistant", "content": content}
    if thinking is not None:
        msg["thinking"] = thinking
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    r = {"model": "llama3.2", "message": msg, "done": done, "done_reason": done_reason}
    if done:
        r.update(prompt_eval_count=prompt, eval_count=out, total_duration=2_000_000,
                 eval_duration=1_000_000)
    return r


class FakeClient:
    def __init__(self, respostas=None, *, erro=None):
        self.respostas = list(respostas or [])
        self.erro = erro
        self.chamadas: list[dict] = []
        self.embeds: list[dict] = []

    def _request(self, cls, method, path, *, json=None, stream=False):
        assert (method, path) == ("POST", "/api/chat")
        self.chamadas.append(json)
        if self.erro:
            raise self.erro
        r = self.respostas.pop(0)
        return iter(r) if stream else r

    def embed(self, model, input, **kw):
        self.embeds.append({"model": model, "input": list(input), **kw})
        return {"embeddings": [[float(len(t)), 1.0] for t in input], "prompt_eval_count": len(input)}

    def web_search(self, query, max_results=3):
        return {"results": [{"title": "T", "url": "https://x", "content": f"sobre {query}"}]}

    def web_fetch(self, url):
        return {"title": "P", "content": "corpo", "links": ["https://y"]}


class FakeAsyncClient(FakeClient):
    async def _request(self, cls, method, path, *, json=None, stream=False):  # type: ignore[override]
        r = FakeClient._request(self, cls, method, path, json=json, stream=stream)
        if not stream:
            return r

        async def gen():
            for c in r:
                yield c
        return gen()

    async def embed(self, model, input, **kw):  # type: ignore[override]
        return FakeClient.embed(self, model, input, **kw)

    async def web_search(self, query, max_results=3):  # type: ignore[override]
        return FakeClient.web_search(self, query, max_results)

    async def web_fetch(self, url):  # type: ignore[override]
        return FakeClient.web_fetch(self, url)


def _llm(fake, *, async_=False, **kw):
    llm = LLM("ollama", "llama3.2", max_retries=0, **kw)
    if async_:
        llm.provider._aclient = fake
    else:
        llm.provider._client = fake
    return llm


# ---------------------------------------------------------------- básico
def test_registrado_e_import_preguicoso():
    assert get_provider("ollama") is OllamaProvider
    code = ("import sys, jangada_ai; LLM = jangada_ai.LLM; "
            "LLM('ollama', 'llama3.2'); print('ollama' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_complete_traduz_params_para_options_e_usage():
    fake = FakeClient([_resp("oi!")])
    llm = _llm(fake, temperature=0.2, max_tokens=50, top_k=20, seed=1, stop=["x"],
               extra={"num_ctx": 8192, "keep_alive": "10m", "think": False})
    comp = llm.complete("olá")
    assert comp.text == "oi!" and comp.provider == "ollama"
    p = fake.chamadas[0]
    assert p["model"] == "llama3.2" and p["stream"] is False
    assert p["options"] == {"temperature": 0.2, "num_predict": 50, "top_k": 20,
                            "seed": 1, "stop": ["x"], "num_ctx": 8192}
    assert p["keep_alive"] == "10m" and p["think"] is False
    assert p["messages"][-1] == {"role": "user", "content": "olá"}
    assert comp.usage["input_tokens"] == 7 and comp.usage["output_tokens"] == 3
    assert comp.usage["durations_ms"]["total"] == 2.0
    assert comp.finish_reason == "stop"


def test_extra_options_dict_faz_merge():
    fake = FakeClient([_resp("ok")])
    _llm(fake, extra={"options": {"min_p": 0.05}, "repeat_penalty": 1.1}).complete("x")
    opts = fake.chamadas[0]["options"]
    assert opts["min_p"] == 0.05 and opts["repeat_penalty"] == 1.1


async def test_acomplete():
    fake = FakeAsyncClient([_resp("assíncrono")])
    comp = await _llm(fake, async_=True).acomplete("oi")
    assert comp.text == "assíncrono"
    assert fake.chamadas[0]["stream"] is False


def test_sem_api_key_funciona_e_host_por_env(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:11434")
    p = OllamaProvider("llama3.2")
    args = p._client_args()
    assert args["host"] == "http://gpu-box:11434" and "headers" not in args
    c = p.client  # SDK real, sem rede: só constrói
    assert str(c._client.base_url).startswith("http://gpu-box:11434")


def test_host_kwarg_vence_env_e_api_key_vira_bearer(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://nao-usar:1")
    p = OllamaProvider("gpt-oss:120b", api_key="segredo", host="https://ollama.com")
    args = p._client_args()
    assert args["host"] == "https://ollama.com"
    assert args["headers"]["Authorization"] == "Bearer segredo"


def test_host_default_localhost(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert OllamaProvider("x")._client_args()["host"] == "http://localhost:11434"


# ---------------------------------------------------------------- stream
def test_stream_usage_no_chunk_final_e_thinking_separado():
    chunks = [
        _resp(thinking="hmm ", done=False, done_reason=None),
        _resp("Olá", done=False, done_reason=None),
        _resp(", mundo", done=False, done_reason=None),
        _resp("", prompt=11, out=4),
    ]
    fake = FakeClient([chunks])
    llm = _llm(fake)
    assert "".join(llm.stream("oi")) == "Olá, mundo"
    assert fake.chamadas[0]["stream"] is True
    st = llm.provider.last_stream
    assert st["usage"]["input_tokens"] == 11 and st["finish_reason"] == "stop"
    assert st["thinking"] == "hmm "


async def test_astream():
    fake = FakeAsyncClient([[_resp("a", done=False, done_reason=None), _resp("b")]])
    llm = _llm(fake, async_=True)
    assert "".join([t async for t in llm.astream("oi")]) == "ab"
    assert llm.provider.last_stream["usage"]["output_tokens"] == 3


# ---------------------------------------------------------------- parse
class Pais(BaseModel):
    nome: str
    capital: str


def test_parse_manda_format_schema_e_valida():
    fake = FakeClient([_resp('{"nome": "Brasil", "capital": "Brasília"}')])
    comp = _llm(fake).parse("fale do Brasil", Pais)
    assert comp.parsed == Pais(nome="Brasil", capital="Brasília")
    assert fake.chamadas[0]["format"] == Pais.model_json_schema()


def test_parse_tolera_cercas_json():
    fake = FakeClient([_resp('```json\n{"nome": "Peru", "capital": "Lima"}\n```')])
    assert _llm(fake).parse("x", Pais).parsed.capital == "Lima"


async def test_aparse_json_invalido_vira_output_validation():
    fake = FakeAsyncClient([_resp('{"nome": 1}')])
    with pytest.raises(OutputValidationError):
        await _llm(fake, async_=True).aparse("x", Pais)


# ---------------------------------------------------------------- vision
def test_vision_imagem_vai_em_images_base64():
    fake = FakeClient([_resp("um gato")])
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 16
    _llm(fake).complete("o que é?", images=[Image.from_bytes(png, "image/png")])
    msg = fake.chamadas[0]["messages"][-1]
    assert msg["content"] == "o que é?"
    assert msg["images"] == [ImagePart(png, "image/png").b64]


# ---------------------------------------------------------------- tools
class Endereco(BaseModel):
    rua: str
    numero: int | None = None


def cadastrar(nome: str, endereco: Endereco) -> str:
    """Cadastra um cliente."""
    return "ok"


def test_tools_ida_e_volta_com_schema_aninhado_preservado():
    tc = [{"function": {"name": "cadastrar",
                        "arguments": {"nome": "Ana", "endereco": {"rua": "A"}}}}]
    fake = FakeClient([_resp("", tool_calls=tc, thinking="preciso cadastrar"), _resp("feito")])
    llm = _llm(fake)
    comp = llm.complete("cadastre a Ana", tools=[cadastrar])
    tool = fake.chamadas[0]["tools"][0]
    assert tool["type"] == "function" and tool["function"]["name"] == "cadastrar"
    # o schema aninhado do Pydantic NÃO é achatado (o `ollama.Tool` do SDK achataria)
    params = tool["function"]["parameters"]
    assert "endereco" in params["properties"]
    assert json.dumps(params).count("rua") >= 1
    assert comp.finish_reason == "tool_calls"
    call = comp.tool_calls[0]
    assert call.id == "cadastrar#0" and call.args["nome"] == "Ana"
    assert call.metadata["ollama_thinking"] == "preciso cadastrar"

    hist = [Message("user", "cadastre a Ana"), comp.assistant_message(),
            Message.tool_results(call.result("cliente 42"))]
    assert llm.complete(None, history=hist, tools=[cadastrar]).text == "feito"
    msgs = fake.chamadas[1]["messages"]
    assistant = msgs[-2]
    assert assistant["tool_calls"] == [{"function": {"name": "cadastrar",
                                                     "arguments": call.args}}]
    assert assistant["thinking"] == "preciso cadastrar"
    assert msgs[-1] == {"role": "tool", "tool_name": "cadastrar", "content": "cliente 42"}


def test_tool_choice_none_nao_envia_tools_e_arguments_string():
    fake = FakeClient([_resp("sem tools")])
    _llm(fake).complete("x", tools=[cadastrar], tool_choice="none")
    assert "tools" not in fake.chamadas[0]
    prov = OllamaProvider("m")
    calls = prov._tool_calls({"tool_calls": [{"function": {"name": "f", "arguments": "{ruim"}}]})
    assert calls[0].args == {} and calls[0].metadata["args_error"] is True


async def test_tools_async_e_resultado_com_erro():
    tc = [{"function": {"name": "cadastrar", "arguments": {"nome": "B", "endereco": {"rua": "C"}}}}]
    fake = FakeAsyncClient([_resp("", tool_calls=tc), _resp("ok")])
    llm = _llm(fake, async_=True)
    comp = await llm.acomplete("x", tools=[cadastrar])
    hist = [Message("user", "x"), comp.assistant_message(),
            Message.tool_results(comp.tool_calls[0].result("falhou", is_error=True))]
    await llm.acomplete(None, history=hist, tools=[cadastrar])
    assert fake.chamadas[1]["messages"][-1]["content"] == "[erro] falhou"


def test_thinking_nao_entra_no_text():
    fake = FakeClient([_resp("resposta", thinking="raciocínio longo")])
    comp = _llm(fake, extra={"think": "high"}).complete("x")
    assert comp.text == "resposta"
    assert comp.raw["message"]["thinking"] == "raciocínio longo"
    assert fake.chamadas[0]["think"] == "high"


def test_mcp_servers_nao_suportado():
    fake = FakeClient([_resp("x")])
    with pytest.raises(UnsupportedError):
        _llm(fake).complete("x", mcp_servers=["https://mcp.exemplo"])


# ---------------------------------------------------------------- embed
def test_embed_em_lotes():
    fake = FakeClient()
    llm = _llm(fake)
    vetores = llm.provider.embed(["a", "bb", "ccc"], batch_size=2, dimensions=2)
    assert [len(b["input"]) for b in fake.embeds] == [2, 1]
    assert fake.embeds[0]["dimensions"] == 2
    assert vetores == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert vetores.usage == {"input_tokens": 3}


async def test_aembed():
    fake = FakeAsyncClient()
    llm = _llm(fake, async_=True)
    vetores = await llm.provider.aembed(["x", "yy"])
    assert len(vetores) == 2 and len(fake.embeds) == 1


def test_embed_batch_size_invalido():
    with pytest.raises(ValueError):
        OllamaProvider("m").embed(["a"], batch_size=0)


# ---------------------------------------------------------------- web search/fetch
def test_web_search_e_fetch_exigem_chave(monkeypatch):
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    p = OllamaProvider("m")
    p._client = FakeClient()
    with pytest.raises(UnsupportedError):
        p.web_search("x")
    p.api_key = "k"
    assert p.web_search("jangada", max_results=50) == [
        {"title": "T", "url": "https://x", "content": "sobre jangada"}]
    assert p.web_fetch("https://p")["links"] == ["https://y"]


async def test_aweb_search_e_fetch():
    p = OllamaProvider("m", api_key="k")
    p._aclient = FakeAsyncClient()
    assert (await p.aweb_search("q"))[0]["url"] == "https://x"
    assert (await p.aweb_fetch("https://p"))["url"] == "https://p"


# ---------------------------------------------------------------- erros
def test_modelo_nao_baixado_vira_not_found_com_dica():
    erro = ollama.ResponseError('{"error":"model \\"llama9\\" not found, try pulling it first"}', 404)
    with pytest.raises(NotFoundError, match="ollama pull llama3.2"):
        _llm(FakeClient(erro=erro)).complete("x")


def test_servidor_fora_vira_connection_error_com_dica():
    with pytest.raises(APIConnectionError, match="ollama serve"):
        _llm(FakeClient(erro=ConnectionError("Failed to connect to Ollama"))).complete("x")


async def test_erro_async_classificado():
    with pytest.raises(APIConnectionError):
        await _llm(FakeAsyncClient(erro=ConnectionError("x")), async_=True).acomplete("x")


# ---------------------------------------------------------------- SDK real + MockTransport
def _mock_provider(handler, **kw) -> OllamaProvider:
    return OllamaProvider("llama3.2", host="http://mock:11434",
                          transport=httpx.MockTransport(handler), **kw)


def test_sdk_real_complete_via_request():
    vistos = {}

    def handler(req):
        vistos["body"] = json.loads(req.content)
        vistos["auth"] = req.headers.get("authorization")
        return httpx.Response(200, json=_resp("do servidor"))

    p = _mock_provider(handler, api_key="k")
    comp = p.complete([Message("user", "oi")], tools=[__import__("jangada_ai").to_tool(cadastrar)])
    assert comp.text == "do servidor" and comp.usage["input_tokens"] == 7
    props = vistos["body"]["tools"][0]["function"]["parameters"]["properties"]
    assert "endereco" in props  # passou inteiro pelo SDK (sem o ollama.Tool lossy)
    assert vistos["auth"] == "Bearer k"


def test_sdk_real_stream_ndjson():
    linhas = [_resp("a", done=False, done_reason=None), _resp("b", done_reason="length")]
    body = "\n".join(json.dumps(x) for x in linhas).encode()

    def handler(req):
        return httpx.Response(200, content=body, headers={"content-type": "application/x-ndjson"})

    p = _mock_provider(handler)
    assert "".join(p.stream([Message("user", "oi")])) == "ab"
    assert p.last_stream["finish_reason"] == "length"


def test_sdk_real_erro_no_meio_do_stream_vira_server_error():
    body = (json.dumps(_resp("a", done=False, done_reason=None)) + "\n"
            + json.dumps({"error": "an error was encountered while running the model"})).encode()
    p = _mock_provider(lambda req: httpx.Response(200, content=body))
    with pytest.raises(ServerError):
        list(p.stream([Message("user", "oi")]))


def test_sdk_real_404():
    p = _mock_provider(lambda req: httpx.Response(
        404, json={"error": "model 'llama3.2' not found"}))
    with pytest.raises(NotFoundError, match="ollama pull"):
        p.complete([Message("user", "oi")])


def test_sdk_real_connect_error():
    def handler(req):
        raise httpx.ConnectError("recusado")
    with pytest.raises(APIConnectionError, match="ollama serve"):
        _mock_provider(handler).complete([Message("user", "oi")])


async def test_sdk_real_async_complete():
    p = OllamaProvider("llama3.2", host="http://mock:11434",
                       transport=httpx.MockTransport(lambda req: httpx.Response(200, json=_resp("async"))))
    assert (await p.acomplete([Message("user", "oi")])).text == "async"
    await p.aclose()


def test_texto_multimodal_sem_imagem():
    p = OllamaProvider("m")
    msgs = p._msgs([Message("user", [TextPart("a"), TextPart("b")])])
    assert msgs == [{"role": "user", "content": "ab"}]
