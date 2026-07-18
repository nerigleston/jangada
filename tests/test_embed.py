"""Embeddings: OpenAI/Gemini suportam; Anthropic/Groq levantam UnsupportedError."""
from __future__ import annotations

import pytest

from jangada_ai import LLM, observability_session
from jangada_ai.errors import UnsupportedError
from jangada_ai.providers.openai_compat import GroqProvider, OpenAIProvider


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _oa_embed_client(vectors, *, input_tokens=None):
    class Embeddings:
        def __init__(self): self.calls = []
        def create(self, **kw):
            self.calls.append(kw)
            usage = _Obj(prompt_tokens=input_tokens, total_tokens=input_tokens) if input_tokens is not None else None
            return _Obj(data=[_Obj(embedding=v) for v in vectors], usage=usage)
    ep = Embeddings()
    return _Obj(embeddings=ep), ep


def test_openai_embed_lista():
    prov = OpenAIProvider(model="text-embedding-3-small")
    prov._client, ep = _oa_embed_client([[0.1, 0.2], [0.3, 0.4]])
    out = prov.embed(["a", "b"], dimensions=2)
    assert out == [[0.1, 0.2], [0.3, 0.4]]
    assert ep.calls[-1]["input"] == ["a", "b"]
    assert ep.calls[-1]["dimensions"] == 2


def test_llm_embed_string_retorna_um_vetor():
    prov = OpenAIProvider(model="text-embedding-3-small")
    prov._client, _ = _oa_embed_client([[1.0, 2.0, 3.0]])
    llm = LLM("openai", "text-embedding-3-small")
    llm.provider = prov
    assert llm.embed("oi") == [1.0, 2.0, 3.0]          # str -> vetor único
    prov._client, _ = _oa_embed_client([[1.0], [2.0]])
    assert llm.embed(["a", "b"]) == [[1.0], [2.0]]      # lista -> lista de vetores


def test_llm_embed_reporta_observabilidade_com_tokens_custo_e_capability(monkeypatch):
    import time

    import jangada_ai.observability as obs_mod

    class Reporter:
        def __init__(self): self.sent = []
        def send(self, payload): self.sent.append(payload)

    reporter = Reporter()
    monkeypatch.setattr(obs_mod, "auto_observability", lambda: reporter)
    prov = OpenAIProvider(model="text-embedding-3-small")
    prov._client, _ = _oa_embed_client([[0.1, 0.2]], input_tokens=10)
    llm = LLM("openai", "text-embedding-3-small")
    llm.provider = prov

    with observability_session(name="rag.documents.ingest") as trace_id:
        assert llm.embed("documento") == [0.1, 0.2]
    for _ in range(80):
        if reporter.sent:
            break
        time.sleep(0.01)

    observation = reporter.sent[0]["observations"][0]
    assert reporter.sent[0]["trace"]["id"] == trace_id
    assert reporter.sent[0]["trace"]["name"] == "rag.documents.ingest"
    assert observation["name"] == "embed"
    assert observation["capabilities"] == ["embeddings"]
    assert observation["promptTokens"] == 10
    assert observation["costUsd"] > 0
    assert observation["latencyMs"] >= 0
    assert observation["output"] == [[0.1, 0.2]]


async def test_llm_aembed_reporta_observabilidade(monkeypatch):
    import time

    import jangada_ai.observability as obs_mod

    class Reporter:
        def __init__(self): self.sent = []
        def send(self, payload): self.sent.append(payload)

    class Embeddings:
        async def create(self, **kwargs):
            return _Obj(
                data=[_Obj(embedding=[0.3, 0.4])],
                usage=_Obj(prompt_tokens=7, total_tokens=7),
            )

    reporter = Reporter()
    monkeypatch.setattr(obs_mod, "auto_observability", lambda: reporter)
    prov = OpenAIProvider(model="text-embedding-3-small")
    prov._aclient = _Obj(embeddings=Embeddings())
    llm = LLM("openai", "text-embedding-3-small")
    llm.provider = prov

    assert await llm.aembed("documento") == [0.3, 0.4]
    for _ in range(80):
        if reporter.sent:
            break
        time.sleep(0.01)

    observation = reporter.sent[0]["observations"][0]
    assert observation["name"] == "aembed"
    assert observation["capabilities"] == ["embeddings"]
    assert observation["promptTokens"] == 7
    assert observation["output"] == [[0.3, 0.4]]


def test_groq_nao_suporta_embed():
    prov = GroqProvider(model="llama-3.3-70b")
    with pytest.raises(UnsupportedError):
        prov.embed(["x"])


def test_anthropic_nao_suporta_embed():
    from jangada_ai.providers.anthropic import AnthropicProvider
    with pytest.raises(UnsupportedError):
        AnthropicProvider(model="claude-opus-4-8").embed(["x"])


def test_gemini_embed():
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider
    prov = GeminiProvider(model="gemini-embedding-001")

    class Models:
        def embed_content(self, **kw):
            return _Obj(embeddings=[_Obj(values=[0.5, 0.6])])
    prov._client = _Obj(models=Models())
    out = prov.embed(["texto"])   # sem task -> sem import de types
    assert out == [[0.5, 0.6]]


def test_gemini_embed_conta_tokens_quando_usage_ausente():
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider

    class Models:
        def __init__(self): self.counted = []
        def embed_content(self, **kw):
            return _Obj(embeddings=[_Obj(values=[0.5]) for _ in kw["contents"]])
        def count_tokens(self, **kw):
            self.counted.append(kw)
            return _Obj(total_tokens=23)

    models = Models()
    prov = GeminiProvider(model="gemini-embedding-001")
    prov._client = _Obj(models=models)

    out = prov.embed(["primeiro", "segundo"])
    assert out.usage == {
        "input_tokens": 23,
        "source": "count_tokens",
        "estimated": False,
    }
    assert models.counted == [{
        "model": "gemini-embedding-001",
        "contents": ["primeiro", "segundo"],
    }]


async def test_gemini_aembed_conta_tokens_quando_usage_ausente():
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider

    class Models:
        async def embed_content(self, **kw):
            return _Obj(embeddings=[_Obj(values=[0.5]) for _ in kw["contents"]])
        async def count_tokens(self, **kw):
            return _Obj(total_tokens=17)

    models = Models()
    prov = GeminiProvider(model="gemini-embedding-001")
    prov._client = _Obj(aio=_Obj(models=models))

    out = await prov.aembed(["texto"])
    assert out.usage == {
        "input_tokens": 17,
        "source": "count_tokens",
        "estimated": False,
    }


def test_gemini_embed_estima_tokens_se_count_tokens_falhar():
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider

    class Models:
        def embed_content(self, **kw):
            return _Obj(embeddings=[_Obj(values=[0.5]) for _ in kw["contents"]])
        def count_tokens(self, **kw):
            raise RuntimeError("indisponível")

    prov = GeminiProvider(model="gemini-embedding-001")
    prov._client = _Obj(models=Models())
    out = prov.embed(["12345", "6789"])  # 9 caracteres / 4 = ceil(2.25) = 3
    assert out.usage == {
        "input_tokens": 3,
        "source": "estimated",
        "estimated": True,
    }


def test_gemini_embed_task_e_output_dimensionality():
    """`task` vira task_type e `output_dimensionality` flui via opts (5.5)."""
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider
    prov = GeminiProvider(model="gemini-embedding-001")

    capturado = {}

    class Models:
        def embed_content(self, **kw):
            capturado.update(kw)
            return _Obj(embeddings=[_Obj(values=[0.1, 0.2])])
    prov._client = _Obj(models=Models())

    prov.embed(["doc"], task="document", output_dimensionality=768)
    cfg = capturado["config"]
    assert cfg.task_type == "RETRIEVAL_DOCUMENT"
    assert cfg.output_dimensionality == 768


def test_gemini_embed_divide_em_lotes_de_100():
    """>100 textos são quebrados em lotes de <=100 (limite do BatchEmbedContents)."""
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider
    prov = GeminiProvider(model="gemini-embedding-001")

    class Models:
        def __init__(self): self.batches = []
        def embed_content(self, **kw):
            lote = kw["contents"]
            self.batches.append(len(lote))
            return _Obj(embeddings=[_Obj(values=[float(len(lote))]) for _ in lote])
    models = Models()
    prov._client = _Obj(models=models)

    out = prov.embed([f"t{i}" for i in range(250)])
    assert models.batches == [100, 100, 50]     # 3 chamadas, nenhuma > 100
    assert len(out) == 250                       # ordem/quantidade preservadas


async def test_gemini_aembed_divide_em_lotes_de_100():
    """Paridade async: aembed também respeita o limite de 100/lote."""
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider
    prov = GeminiProvider(model="gemini-embedding-001")

    class Models:
        def __init__(self): self.batches = []
        async def embed_content(self, **kw):
            lote = kw["contents"]
            self.batches.append(len(lote))
            return _Obj(embeddings=[_Obj(values=[0.0]) for _ in lote])
    models = Models()
    prov._client = _Obj(aio=_Obj(models=models))   # aclient -> client.aio no Gemini

    out = await prov.aembed([f"t{i}" for i in range(201)])
    assert models.batches == [100, 100, 1]
    assert len(out) == 201


def test_gemini_embed_batch_size_customizado():
    """batch_size (1..100) controla o tamanho do lote enviado ao Gemini."""
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider
    prov = GeminiProvider(model="gemini-embedding-001")

    class Models:
        def __init__(self): self.batches = []
        def embed_content(self, **kw):
            lote = kw["contents"]
            self.batches.append(len(lote))
            return _Obj(embeddings=[_Obj(values=[0.0]) for _ in lote])
    models = Models()
    prov._client = _Obj(models=models)

    out = prov.embed([f"t{i}" for i in range(10)], batch_size=3)
    assert models.batches == [3, 3, 3, 1]   # fatia de 3 em 3
    assert len(out) == 10


@pytest.mark.parametrize("ruim", [0, -1, 101, 1000, 2.5, True])
def test_gemini_embed_batch_size_invalido(ruim):
    """Fora de 1..100 (ou não-inteiro) levanta ValueError, sem chamar a API."""
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider
    prov = GeminiProvider(model="gemini-embedding-001")

    class Models:
        def embed_content(self, **kw):
            raise AssertionError("não deveria chamar a API com batch_size inválido")
    prov._client = _Obj(models=Models())

    with pytest.raises(ValueError):
        prov.embed(["a", "b"], batch_size=ruim)


def test_llm_embed_repassa_batch_size_ao_gemini():
    """LLM.embed expõe batch_size e o repassa ao provider."""
    pytest.importorskip("google.genai")
    from jangada_ai.providers.gemini import GeminiProvider
    prov = GeminiProvider(model="gemini-embedding-001")

    class Models:
        def __init__(self): self.batches = []
        def embed_content(self, **kw):
            lote = kw["contents"]
            self.batches.append(len(lote))
            return _Obj(embeddings=[_Obj(values=[0.1]) for _ in lote])
    models = Models()
    prov._client = _Obj(models=models)

    llm = LLM("gemini", "gemini-embedding-001")
    llm.provider = prov
    llm.embed([f"t{i}" for i in range(5)], batch_size=2)
    assert models.batches == [2, 2, 1]


def test_openai_embed_ignora_batch_size():
    """batch_size é específico do Gemini; OpenAI aceita e ignora (não vaza p/ o SDK)."""
    prov = OpenAIProvider(model="text-embedding-3-small")
    prov._client, ep = _oa_embed_client([[0.1], [0.2]])
    out = prov.embed(["a", "b"], batch_size=50)
    assert out == [[0.1], [0.2]]
    assert "batch_size" not in ep.calls[-1]   # não foi repassado ao embeddings.create
