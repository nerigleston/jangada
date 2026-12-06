"""PIIGuard: detecção de dados pessoais (CPF, CNPJ, e-mail, telefone), redact e block."""
from __future__ import annotations

import pytest

from jangada_ai import LLM, Message, PIIGuard
from jangada_ai.errors import GuardrailError
from jangada_ai.message import Completion, TextPart, ToolResultPart
from jangada_ai.providers.base import Provider
from jangada_ai.providers.registry import register

CPF = "529.982.247-25"
CNPJ = "11.222.333/0001-81"
CNPJ_ALFA = "12.ABC.345/01DE-35"


class _Captura(Provider):
    """Guarda as mensagens recebidas e responde o texto fixo `resposta`."""

    name = "captura"
    vistos: list[list[Message]] = []
    resposta = "ok"

    def _build_client(self):
        return None

    def _build_async_client(self):
        return None

    def _resp(self, messages):
        _Captura.vistos.append(list(messages))
        return Completion(text=_Captura.resposta, model=self.model, provider=self.name)

    def complete(self, messages, **o):
        return self._resp(messages)

    async def acomplete(self, messages, **o):
        return self._resp(messages)

    def parse(self, messages, schema, **o):
        return self._resp(messages)

    async def aparse(self, messages, schema, **o):
        return self._resp(messages)

    def stream(self, messages, **o):
        _Captura.vistos.append(list(messages))
        yield "ok"

    async def astream(self, messages, **o):
        _Captura.vistos.append(list(messages))
        yield "ok"


@pytest.fixture(autouse=True)
def _registra():
    register("captura", lambda: _Captura)
    _Captura.vistos = []
    _Captura.resposta = "ok"
    yield


def _ultimo_user() -> str:
    return _Captura.vistos[-1][-1].content


# -------------------- texto --------------------
def test_redact_tipos_embutidos():
    g = PIIGuard()
    t = g.redact(f"cpf {CPF}, cnpj {CNPJ}, alfa {CNPJ_ALFA}, a.b@x.com.br, (11) 98765-4321")
    assert t == "cpf [CPF], cnpj [CNPJ], alfa [CNPJ], [EMAIL], [TELEFONE]"


def test_cpf_invalido_nao_e_mascarado_com_validate():
    assert PIIGuard().redact("pedido 123.456.789-00") == "pedido 123.456.789-00"
    assert PIIGuard(validate=False).redact("pedido 123.456.789-00") == "pedido [CPF]"


def test_cpf_sem_pontuacao_e_telefone_com_ddi():
    g = PIIGuard()
    assert g.redact("52998224725") == "[CPF]"
    assert g.redact("ligue +55 21 3333-4444") == "ligue [TELEFONE]"


def test_find_detect_e_patterns():
    g = PIIGuard(detect=["email"], patterns={"matricula": r"MAT-\d{4}"})
    assert g.find(f"x@y.com {CPF} MAT-1234") == [("email", "x@y.com"), ("matricula", "MAT-1234")]


def test_placeholder_customizado():
    assert PIIGuard(placeholder="<{tipo}>").redact("x@y.com") == "<EMAIL>"


def test_parametros_invalidos():
    with pytest.raises(ValueError):
        PIIGuard(mode="ocultar")
    with pytest.raises(ValueError):
        PIIGuard(check="meio")
    with pytest.raises(ValueError):
        PIIGuard(detect=["rg"])


# -------------------- redact no input --------------------
def test_redact_input_chega_mascarado_ao_provider():
    llm = LLM("captura", "m", guardrails=[PIIGuard()])
    comp = llm.complete(f"Meu CPF é {CPF}")
    assert comp.text == "ok"
    assert _ultimo_user() == "Meu CPF é [CPF]"


def test_redact_nao_altera_historico_do_usuario():
    hist = [Message("user", f"email x@y.com"), Message("assistant", "anotado")]
    llm = LLM("captura", "m", guardrails=[PIIGuard()])
    llm.complete("e agora?", history=hist)
    assert hist[0].content == "email x@y.com"  # objeto original intacto
    assert _Captura.vistos[-1][0].content == "email [EMAIL]"  # histórico mascarado no envio


def test_redact_parts_e_tool_result():
    hist = [
        Message("user", [TextPart(f"cnpj {CNPJ}")]),
        Message("assistant", "vou consultar"),
        Message("tool", [ToolResultPart("c1", f"titular CPF {CPF}")]),
    ]
    llm = LLM("captura", "m", guardrails=[PIIGuard()])
    llm.complete(None, history=hist)
    enviado = _Captura.vistos[-1]
    assert enviado[0].content[0].text == "cnpj [CNPJ]"
    assert enviado[2].content[0].content == "titular CPF [CPF]"
    assert enviado[2].content[0].tool_call_id == "c1"


def test_redact_vale_no_stream():
    llm = LLM("captura", "m", guardrails=[PIIGuard()])
    assert "".join(llm.stream(f"cpf {CPF}")) == "ok"
    assert _ultimo_user() == "cpf [CPF]"


# -------------------- block --------------------
def test_block_recusa_sem_chamar_modelo():
    llm = LLM("captura", "m", guardrails=[PIIGuard(mode="block")])
    comp = llm.complete(f"cpf {CPF}")
    assert comp.raw == {"guardrail": "dado pessoal na entrada: cpf"}
    assert _Captura.vistos == []


def test_block_raise_on_block():
    llm = LLM("captura", "m", guardrails=[PIIGuard(mode="block", raise_on_block=True)])
    with pytest.raises(GuardrailError):
        llm.complete("x@y.com")


def test_block_checa_so_o_novo_por_padrao():
    hist = [Message("user", "x@y.com"), Message("assistant", "ok")]
    llm = LLM("captura", "m", guardrails=[PIIGuard(mode="block")])
    assert llm.complete("tudo bem?", history=hist).text == "ok"
    llm2 = LLM("captura", "m", guardrails=[PIIGuard(mode="block", check_history=True)])
    assert llm2.complete("tudo bem?", history=hist).raw == {"guardrail": "dado pessoal na entrada: email"}


# -------------------- output --------------------
def test_output_redact():
    _Captura.resposta = f"O CPF do cliente é {CPF}"
    llm = LLM("captura", "m", guardrails=[PIIGuard(check="output")])
    assert llm.complete("qual o cpf?").text == "O CPF do cliente é [CPF]"


def test_output_block():
    _Captura.resposta = "escreva para x@y.com"
    llm = LLM("captura", "m", guardrails=[PIIGuard(check="output", mode="block")])
    comp = llm.complete("contato?")
    assert comp.raw == {"guardrail": "dado pessoal na saída: email"}


def test_input_so_nao_mexe_na_saida():
    _Captura.resposta = "x@y.com"
    llm = LLM("captura", "m", guardrails=[PIIGuard()])
    assert llm.complete("oi").text == "x@y.com"


# -------------------- async --------------------
async def test_async_redact_input_e_output():
    _Captura.resposta = "fone (11) 98765-4321"
    llm = LLM("captura", "m", guardrails=[PIIGuard(check="both")])
    comp = await llm.acomplete(f"cpf {CPF}")
    assert comp.text == "fone [TELEFONE]"
    assert _ultimo_user() == "cpf [CPF]"


async def test_async_block():
    llm = LLM("captura", "m", guardrails=[PIIGuard(mode="block")])
    comp = await llm.acomplete(f"cnpj {CNPJ}")
    assert comp.raw == {"guardrail": "dado pessoal na entrada: cnpj"}


async def test_async_stream_redact():
    llm = LLM("captura", "m", guardrails=[PIIGuard()])
    out = [t async for t in llm.astream("x@y.com")]
    assert out == ["ok"]
    assert _ultimo_user() == "[EMAIL]"
