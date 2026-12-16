"""Prazo entre pedaços do stream: o stream que trava no meio não prende a tela.

Se depois do primeiro pedaço o próximo demorar mais de 10 segundos, o stream é
encerrado com APITimeoutError, e você fica com o que já tinha chegado.

Requer OPENAI_API_KEY.
"""
from jangada_ai import LLM
from jangada_ai.errors import APITimeoutError

llm = LLM("openai", "gpt-4o-mini", first_token_timeout=3, chunk_timeout=10)

texto = []
try:
    for pedaco in llm.stream("Escreva um parágrafo sobre jangadas do Ceará."):
        texto.append(pedaco)
        print(pedaco, end="", flush=True)
    print()
except APITimeoutError as e:
    print("\n[stream parou no meio]", e)
    print("recebido até aqui:", "".join(texto))
