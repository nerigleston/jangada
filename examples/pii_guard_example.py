"""PIIGuard: mascara CPF, CNPJ, e-mail e telefone antes de irem ao provider.

Determinístico (regex + dígitos verificadores), sem LLM extra.
"""
from jangada_ai import LLM, PIIGuard

guard = PIIGuard()  # mode="redact", check="input"
print(guard.redact("CPF 529.982.247-25, ana@exemplo.com.br, (11) 98765-4321"))
# -> CPF [CPF], [EMAIL], [TELEFONE]

llm = LLM("openai", "gpt-4o-mini", guardrails=[PIIGuard(check="both")])
comp = llm.complete("Resuma o pedido do cliente CNPJ 11.222.333/0001-81: 3 notebooks.")
print(comp.text)  # o modelo só viu [CNPJ]

# modo block: recusa em vez de mascarar
estrito = LLM("openai", "gpt-4o-mini", guardrails=[PIIGuard(mode="block")])
print(estrito.complete("meu e-mail é ana@exemplo.com.br").raw)
# -> {'guardrail': 'dado pessoal na entrada: email'}
