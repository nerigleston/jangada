"""Validação de CPF e CNPJ — algoritmo puro (dígitos verificadores), sem rede.

`cpf_valido`/`cnpj_valido` devolvem `bool` (uso de biblioteca). `validar_cpf`/
`validar_cnpj`/`validar_documento` devolvem texto pronto para o modelo. A
validação é só dos dígitos verificadores — NÃO consulta a Receita (para o
cadastro real de um CNPJ, use `consultar_cnpj`).
"""
from __future__ import annotations


_DIG = "0123456789"
_ALFA = _DIG + "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _digitos(valor: str) -> str:
    """Mantém só os dígitos ASCII (aceita CPF/CNPJ com pontos, traço, barra).
    `str.isdigit()` aceitaria dígitos Unicode (²,٣) que quebram o `int()`."""
    return "".join(c for c in str(valor) if c in _DIG)


def _cnpj_chars(valor: str) -> str:
    """Normaliza um CNPJ numérico OU alfanumérico (IN RFB 2.229/2024, emitido a
    partir de jul/2026): maiúsculas, só [0-9A-Z] (descarta pontuação/espaços)."""
    return "".join(c for c in str(valor).upper() if c in _ALFA)


def _cnpj_formato_ok(n: str) -> bool:
    """14 posições: 12 alfanuméricas + 2 DVs numéricos."""
    return len(n) == 14 and n[12] in _DIG and n[13] in _DIG


def cpf_valido(cpf: str) -> bool:
    """`True` se os dígitos verificadores do CPF conferem. Rejeita tamanho
    errado e sequências repetidas (ex.: 111.111.111-11)."""
    n = _digitos(cpf)
    if len(n) != 11 or n == n[0] * 11:
        return False
    for pos in (9, 10):
        soma = sum(int(n[i]) * (pos + 1 - i) for i in range(pos))
        dv = (soma * 10) % 11 % 10
        if dv != int(n[pos]):
            return False
    return True


def cnpj_valido(cnpj: str) -> bool:
    """`True` se os dígitos verificadores do CNPJ conferem. Aceita o CNPJ
    numérico e o **alfanumérico** (12 primeiras posições [0-9A-Z]; valor de cada
    caractere = código ASCII − 48; DVs numéricos; mesmo módulo 11 e pesos).
    Rejeita tamanho errado e sequências repetidas."""
    n = _cnpj_chars(cnpj)
    if not _cnpj_formato_ok(n) or n == n[0] * 14:
        return False
    pesos = [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    for pos in (12, 13):
        janela = pesos[13 - pos:]  # 12 pesos p/ o 1º DV, 13 p/ o 2º
        soma = sum((ord(n[i]) - 48) * janela[i] for i in range(pos))
        dv = soma % 11
        dv = 0 if dv < 2 else 11 - dv
        if dv != int(n[pos]):
            return False
    return True


def formatar_cpf(cpf: str) -> str:
    """Formata 11 dígitos como 000.000.000-00 (devolve como veio se não der)."""
    n = _digitos(cpf)
    if len(n) != 11:
        return cpf
    return f"{n[:3]}.{n[3:6]}.{n[6:9]}-{n[9:]}"


def formatar_cnpj(cnpj: str) -> str:
    """Formata 14 posições como 00.000.000/0000-00 (numérico ou alfanumérico;
    devolve como veio se não dá)."""
    n = _cnpj_chars(cnpj)
    if len(n) != 14:
        return cnpj
    return f"{n[:2]}.{n[2:5]}.{n[5:8]}/{n[8:12]}-{n[12:]}"


def validar_cpf(cpf: str) -> str:
    """Valida um CPF (dígitos verificadores). Use para conferir se um CPF é
    numericamente válido antes de aceitá-lo.

    cpf: o CPF, com ou sem pontuação (ex.: "529.982.247-25" ou "52998224725").
    """
    n = _digitos(cpf)
    if len(n) != 11:
        return f"CPF inválido: esperado 11 dígitos, recebi {len(n)}."
    if cpf_valido(n):
        return f"CPF {formatar_cpf(n)} é válido."
    return f"CPF {formatar_cpf(n)} é inválido (dígitos verificadores não conferem)."


def validar_cnpj(cnpj: str) -> str:
    """Valida um CNPJ (dígitos verificadores). Use para conferir se um CNPJ é
    numericamente válido. Não consulta a Receita — para o cadastro, use
    `consultar_cnpj`.

    cnpj: o CNPJ, com ou sem pontuação (ex.: "11.222.333/0001-81"); aceita o
        formato alfanumérico novo (ex.: "12.ABC.345/01DE-35").
    """
    n = _cnpj_chars(cnpj)
    if len(n) != 14:
        return f"CNPJ inválido: esperado 14 caracteres, recebi {len(n)}."
    if not _cnpj_formato_ok(n):
        return f"CNPJ {formatar_cnpj(n)} é inválido (os 2 dígitos verificadores devem ser numéricos)."
    if cnpj_valido(n):
        return f"CNPJ {formatar_cnpj(n)} é válido."
    return f"CNPJ {formatar_cnpj(n)} é inválido (dígitos verificadores não conferem)."


def validar_documento(numero: str) -> str:
    """Valida um CPF (11 dígitos) ou CNPJ (14 dígitos), detectando qual é pela
    quantidade de dígitos. Use quando não souber de antemão o tipo do documento.

    numero: o documento, com ou sem pontuação.
    """
    n = _digitos(numero)
    alfa = _cnpj_chars(numero)
    if len(alfa) == 14 and alfa != n:  # tem letras: só pode ser CNPJ alfanumérico
        return validar_cnpj(alfa)
    if len(n) == 11:
        return validar_cpf(n)
    if len(n) == 14:
        return validar_cnpj(n)
    return f"Documento inválido: {len(n)} dígitos (CPF tem 11, CNPJ tem 14)."
