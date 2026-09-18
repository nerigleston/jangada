"""Ferramentas utilitárias dep-free: cálculo e data/hora."""
from __future__ import annotations

import ast
import operator
from datetime import datetime

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos,
}


_MAX_EXPOENTE = 1000      # |expoente| máximo em `**`
_MAX_DIGITOS = 10_000     # tamanho máximo de um inteiro intermediário/final


def _checa(v):
    if isinstance(v, float) and v in (float("inf"), float("-inf")):
        raise OverflowError
    if isinstance(v, int) and not isinstance(v, bool) and abs(v) >= 10 ** _MAX_DIGITOS:
        raise ValueError(f"resultado grande demais (mais de {_MAX_DIGITOS} dígitos)")
    return v


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        esq, dir_ = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(dir_) > _MAX_EXPOENTE:
                raise ValueError(f"expoente grande demais (máx. {_MAX_EXPOENTE})")
            if isinstance(esq, int) and isinstance(dir_, int) and dir_ > 0 \
                    and abs(esq) > 1 and dir_ * len(str(abs(esq))) > _MAX_DIGITOS * 2:
                raise ValueError(f"resultado grande demais (mais de {_MAX_DIGITOS} dígitos)")
        return _checa(_OPS[type(node.op)](esq, dir_))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("expressão não permitida (só aritmética)")


def calculator(expression: str) -> str:
    """Calcula uma expressão aritmética (soma, subtração, multiplicação, divisão,
    potência, módulo e parênteses). Use para qualquer conta numérica.

    expression: a expressão, ex.: "(2 + 3) * 4 ** 2".
    """
    try:
        if len(str(expression)) > 1000:
            raise ValueError("expressão longa demais")
        tree = ast.parse(str(expression), mode="eval")
        return str(_eval(tree.body))
    except OverflowError:
        return "Erro ao calcular: resultado grande demais para representar."
    except (RecursionError, MemoryError):
        return "Erro ao calcular: expressão complexa demais."
    except (SyntaxError, ValueError, ZeroDivisionError, KeyError, TypeError) as e:
        return f"Erro ao calcular: {e}"


def current_datetime(timezone: str = "UTC") -> str:
    """Retorna a data e hora ATUAIS. Use sempre que precisar saber "agora",
    "hoje", o dia da semana ou para calcular prazos/idades.

    timezone: nome IANA do fuso (ex.: "America/Sao_Paulo", "UTC").
    """
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(timezone)
    except Exception:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo("UTC")
    agora = datetime.now(tz)
    return agora.strftime("%Y-%m-%d %H:%M:%S %Z (%A)")
