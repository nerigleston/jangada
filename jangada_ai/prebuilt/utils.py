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


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("expressão não permitida (só aritmética)")


def calculator(expression: str) -> str:
    """Calcula uma expressão aritmética (soma, subtração, multiplicação, divisão,
    potência, módulo e parênteses). Use para qualquer conta numérica.

    expression: a expressão, ex.: "(2 + 3) * 4 ** 2".
    """
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_eval(tree.body))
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
