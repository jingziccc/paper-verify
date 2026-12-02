"""受限 Python AST 算术沙箱：替代大模型口算与危险 eval()。"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable

from .schemas import CalcResult

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sum": sum}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_ast(node.left), _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("指数过大，已拦截")
        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ZeroDivisionError("除数不能为 0")
        return float(_BIN_OPS[type(node.op)](left, right))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        args = [
            [_eval_ast(e) for e in a.elts] if isinstance(a, (ast.List, ast.Tuple)) else _eval_ast(a)
            for a in node.args
        ]
        return float(_FUNCS[node.func.id](*args))
    raise ValueError(f"禁止的表达式节点: {type(node).__name__}")


def safe_python_calc(expression: str, scope_consistent: bool = True) -> CalcResult:
    """白名单求值；口径不一致时代码层强拦截。"""
    expr = (expression or "").strip()
    if not scope_consistent:
        return CalcResult(
            ok=False,
            expression=expr,
            error="比较口径不一致，禁止计算",
            blocked_reason="SCOPE_CONFLICT_BLOCKED",
        )
    if not expr or len(expr) > 200:
        return CalcResult(ok=False, expression=expr[:60], error="表达式为空或超长")
    try:
        val = round(_eval_ast(ast.parse(expr, mode="eval")), 4)
        return CalcResult(
            ok=True, expression=expr, value=val, formatted=f"{val:.4f}".rstrip("0").rstrip(".")
        )
    except Exception as exc:
        return CalcResult(ok=False, expression=expr, error=f"{type(exc).__name__}: {exc}")
