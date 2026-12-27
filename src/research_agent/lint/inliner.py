"""Turn multi-line code with variables into one single-line expression."""

from __future__ import annotations

from research_agent.lint.grammar import (
    Assign,
    BinOp,
    Call,
    Node,
    Num,
    Program,
    Str,
    Ternary,
    Unary,
    Var,
    parse,
)

_PREC = {
    "||": 1,
    "&&": 2,
    "<": 3,
    "<=": 3,
    ">": 3,
    ">=": 3,
    "==": 3,
    "!=": 3,
    "+": 4,
    "-": 4,
    "*": 5,
    "/": 5,
    "^": 6,
}
_UNARY_PREC = 7
_TERNARY_PREC = 0


def substitute(node: Node, env: dict[str, Node]) -> Node:
    """Replace variables by their (already substituted) definitions."""
    match node:
        case Var() if node.name in env:
            return env[node.name]
        case Call():
            return Call(
                node.name,
                tuple(substitute(a, env) for a in node.args),
                tuple((k, substitute(v, env)) for k, v in node.kwargs),
            )
        case BinOp():
            return BinOp(node.op, substitute(node.left, env), substitute(node.right, env))
        case Unary():
            return Unary(node.op, substitute(node.operand, env))
        case Ternary():
            return Ternary(
                substitute(node.cond, env),
                substitute(node.then, env),
                substitute(node.otherwise, env),
            )
    return node


def resolve(program: Program) -> tuple[Node | None, dict[str, Node]]:
    """Substitute every assignment into later statements.

    Returns (output expression or None when the last statement is an assignment, env).
    """
    env: dict[str, Node] = {}
    output: Node | None = None
    for stmt in program.statements:
        if isinstance(stmt, Assign):
            env[stmt.name] = substitute(stmt.value, env)
            output = None
        else:
            output = substitute(stmt, env)
    return output, env


def to_source(node: Node, parent_prec: int = -1) -> str:
    """Print an AST as single-line Fast Expression, adding parentheses only where needed."""
    match node:
        case Num():
            return node.canonical()
        case Str():
            return f'"{node.value}"'
        case Var():
            return node.name
        case Call():
            parts = [to_source(a) for a in node.args]
            parts += [f"{k}={to_source(v)}" for k, v in node.kwargs]
            return f"{node.name}({', '.join(parts)})"
        case BinOp():
            p = _PREC[node.op]
            if node.op == "^":  # right-associative
                left, right = to_source(node.left, p + 1), to_source(node.right, p)
            elif p == 3:  # comparisons don't chain
                left, right = to_source(node.left, p + 1), to_source(node.right, p + 1)
            else:  # left-associative
                left, right = to_source(node.left, p), to_source(node.right, p + 1)
            text = f"{left} {node.op} {right}"
            return f"({text})" if p < parent_prec else text
        case Unary():
            text = f"{node.op}{to_source(node.operand, _UNARY_PREC + 1)}"
            return f"({text})" if _UNARY_PREC < parent_prec else text
        case Ternary():
            text = (
                f"{to_source(node.cond, 1)} ? {to_source(node.then)} : {to_source(node.otherwise)}"
            )
            return f"({text})" if _TERNARY_PREC <= parent_prec else text
        case Program():
            return "; ".join(to_source(s) for s in node.statements)
        case Assign():
            return f"{node.name} = {to_source(node.value)}"
    raise TypeError(f"unknown node {node!r}")


def inline(expression: str) -> str:
    """Strip comments, substitute variables and return ONE single-line expression.

    Raises ValueError when there is no output expression (last statement is an assignment).
    Raises lark.exceptions.LarkError on syntax errors.
    """
    output, _ = resolve(parse(expression))
    if output is None:
        raise ValueError("no output expression: the last statement is an assignment")
    return to_source(output)
