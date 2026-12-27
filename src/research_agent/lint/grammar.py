"""Lark grammar and AST for BRAIN Fast Expression.

Supports ``#`` comments, free whitespace/newlines, ``name = expr;`` assignments and
``;``-separated statements (the last statement is the output). It also parses the C
ternary ``a ? b : c``, only so the linter can reject it with a clear message.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from lark import Lark, Token, Transformer, v_args

GRAMMAR = r"""
?start: program

program: stmt (";" stmt)* ";"?

?stmt: assign
     | expr

assign: NAME "=" expr

?expr: or_expr
     | or_expr "?" expr ":" expr        -> ternary

?or_expr: and_expr
        | or_expr "||" and_expr         -> or_

?and_expr: cmp
         | and_expr "&&" cmp            -> and_

?cmp: sum
    | sum CMP_OP sum                    -> compare

?sum: product
    | sum ADD_OP product                -> binop

?product: power
        | product MUL_OP power          -> binop

?power: unary
      | unary "^" power                 -> pow

?unary: atom
      | "-" unary                       -> neg
      | "+" unary                       -> pos
      | "!" unary                       -> not_

?atom: NUMBER                           -> number
     | STRING                           -> string
     | call
     | NAME                             -> var
     | "(" expr ")"

call: NAME "(" [args] ")"
args: arg ("," arg)*
?arg: kwarg
    | expr
kwarg: NAME "=" expr

CMP_OP: "<=" | ">=" | "==" | "!=" | "<" | ">"
ADD_OP: "+" | "-"
MUL_OP: "*" | "/"
NAME: /[A-Za-z_][A-Za-z0-9_]*/
STRING: /"[^"]*"/ | /'[^']*'/
NUMBER: /(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?/

COMMENT: /#[^\n]*/

%ignore /[ \t\r\n]+/
%ignore COMMENT
"""


# ---- AST ------------------------------------------------------------------------------
class Node:
    pass


@dataclass(frozen=True)
class Num(Node):
    value: float

    @property
    def is_int(self) -> bool:
        return float(self.value).is_integer()

    def canonical(self) -> str:
        if self.is_int:
            return str(int(self.value))
        return format(Decimal(repr(float(self.value))), "f")  # BRAIN cannot read 1e-09


@dataclass(frozen=True)
class Str(Node):
    value: str


@dataclass(frozen=True)
class Var(Node):
    name: str


@dataclass(frozen=True)
class Call(Node):
    name: str
    args: tuple[Node, ...]
    kwargs: tuple[tuple[str, Node], ...] = ()


@dataclass(frozen=True)
class BinOp(Node):
    op: str
    left: Node
    right: Node


@dataclass(frozen=True)
class Unary(Node):
    op: str
    operand: Node


@dataclass(frozen=True)
class Ternary(Node):
    cond: Node
    then: Node
    otherwise: Node


@dataclass(frozen=True)
class Assign(Node):
    name: str
    value: Node


@dataclass(frozen=True)
class Program(Node):
    statements: tuple[Node, ...]


@dataclass(frozen=True)
class _KwArg:
    name: str
    value: Node


@v_args(inline=True)
class _ToAst(Transformer):
    def program(self, *stmts):
        return Program(tuple(stmts))

    def assign(self, name: Token, value):
        return Assign(str(name), value)

    def ternary(self, cond, then, otherwise):
        return Ternary(cond, then, otherwise)

    def or_(self, a, b):
        return BinOp("||", a, b)

    def and_(self, a, b):
        return BinOp("&&", a, b)

    def compare(self, a, op: Token, b):
        return BinOp(str(op), a, b)

    def binop(self, a, op: Token, b):
        return BinOp(str(op), a, b)

    def pow(self, a, b):
        return BinOp("^", a, b)

    def neg(self, x):
        return Unary("-", x)

    def pos(self, x):
        return Unary("+", x)

    def not_(self, x):
        return Unary("!", x)

    def number(self, tok: Token):
        return Num(float(tok))

    def string(self, tok: Token):
        return Str(str(tok)[1:-1])

    def var(self, tok: Token):
        return Var(str(tok))

    def kwarg(self, name: Token, value):
        return _KwArg(str(name), value)

    def args(self, *items):
        return list(items)

    def call(self, name: Token, args=None):
        args = args or []
        positional = tuple(a for a in args if not isinstance(a, _KwArg))
        kwargs = tuple((a.name, a.value) for a in args if isinstance(a, _KwArg))
        return Call(str(name), positional, kwargs)


_PARSER = Lark(GRAMMAR, parser="lalr", maybe_placeholders=True)


def parse(text: str) -> Program:
    """Parse an expression. Raises lark.exceptions.LarkError on syntax errors."""
    tree = _PARSER.parse(text)
    result = _ToAst().transform(tree)
    if not isinstance(result, Program):
        result = Program((result,))
    return result


def canonical(node: Node) -> str:
    """Whitespace-free normalized text, used for the dedupe hash."""
    match node:
        case Num():
            return node.canonical()
        case Str():
            return f'"{node.value}"'
        case Var():
            return node.name
        case Call():
            parts = [canonical(a) for a in node.args]
            parts += [f"{k}={canonical(v)}" for k, v in node.kwargs]
            return f"{node.name}({','.join(parts)})"
        case BinOp():
            return f"({canonical(node.left)}{node.op}{canonical(node.right)})"
        case Unary():
            return f"{node.op}{canonical(node.operand)}"
        case Ternary():
            return f"({canonical(node.cond)}?{canonical(node.then)}:{canonical(node.otherwise)})"
        case Assign():
            return f"{node.name}={canonical(node.value)}"
        case Program():
            return ";".join(canonical(s) for s in node.statements)
    raise TypeError(f"unknown node {node!r}")


def children(node: Node) -> list[Node]:
    match node:
        case Call():
            return [*node.args, *(v for _, v in node.kwargs)]
        case BinOp():
            return [node.left, node.right]
        case Unary():
            return [node.operand]
        case Ternary():
            return [node.cond, node.then, node.otherwise]
        case Assign():
            return [node.value]
        case Program():
            return list(node.statements)
    return []
