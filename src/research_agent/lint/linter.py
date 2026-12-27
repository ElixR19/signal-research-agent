"""Static checks for Fast Expression alphas, run before anything is sent to BRAIN."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

from lark.exceptions import LarkError, UnexpectedCharacters, UnexpectedEOF, UnexpectedToken

from research_agent.datasets import ANALYST_PREFIX, BLACKLIST_SUFFIXES, UNVERIFIED_PREFIXES
from research_agent.knowledge.defaults import CONSTANTS, LOOKBACK_GRID, RESERVED
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.knowledge.labels import (
    COMPANY_TOTALS,
    ESTIMATE_COUNT,
    PER_SHARE,
    UNKNOWN,
    label_of,
)
from research_agent.lint.grammar import (
    Assign,
    BinOp,
    Call,
    Node,
    Num,
    Program,
    Ternary,
    Unary,
    Var,
    canonical,
    children,
    parse,
)
from research_agent.lint.inliner import resolve, to_source

NORMALIZERS = frozenset({"rank", "zscore", "group_rank", "scale"})
UNIT_SAFE_WRAPPERS = frozenset({"rank", "zscore", "group_rank"})
ARITHMETIC = frozenset({"+", "-", "*", "/"})
# W101 also accepts a normalized signal centered by an outer group_neutralize
CENTERABLE = frozenset({*NORMALIZERS, "ts_rank"})

# Sign analysis for E013 (one-sided book). Only operators whose sign behaviour is certain
# are listed; anything else is "unknown" and never flagged.
NONNEG_OPS = frozenset({"rank", "ts_rank", "group_rank", "sigmoid", "abs", "is_nan"})
SIGN_PRESERVING_OPS = frozenset(
    {
        "ts_decay_linear",
        "ts_mean",
        "ts_sum",
        "ts_median",
        "ts_backfill",
        "hump",
        "signed_power",
        "scale",
    }
)
COMPARISONS = frozenset({"<", "<=", ">", ">=", "==", "!=", "&&", "||"})
# Valuation sign for W109. A price-over-fundamental ratio (P/E, price-to-book, EV/EBITDA) is
# high when a stock is expensive, so ranking it without a minus buys expensive stocks. Decided
# from the field's description: names mislead (a "p...cf" field may be cash flow-to-price).
_FUNDAMENTAL = (
    r"(?:(?:ttm|ntm|ltm|forward|fwd|trailing|leading|current|total|net|tangible|operating|free"
    r"|mean|median|\d+[mqy])[\s-]+)*"
    r"(?:book|earnings|eps|sales|revenues?|cash[\s-]?flows?|cf|fcf|ocf|ebitda?|assets?"
    r"|dividends?|equity|nav)\b"
)
_PRICE_OVER_FUNDAMENTAL = re.compile(
    rf"\b(?:price|market\s+cap(?:itali[sz]ation)?|enterprise\s+value|ev)"
    rf"(?:\s*/\s*|[\s-]+(?:to|over)[\s-]+){_FUNDAMENTAL}"
    r"|\bp\s*/\s*(?:e|b|s|cf|fcf|ocf)\b"
    r"|\b(?:pe|price[\s-](?:earnings|book|sales))\s+(?:ratio|multiple)\b",
    re.IGNORECASE,
)
_ALREADY_FLIPPED = re.compile(
    r"\b(?:inverse|inverted|reciprocal|negated|negative)\b", re.IGNORECASE
)
# Operators whose output rises with their first argument.
MONOTONIC_OPS = SIGN_PRESERVING_OPS | {
    "rank",
    "ts_rank",
    "group_rank",
    "zscore",
    "ts_zscore",
    "group_zscore",
    "group_neutralize",
    "ts_scale",
    "winsorize",
    "truncate",
    "sigmoid",
    "log",
    "sqrt",
}
# W110: a price in dollars says how a share is quoted, not whether it is cheap or liked, so
# ranking it compares nothing. Which fields are prices is read from their description.
_PRICE_IDS = frozenset({"open", "high", "low", "close", "vwap"})
_PRICE = re.compile(r"\b(?:price|vwap)\b", re.IGNORECASE)
_NOT_A_LEVEL = re.compile(
    r"%|/|\bto[\s-]price|\bprice[\s-](?:to|adj|link)|\bearnings[\s-]price"
    r"|\b(?:change|minus|difference|returns?|momentum|moves?|volatility|ranks?|yield|ratio"
    r"|sensitivity|scaled|minutes|growth|revisions?|composite|surprise)\b",
    re.IGNORECASE,
)
_PER_SHARE = re.compile(r"\bper[\s-]share\b|\b(?:eps|bvps|cfps|dps)\b", re.IGNORECASE)
_PER_SHARE_ID = re.compile(r"(?:^|_)(?:eps|bvps|cfps|dps)[a-z]?(?:_|$)")
# W114: what keeps an amount an amount, and what compares a stock only with its own past, where
# a mix of units mostly cancels out.
_KEEPS_UNIT = frozenset(
    {"ts_mean", "ts_decay_linear", "ts_sum", "ts_backfill", "ts_delay", "ts_delta", "ts_av_diff"}
    | {"ts_std_dev", "hump", "abs", "reverse", "winsorize", "truncate", "last_diff_value"}
    | {"vec_avg", "vec_sum"}
)
_OWN_PAST = frozenset({"ts_rank", "ts_zscore", "ts_corr", "ts_covariance", "ts_quantile"})
_IS_RATIO = re.compile(r"%|/|\bratio\b|\bto\b|-to-", re.IGNORECASE)
# Operators that compare stocks with each other on one day.
CROSS_SECTIONAL = frozenset(
    {
        "rank",
        "zscore",
        "scale",
        "normalize",
        "quantile",
        "group_rank",
        "group_zscore",
        "group_scale",
        "group_neutralize",
    }
)
# Operators whose output is still a price when their first argument is one.
LEVEL_OPS = frozenset(
    {
        "ts_mean",
        "ts_decay_linear",
        "ts_sum",
        "ts_backfill",
        "ts_delay",
        "hump",
        "abs",
        "log",
        "sqrt",
        "power",
        "signed_power",
        "reverse",
        "inverse",
        "winsorize",
        "truncate",
        "last_diff_value",
        "kth_element",
        "densify",
        "group_backfill",
        "vec_avg",
        "vec_sum",
    }
)
_AS_BINOP = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}
# W111: fields that hold several values per stock and day.
_VECTOR = re.compile(r"\bvector\b", re.IGNORECASE)


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    fix: str = ""

    @property
    def is_error(self) -> bool:
        return self.code.startswith("E")


@dataclass
class LintResult:
    expression: str
    errors: list[Issue] = field(default_factory=list)
    warnings: list[Issue] = field(default_factory=list)
    ast_hash: str | None = None
    inlined: str | None = None  # single-line form of the output expression
    had_variables: bool = False  # input had comments, newlines or variables

    @property
    def ok(self) -> bool:
        return not self.errors

    def codes(self) -> list[str]:
        return [i.code for i in (*self.errors, *self.warnings)]


class _Linter:
    def __init__(self, kb: KnowledgeBase, result: LintResult) -> None:
        self.kb = kb
        self.result = result
        self._seen: set[tuple[str, str]] = set()
        self.assigned: set[str] = set()

    def add(self, code: str, message: str, fix: str = "") -> None:
        key = (code, message)
        if key in self._seen:
            return
        self._seen.add(key)
        issue = Issue(code, message, fix)
        (self.result.errors if issue.is_error else self.result.warnings).append(issue)

    # ---- tree walk --------------------------------------------------------------------
    def walk(self, node: Node, decay_depth: int = 0, kwarg_value: bool = False) -> None:
        match node:
            case Ternary():
                self.add(
                    "E002",
                    "ternary 'cond ? a : b' is not allowed",
                    "use if_else(cond, a, b)",
                )
            case Assign():
                self.assigned.add(node.name)
                if node.name in RESERVED:
                    self.add(
                        "E006",
                        f"'{node.name}' is a reserved word and cannot be a variable",
                        "rename it",
                    )
            case Var():
                if not kwarg_value:
                    self.check_identifier(node.name)
            case Call():
                self.check_call(node)
                if node.name == "ts_decay_linear":
                    decay_depth += 1
                    if decay_depth >= 2:
                        self.add(
                            "W107",
                            "ts_decay_linear is nested inside another ts_decay_linear",
                            "keep a single decay; double decay over-smooths and lags the signal",
                        )
            case BinOp():
                if node.op in ARITHMETIC:
                    for side in (node.left, node.right):
                        name = _raw_anl(side)
                        if name:
                            self.add(
                                "W103",
                                f"raw analyst field '{name}' used directly in '{node.op}' arithmetic",
                                f"wrap it first, e.g. rank({name}) or zscore({name}),"
                                " to avoid unit errors",
                            )
        if isinstance(node, Call):
            for arg in node.args:
                self.walk(arg, decay_depth)
            for _, value in node.kwargs:
                self.walk(value, decay_depth, kwarg_value=True)
        else:
            for child in children(node):
                self.walk(child, decay_depth)

    def check_identifier(self, name: str) -> None:
        kb = self.kb
        if name in RESERVED:
            self.add("E006", f"'{name}' is a reserved word and cannot be used as a variable")
            return
        if name.endswith(BLACKLIST_SUFFIXES):
            self.add(
                "E005",
                f"blacklisted field '{name}': event-type fields (_ups/_downs/_votes)"
                " fail with all operators",
                "use the matching value/estimate field instead",
            )
            return
        if blocked := kb.blocked_by(name):
            self.add(
                "E015",
                f"field '{name}' is in a dataset that is not available on your BRAIN account"
                f" ('{blocked}')",
                "use another dataset; if your access changed, edit the [data] part of"
                " private/brain.toml",
            )
            return
        if name in kb.rejected:
            self.add(
                "E014",
                f"BRAIN rejected field '{name}' ({kb.rejected[name]})",
                "use another field; this one is not available on the platform",
            )
            return
        if name.startswith(UNVERIFIED_PREFIXES) and name not in (kb.confirmed or ()):
            self.add(
                "W104",
                f"field '{name}' (raw_/nws_) is unverified on the platform",
                "confirm it exists live before relying on it",
            )
        if (
            name in CONSTANTS
            or name in kb.groups
            or name in self.assigned
            or kb.has_field(name)
            or name in (kb.confirmed or ())
            or name.startswith(UNVERIFIED_PREFIXES)
        ):
            return
        if name in kb.operators:
            self.add("E004", f"'{name}' is an operator, not a field", f"call it: {name}(...)")
            return
        if kb.is_empty:
            self.add(
                "W004",
                f"cannot verify field '{name}' (knowledge base is empty)",
                "add your field lists to private/knowledge/",
            )
        else:  # the notes list only part of the platform's fields, so this is no error
            self.add(
                "W004",
                f"field '{name}' is not in your notes",
                "it will be checked against the live field list; check the spelling",
            )

    def check_call(self, call: Call) -> None:
        kb = self.kb
        if call.name in kb.forbidden:
            self.add("E001", f"forbidden operator '{call.name}'", _as_fix(kb.forbidden[call.name]))
            return
        spec = kb.operators.get(call.name)
        if spec is None:
            self.add(
                "E009",
                f"unknown operator '{call.name}'",
                "use an operator from the approved list",
            )
            return
        if not spec.approved:
            self.add(
                "W106",
                f"operator '{call.name}' is not in the approved list (unverified)",
                "prefer an approved operator, or confirm it on the platform first",
            )
        n = len(call.args)
        if not spec.accepts(n):
            self.add(
                "E007",
                f"'{call.name}' takes {spec.arity_text()} positional argument(s), got {n}",
            )
        if spec.lookback is not None and spec.lookback < n:
            arg = call.args[spec.lookback]
            if not isinstance(arg, Num) or not arg.is_int or arg.value <= 0:
                self.add(
                    "E007",
                    f"'{call.name}' lookback (argument {spec.lookback + 1}) must be a positive"
                    " integer constant",
                    "use a whole number of days, e.g. 20",
                )
            elif int(arg.value) not in LOOKBACK_GRID:
                grid = ", ".join(str(g) for g in sorted(LOOKBACK_GRID))
                self.add(
                    "W105",
                    f"'{call.name}' lookback {int(arg.value)} is outside the guardrail grid",
                    f"prefer one of {grid}",
                )


def _as_fix(text: str) -> str:
    text = text.strip()
    return text[0].lower() + text[1:] if text else text


def _raw_anl(node: Node) -> str | None:
    """Return an anl_* field reachable from node without a rank/zscore/group_rank wrapper."""
    match node:
        case Var() if node.name.startswith(ANALYST_PREFIX):
            return node.name
        case Unary():
            return _raw_anl(node.operand)
        case Call() if node.name not in UNIT_SAFE_WRAPPERS:
            for arg in node.args:
                found = _raw_anl(arg)
                if found:
                    return found
    return None  # nested BinOps are checked at their own level


def _contains_call(node: Node, name: str) -> bool:
    if isinstance(node, Call) and node.name == name:
        return True
    return any(_contains_call(c, name) for c in children(node))


def _parse_error_issue(text: str, exc: LarkError) -> Issue:
    if isinstance(exc, UnexpectedEOF):
        return Issue("E008", "unexpected end of expression", "check for a missing ')' or operand")
    if isinstance(exc, UnexpectedCharacters | UnexpectedToken):
        col = getattr(exc, "column", "?")
        pos = getattr(exc, "pos_in_stream", None)
        snippet = text[pos : pos + 10] if isinstance(pos, int) and pos >= 0 else ""
        where = f" near '{snippet}'" if snippet else ""
        if isinstance(exc, UnexpectedToken) and exc.token.type == "$END":
            return Issue("E008", "unexpected end of expression", "check for a missing ')'")
        return Issue("E008", f"syntax error at column {col}{where}")
    return Issue("E008", f"syntax error: {exc}")


def sign_of(node: Node) -> str:
    """'+' when the value can never be negative, '-' when never positive, '?' otherwise.

    Conservative: only operators with a known sign behaviour count, fields and unknown
    operators are '?'. Centering steps (group_neutralize, zscore, x - c, ...) give '?'.
    """
    match node:
        case Num():
            return "+" if node.value >= 0 else "-"
        case Unary(op="-"):
            return {"+": "-", "-": "+"}.get(sign_of(node.operand), "?")
        case Unary(op="+"):
            return sign_of(node.operand)
        case Unary(op="!"):
            return "+"
        case Call() if node.name in NONNEG_OPS:
            return "+"
        case Call() if node.name in SIGN_PRESERVING_OPS and node.args:
            return sign_of(node.args[0])
        case Call() if node.name == "if_else" and len(node.args) == 3:
            return _same(sign_of(node.args[1]), sign_of(node.args[2]))
        case Ternary():
            return _same(sign_of(node.then), sign_of(node.otherwise))
        case BinOp() if node.op in COMPARISONS:
            return "+"  # 0/1
        case BinOp():
            left, right = sign_of(node.left), sign_of(node.right)
            if "?" in (left, right):
                return "?"
            if node.op == "+":
                return _same(left, right)
            if node.op in {"*", "/"}:
                return "+" if left == right else "-"
            if node.op == "-" and left != right:
                return left  # (+) - (-) >= 0, (-) - (+) <= 0
    return "?"


def is_price_over_fundamental(description: str | None) -> bool:
    """True for ratios with price (or enterprise value) on top, going by the description."""
    text = description or ""
    return bool(_PRICE_OVER_FUNDAMENTAL.search(text)) and not _ALREADY_FLIPPED.search(text)


def _groups_as_signal(node: Node, kb: KnowledgeBase) -> list[str]:
    """E016: group fields anywhere but after the first argument of a group operator."""
    if isinstance(node, Var):
        return [node.name] if node.name in kb.group_fields else []
    parts = list(node.args if isinstance(node, Call) else children(node))
    if isinstance(node, Call) and node.name.startswith("group_"):
        parts = parts[:1]
    return list(dict.fromkeys(x for c in parts for x in _groups_as_signal(c, kb)))


def _unconfirmed(node: Node, kb: KnowledgeBase) -> list[str]:
    """W113: fields not known to exist (knowledge/confirmed.py), once at least one is known.
    Fields with an error of their own are left out."""
    if not kb.confirmed:
        return []
    found: dict[str, None] = {}

    def walk(n: Node) -> None:
        if isinstance(n, Var):
            skip = n.name in CONSTANTS or n.name in kb.groups or n.name in kb.operators
            if not skip and n.name not in kb.confirmed and kb.can_offer(n.name):
                found[n.name] = None
        for c in n.args if isinstance(n, Call) else children(n):
            walk(c)

    walk(node)
    return list(found)


# W112: amounts that are losses for some companies.
_CAN_BE_NEGATIVE = re.compile(
    r"\b(?:income|earnings|ebit|ebitda|eps|profits?|cash flow|net loss)\b", re.IGNORECASE
)


def _unsafe_denominators(node: Node, kb: KnowledgeBase) -> list[str]:
    """Fields that can be negative and that something is divided by, unless inside abs() or
    another operator that is never negative."""

    def bare(n: Node) -> list[str]:
        if sign_of(n) != "?":
            return []
        if isinstance(n, Var):
            rec = kb.get_field(n.name)
            return [n.name] if rec and _CAN_BE_NEGATIVE.search(rec.description or "") else []
        return [x for c in (n.args if isinstance(n, Call) else children(n)) for x in bare(c)]

    found: list[str] = []
    if isinstance(node, BinOp) and node.op == "/":
        found += bare(node.right)
    elif isinstance(node, Call) and node.name == "divide" and len(node.args) >= 2:
        found += bare(node.args[1])
    for c in node.args if isinstance(node, Call) else children(node):
        found += _unsafe_denominators(c, kb)
    return list(dict.fromkeys(found))


def _directions(node: Node, sign: int = 1) -> list[tuple[str, int]]:
    """(identifier, +1 / -1) for each one the output certainly rises / falls with.

    Conservative: stops at operators, products and ratios whose direction is not certain.
    """
    match node:
        case Var():
            return [(node.name, sign)]
        case Unary(op="-"):
            return _directions(node.operand, -sign)
        case Unary(op="+"):
            return _directions(node.operand, sign)
        case Call() if node.name == "reverse" and node.args:
            return _directions(node.args[0], -sign)
        case Call() if node.name in MONOTONIC_OPS and node.args:
            return _directions(node.args[0], sign)
        case Call() if node.name == "if_else" and len(node.args) == 3:
            return _directions(node.args[1], sign) + _directions(node.args[2], sign)
        case BinOp(op="+"):
            return _directions(node.left, sign) + _directions(node.right, sign)
        case BinOp(op="-"):
            return _directions(node.left, sign) + _directions(node.right, -sign)
        case BinOp(op="*") | BinOp(op="/"):
            factor = {"+": 1, "-": -1}
            left, right = factor.get(sign_of(node.left)), factor.get(sign_of(node.right))
            out: list[tuple[str, int]] = []
            if right is not None:
                out += _directions(node.left, sign * right)
            if left is not None:
                out += _directions(node.right, sign * left * (1 if node.op == "*" else -1))
            return out
    return []


def is_price_level(name: str, description: str | None) -> bool:
    """True for a field that is a price in dollars (not a ratio, a return, a change, ...)."""
    text = description or ""
    return name in _PRICE_IDS or bool(_PRICE.search(text) and not _NOT_A_LEVEL.search(text))


def is_vector(description: str | None) -> bool:
    return bool(_VECTOR.search(description or ""))


def _price_level(node: Node, kb: KnowledgeBase) -> str | None:
    """The price field ``node`` is still a dollar level of, or None. Dividing by another price
    or a per-share amount, a change over time and any ranking all remove the level."""
    level = lambda n: _price_level(n, kb)
    if isinstance(node, Call) and node.name in _AS_BINOP and len(node.args) == 2:
        node = BinOp(_AS_BINOP[node.name], *node.args)
    match node:
        case Var():
            rec = kb.get_field(node.name)
            return node.name if is_price_level(node.name, rec and rec.description) else None
        case Unary():
            return level(node.operand)
        case Call() if node.name in LEVEL_OPS and node.args:
            return level(node.args[0])
        case Call() if node.name in {"if_else", "trade_when", "min", "max"}:
            picked = {"if_else": node.args[1:], "trade_when": node.args[1:2]}
            return next(filter(None, map(level, picked.get(node.name, node.args))), None)
        case BinOp(op="+"):
            return level(node.left) or level(node.right)
        case BinOp(op="-"):
            left, right = level(node.left), level(node.right)
            return None if left and right else left or right
        case BinOp(op="*"):
            if _is_constant(node.left):
                return level(node.right)
            return level(node.left) if _is_constant(node.right) else None
        case BinOp(op="/"):
            if _is_constant(node.left):
                return level(node.right)
            return None if _has_per_share(node.right, kb) else level(node.left)
    return None


def _is_constant(node: Node) -> bool:
    return isinstance(node, Num) or (isinstance(node, Unary) and _is_constant(node.operand))


def _has_per_share(node: Node, kb: KnowledgeBase) -> bool:
    """A price or a per-share amount is in there."""
    for name in _vars(node):
        rec = kb.get_field(name)
        text = (rec.description if rec else None) or ""
        if is_price_level(name, text) or _PER_SHARE.search(text) or _PER_SHARE_ID.search(name):
            return True
    return False


def _ranked_price_levels(node: Node, kb: KnowledgeBase) -> list[str]:
    """Price fields that are compared across stocks as plain dollar amounts."""
    if isinstance(node, Call) and node.name == "bucket":
        return []  # grouping stocks by price is fine
    found = []
    if isinstance(node, Call) and node.name in CROSS_SECTIONAL and node.args:
        name = _price_level(node.args[0], kb)
        found = [name] if name else []
    parts = node.args if isinstance(node, Call) else children(node)
    return found + [name for part in parts for name in _ranked_price_levels(part, kb)]


@dataclass(frozen=True)
class Unit:
    per_share: bool  # else an amount of the whole company
    field: str
    sure: bool


def _unit(node: Node, kb: KnowledgeBase) -> Unit | None:
    """Whether ``node`` is an amount per share or of the whole company; None when neither."""
    if isinstance(node, Call) and node.name in _AS_BINOP and len(node.args) == 2:
        node = BinOp(_AS_BINOP[node.name], *node.args)
    match node:
        case Var():
            return _field_unit(node.name, kb)
        case Unary():
            return _unit(node.operand, kb)
        case Call() if node.name in _KEEPS_UNIT and node.args:
            return _unit(node.args[0], kb)
        case BinOp(op="+") | BinOp(op="-"):
            left, right = _unit(node.left, kb), _unit(node.right, kb)
            if left and right and left.per_share != right.per_share:
                return None
            return left or right
        case BinOp(op="*") if _is_constant(node.left):
            return _unit(node.right, kb)
        case BinOp(op="*") | BinOp(op="/") if _is_constant(node.right):
            return _unit(node.left, kb)
    return None


def _field_unit(name: str, kb: KnowledgeBase) -> Unit | None:
    rec = kb.get_field(name)
    if rec is None:
        return None
    label, text = label_of(rec), rec.description or ""
    says_per_share = bool(_PER_SHARE.search(text) or _PER_SHARE_ID.search(name))
    if label in PER_SHARE:
        return Unit(True, name, True)
    if label in COMPANY_TOTALS or label == UNKNOWN:
        if _IS_RATIO.search(text):
            return None
        if says_per_share:
            return Unit(True, name, False)
        return Unit(False, name, True) if label in COMPANY_TOTALS else None
    return None


def unit_mixes(node: Node, kb: KnowledgeBase) -> list[tuple[Unit, Unit]]:
    """(per share, whole company) for every ratio or product of the two."""
    if isinstance(node, Call) and node.name in _OWN_PAST:
        return []
    parts = node.args if isinstance(node, Call) else children(node)
    if isinstance(node, Call) and node.name in _AS_BINOP and len(node.args) == 2:
        node = BinOp(_AS_BINOP[node.name], *node.args)
    found = [mix for part in parts for mix in unit_mixes(part, kb)]
    if isinstance(node, BinOp) and node.op in "*/":
        left, right = unit_mixes(node.left, kb), unit_mixes(node.right, kb)
        if node.op == "/" and left and left == right:
            return []  # compared with itself: the units cancel out
        a, b = _unit(node.left, kb), _unit(node.right, kb)
        if a and b and a.per_share != b.per_share:
            found.append((a, b) if a.per_share else (b, a))
    return found


def count_mixes(node: Node, kb: KnowledgeBase) -> list[tuple[str, str]]:
    """(count, amount) for every sum or difference of a count of estimates and an amount of money."""
    parts = node.args if isinstance(node, Call) else children(node)
    found = [mix for part in parts for mix in count_mixes(part, kb)]
    if isinstance(node, Call) and node.name in _AS_BINOP and len(node.args) == 2:
        node = BinOp(_AS_BINOP[node.name], *node.args)
    if isinstance(node, BinOp) and node.op in "+-":
        for one, other in ((node.left, node.right), (node.right, node.left)):
            count, amount = _count_field(one, kb), _unit(other, kb)
            if count and amount and amount.sure:
                found.append((count, amount.field))
    return found


def _count_field(node: Node, kb: KnowledgeBase) -> str | None:
    """The field when ``node`` is a count of estimates, smoothed or scaled by a number or not."""
    match node:
        case Var():
            rec = kb.get_field(node.name)
            return node.name if rec and label_of(rec) == ESTIMATE_COUNT else None
        case Unary():
            return _count_field(node.operand, kb)
        case Call() if node.name in _KEEPS_UNIT and node.args:
            return _count_field(node.args[0], kb)
        case BinOp(op="*") if _is_constant(node.left):
            return _count_field(node.right, kb)
        case BinOp(op="*") | BinOp(op="/") if _is_constant(node.right):
            return _count_field(node.left, kb)
    return None


def _bare_vectors(node: Node, kb: KnowledgeBase) -> list[str]:
    """Vector fields used without a vec_ operator directly around them."""
    if isinstance(node, Var):
        rec = kb.get_field(node.name)
        return [node.name] if rec and is_vector(rec.description) else []
    if isinstance(node, Call) and node.name.startswith("vec_"):
        return []
    parts = node.args if isinstance(node, Call) else children(node)
    return [name for part in parts for name in _bare_vectors(part, kb)]


def _same(a: str, b: str) -> str:
    return a if a == b else "?"


def _centered_shape(node: Node) -> bool:
    """Final form W101 accepts: a normalizer, group_neutralize(normalizer, g), normalizer - c."""
    if isinstance(node, Call) and node.name in NORMALIZERS:
        return True
    if isinstance(node, Call) and node.name == "group_neutralize" and node.args:
        inner = node.args[0]
        return isinstance(inner, Call) and inner.name in CENTERABLE
    return (
        isinstance(node, BinOp)
        and node.op == "-"
        and isinstance(node.left, Call)
        and node.left.name in CENTERABLE
        and isinstance(node.right, Num)
    )


def _unused_variables(program: Program) -> list[str]:
    """Assigned names that never feed the output (BRAIN rejects 'unused variables').

    When the code ends on an assignment (E010), that last assignment is taken as the output,
    the way BRAIN reports it.
    """
    stmts = program.statements
    deps: dict[str, set[str]] = {}
    order: list[str] = []
    for stmt in stmts:
        if isinstance(stmt, Assign):
            deps.setdefault(stmt.name, set()).update(_vars(stmt.value))
            if stmt.name not in order:
                order.append(stmt.name)
    if not order:
        return []
    last = stmts[-1]
    output = last.value if isinstance(last, Assign) else last
    used: set[str] = set()
    stack = _vars(output)
    while stack:
        name = stack.pop()
        if name in used:
            continue
        used.add(name)
        stack.extend(deps.get(name, ()))
    if isinstance(last, Assign):
        used.add(last.name)
    return [name for name in order if name not in used]


def _vars(node: Node) -> list[str]:
    if isinstance(node, Var):
        return [node.name]
    return [name for child in children(node) for name in _vars(child)]


def _check_statements(linter: _Linter, program: Program, kb: KnowledgeBase) -> None:
    """Variable-level checks: E006 bad names, E011 use before assignment."""
    stmts = program.statements
    all_assigned = {s.name for s in stmts if isinstance(s, Assign)}
    linter.assigned |= all_assigned
    defined: set[str] = set()
    for stmt in stmts:
        expr = stmt.value if isinstance(stmt, Assign) else stmt
        for name in _vars(expr):
            if name in all_assigned and name not in defined:
                linter.add(
                    "E011",
                    f"variable '{name}' is used before it is assigned",
                    "move its assignment above this line",
                )
        if isinstance(stmt, Assign):
            name = stmt.name
            if name in RESERVED:
                linter.add(
                    "E006",
                    f"'{name}' is a reserved word and cannot be a variable",
                    "rename it",
                )
            elif kb.has_field(name) or name in kb.operators or name in kb.groups:
                linter.add(
                    "E006",
                    f"variable '{name}' shadows a known field, operator or group name",
                    "rename it",
                )
            defined.add(name)


def lint(expression: str, kb: KnowledgeBase | None = None, *, strict: bool = False) -> LintResult:
    """Lint Fast Expression code.

    Multi-line code, ``#`` comments and ``name = expr;`` variables are accepted; every rule
    runs on the inlined single expression, so checks see through variables. With
    ``strict=True`` the project's single-line rule is enforced as error E003, otherwise
    multi-line code / variables only give warning W108.
    """
    kb = kb or KnowledgeBase.empty()
    result = LintResult(expression)
    if not expression or not expression.strip():
        result.errors.append(Issue("E008", "empty expression"))
        return result

    linter = _Linter(kb, result)
    try:
        program: Program = parse(expression)
    except LarkError as exc:
        result.errors.append(_parse_error_issue(expression, exc))
        return result

    stmts = program.statements
    has_vars = len(stmts) > 1 or any(isinstance(s, Assign) for s in stmts)
    multi_line = "\n" in expression.strip() or "#" in expression
    if has_vars or multi_line:
        if strict:
            linter.add(
                "E003",
                "multi-line code, comments or variables are not allowed in strict mode",
                "use the single-line form from 'research-agent inline'",
            )
        else:
            linter.add(
                "W108",
                "multi-line / variables - will be inlined before submission",
                "see the inlined form below",
            )

    _check_statements(linter, program, kb)
    unused = _unused_variables(program)
    if unused:
        names = ", ".join(f"'{n}'" for n in unused)
        linter.add(
            "E012",
            f"unused variable(s) {names}: BRAIN rejects code with variables that never reach"
            " the output",
            "use them in the final expression or delete them",
        )
    output, env = resolve(program)

    if output is None:
        linter.add(
            "E010",
            "no output expression: the last statement is an assignment (BRAIN reports it as"
            " unused variables)",
            "end with the expression to submit, e.g. group_neutralize(rank(my_variable), sector)",
        )
        for value in env.values():  # still check fields/operators in what was written
            linter.walk(value)
        return result

    linter.walk(output)
    side = sign_of(output)
    if side != "?":
        book = "long-only (Short Count 0)" if side == "+" else "short-only (Long Count 0)"
        linter.add(
            "E013",
            f"output is never {'negative' if side == '+' else 'positive'}: with Neutralization"
            f" None in the settings panel BRAIN runs it {book}, so the PnL is mostly market beta",
            "center it: wrap as group_neutralize(rank(x), subindustry) (or sector),"
            " or use rank(x) - 0.5",
        )
    for name, direction in _directions(output):
        rec = kb.get_field(name)
        if direction > 0 and rec is not None and is_price_over_fundamental(rec.description):
            linter.add(
                "W109",
                f"'{name}' is a price-over-fundamental ratio ({rec.description}): high means"
                " expensive, and it is ranked without a minus",
                f"to favour cheap stocks, flip it: rank(-{name})",
            )
    for name in _ranked_price_levels(output, kb):
        rec = kb.get_field(name)
        about = f" ({rec.description})" if rec and rec.description else ""
        linter.add(
            "W110",
            f"'{name}' is a price in dollars{about}, and it is ranked as it is: that sorts stocks"
            " by share price and says nothing about value or mood",
            f"use its change, e.g. ts_delta({name}, 20) / {name}, or a ratio to another price or"
            " a per-share amount",
        )
    for share, total in dict.fromkeys(unit_mixes(output, kb)):
        verb = "is" if share.sure and total.sure else "looks like"
        linter.add(
            "W114",
            f"'{share.field}' {verb} an amount per share and '{total.field}' an amount of the whole"
            " company: together they mostly sort companies by their number of shares",
            "divide an amount per share by the share price, and an amount of the whole company by"
            " its market value",
        )
    for count, amount in dict.fromkeys(count_mixes(output, kb)):
        linter.add(
            "W114",
            f"'{count}' is a number of estimates and '{amount}' an amount of money: their sum or"
            " difference means nothing",
            "use two amounts of the same kind, or use the number of estimates alone",
        )
    for name in _bare_vectors(output, kb):
        linter.add(
            "W111",
            f"'{name}' is a vector field (several values a day): BRAIN refuses it inside other"
            " operators",
            f"turn it into one value first: vec_avg({name}) or vec_sum({name})",
        )
    for name in _groups_as_signal(output, kb):
        linter.add(
            "E016",
            f"'{name}' only sorts stocks into groups, so it cannot be used as a signal",
            f"use it as the group, e.g. group_neutralize(rank(x), {name})",
        )
    if new := _unconfirmed(output, kb):
        linter.add(
            "W113",
            f"Not yet confirmed on BRAIN: {', '.join(new)}",
            "no alpha of yours has run with it so far: search for it on BRAIN's Data page before"
            " you use a run",
        )
    for name in _unsafe_denominators(output, kb):
        linter.add(
            "W112",
            f"divides by '{name}', which can be negative or close to zero: the ratio then flips"
            " its sign or explodes",
            "divide by something always above zero, such as market value or total assets, or turn"
            " the ratio over",
        )
    if not _centered_shape(output):
        linter.add(
            "W101",
            "final form is not rank/zscore/group_rank/scale or group_neutralize(rank(x), group)",
            "wrap the whole expression, e.g. group_neutralize(rank(...), subindustry)",
        )
    if not _contains_call(output, "group_neutralize"):
        linter.add(
            "W102",
            "no group_neutralize: neutralization must be embedded in the code",
            "e.g. group_neutralize(x, subindustry)",
        )

    result.inlined = to_source(output)
    result.had_variables = has_vars or multi_line
    result.ast_hash = hashlib.sha256(canonical(output).encode()).hexdigest()
    return result
