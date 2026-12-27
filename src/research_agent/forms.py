"""The six forms a signal can have, and how to tell them apart in a formula.

Every slot of a round names one, with fixed windows. They are examples of a kind of comparison, not
settings to tune: trying several windows on the same data would only fit the past.
"""

from __future__ import annotations

from collections.abc import Iterator

from research_agent.datasets import LEVEL_ONLY, TONE_DATA
from research_agent.idea_checks import names_in
from research_agent.lint.grammar import BinOp, Call, Node, Num, Unary, children
from research_agent.ranking import PLACED, SMOOTHERS, calls

# key: (its formula with a hint for the prompt, its name on the page). In the order of the slots.
FORM_TEXT = {
    "change": ("ts_decay_linear(ts_delta(x / y, 63), 20)  (a change)", "a change"),
    "level": (
        "ts_decay_linear(x / y, 20)  (a level against the peers)",
        "a level against its peers",
    ),
    "own_past": ("ts_rank(x / y, 250)  (against its own past)", "against its own past"),
    "short_long": (
        "ts_mean(x / y, 20) - ts_mean(x / y, 120)  (a short average against a long one)",
        "a short average against a long one",
    ),
    "difference": (
        "ts_mean((x - z) / y, 60)  (the difference of two related fields)",
        "the difference of two fields",
    ),
    "steady": ("-ts_std_dev(x / y, 120)  (how steady it is)", "how steady it is"),
}
FORMS = tuple(text for text, _ in FORM_TEXT.values())
MOVING = frozenset({"change", "short_long"})  # high means rising, not high
COMPARED = ("change", "level", "own_past", "short_long")


def _differences(node: Node) -> Iterator[BinOp]:
    if isinstance(node, BinOp) and node.op == "-":
        yield node
    for c in node.args if isinstance(node, Call) else children(node):
        yield from _differences(c)


def form_name(node: Node) -> str:
    """Which of the six this signal is closest to."""
    used = {c.name for c in calls(node)}
    if "ts_std_dev" in used:
        return "steady"
    if "ts_av_diff" in used:
        return "short_long"
    apart = False
    for d in _differences(node):
        if isinstance(d.left, Num) or isinstance(d.right, Num):
            continue
        one, other = names_in(d.left), names_in(d.right)
        smooth = [{c.name for c in calls(side)} & SMOOTHERS for side in (d.left, d.right)]
        if one == other and any(smooth):
            return "short_long"
        apart = apart or one != other
    if "ts_delta" in used:
        return "change"
    if used & PLACED:
        return "own_past"
    return "difference" if apart else "level"


def forms_for(dataset: str) -> tuple[str, ...]:
    """The forms that a slot on this data may ask for."""
    if dataset in LEVEL_ONLY:
        return ("level",)
    return COMPARED if dataset in TONE_DATA else tuple(FORM_TEXT)


def _sign(node: Node) -> tuple[int, Node]:
    sign = 1
    while isinstance(node, Unary) and node.op == "-":
        sign, node = -sign, node.operand
    return sign, node


def measure(core: Node) -> tuple[int, Node] | None:
    """(+1 or -1, x / y): what a signal looks at, without its smoothing and its comparison over
    time. None when that would change its meaning, as for how steady something is."""
    sign, node = _sign(core)
    if isinstance(node, Call) and node.name == "ts_std_dev":
        return None
    if isinstance(node, Call) and (node.name.startswith("ts_") or node.name == "hump"):
        if node.name == "ts_backfill" or len(node.args) > 2:
            return sign, node  # part of the data itself, or something with two inputs
        inner = measure(node.args[0])
        return inner and (sign * inner[0], inner[1])
    if isinstance(node, BinOp) and node.op == "-":
        one, other = measure(node.left), measure(node.right)
        if one and other and one == other and one[1] != node.left:
            return sign * one[0], one[1]
    if "ts_std_dev" in {c.name for c in calls(node)}:
        return None
    return sign, node


def in_form(key: str, sign: int, x: Node) -> Node:
    """The same measure in another form, with that form's fixed windows."""

    def over(name: str, node: Node, days: int) -> Node:
        return Call(name, (node, Num(float(days))))

    out = {
        "change": lambda: over("ts_decay_linear", over("ts_delta", x, 63), 20),
        "level": lambda: over("ts_decay_linear", x, 20),
        "own_past": lambda: over("ts_rank", x, 250),
        "short_long": lambda: BinOp("-", over("ts_mean", x, 20), over("ts_mean", x, 120)),
    }[key]()
    return out if sign > 0 else Unary("-", out)
