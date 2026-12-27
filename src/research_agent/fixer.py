"""Turn a diagnosis into v(n+1) candidates by rewriting the inlined expression.

Fix order
    Hard-limit failures first (turnover > 70%, then self-correlation), then the hurdle with
    the biggest relative miss.

Escalating repair ladder (per hurdle)
    smooth    ts_decay_linear(x, 5), or longer ts_* lookbacks when already decayed
              (turnover < 1%: shorter lookbacks instead; fitness: hump(x, 0.01) first,
              skipped when turnover is under 12.5%, where trading less cannot raise it)
    tilt      liquidity tilt: rank(x) * rank(adv20)  (the sub-universe fix starts here)
    blend     0.7 * rank(x) + 0.3 * rank(secondary signal)
    simplify  strip the layers earlier fixes added; signals and layers that the user or the
              generator wrote stay (see _strip_added)

    The rung to start from is how many times in a row the hurdle has failed in this lineage
    (1st failure -> smooth, 2nd -> tilt, ...). Later rungs are offered as alternatives.

Reverse
    When Sharpe is clearly negative (``reverse_sharpe``, default -0.5) the signal points the
    wrong way: the first candidate is the parent with its core negated, and the ladder's
    candidates are built on that reversed core.

Give up
    at v5 (``max_version``), when the same hurdle has failed 3 times in a row
    (``max_same_fail``), or when |Sharpe| is near zero (``drop_sharpe``, default 0.3).

    Reverse and the near-zero rule skip one-sided parents: a long-only book mostly measures
    the market, so its Sharpe says little about the signal.

Always
    group_neutralize(rank(x), sector) as the final form: decay and neutralization live in the
    code (settings panel Decay 0, Neutralization None), and the outer group_neutralize centers
    the ranks so the book has shorts (a bare rank() last is long-only, lint E013). Parents in
    the older rank(group_neutralize(x, sector)) form are read too and rewritten. Every
    candidate is linted, so forbidden operators (ts_min, ts_max, delta, decay_linear,
    ternary) never ship.

Transforms are applied to the *core* signal, i.e. the part under
``group_neutralize(rank(core), group)``. A monotone transform placed directly under the
rank would change nothing, because rank() only sees the ordering.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from research_agent.datasets import (
    FUNDAMENTAL_DATASETS,
    FUNDAMENTAL_PREFIXES,
    SECONDARY_DATASETS,
)
from research_agent.evaluate import HARD_LIMITS, Evaluation, HurdleResult, Hurdles
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.lint import lint
from research_agent.lint.grammar import BinOp, Call, Node, Num, Ternary, Unary, Var, children, parse
from research_agent.lint.inliner import resolve, to_source
from research_agent.lint.linter import sign_of

LADDER = (5, 10, 20, 60, 120, 250)
FINAL_OPS = frozenset({"rank", "group_rank", "zscore", "scale"})
REPAIR_WRAPPERS = frozenset({"ts_decay_linear", "hump", "signed_power"})
LIQUIDITY_FIELD = "adv20"
DEFAULT_SECONDARY = "ts_rank(volume / adv20, 20)"
BLEND_WEIGHTS = (0.7, 0.3)
# BRAIN: Fitness = Sharpe * sqrt(|returns| / max(turnover, 12.5%)), so trading less only helps
# above this turnover.
FITNESS_TURNOVER_FLOOR = 0.125

RUNGS = ("smooth", "tilt", "blend", "simplify")
LADDERS: dict[str, tuple[str, ...]] = {
    "turnover_max": RUNGS,
    # smoothing the same signal leaves it just as close to the other alpha
    "self_correlation": ("blend", "tilt", "simplify"),
    "sharpe": RUNGS,
    "fitness": RUNGS,
    "sub_universe_sharpe": ("tilt", "blend", "simplify"),
    "turnover_min": ("smooth", "blend", "simplify"),
}


@dataclass
class Candidate:
    label: str  # "v2"
    code: str  # single-line, copy-paste ready
    target: str  # hurdle it addresses
    change_note: str
    correlation_note: str
    rung: str = "structure"
    warnings: list[str] = field(default_factory=list)


@dataclass
class FixPlan:
    candidates: list[Candidate]
    refused: str | None = None
    notes: list[str] = field(default_factory=list)
    order: list[str] = field(default_factory=list)  # hurdles in fix order


# ---- structure helpers -----------------------------------------------------------------
@dataclass
class _Shape:
    outer: str | None  # rank / group_rank / zscore / scale / None
    outer_extra: tuple[Node, ...]  # e.g. the group of group_rank
    group: Node | None  # group of group_neutralize, if present
    core: Node

    def with_core(self, core: Node) -> _Shape:
        return _Shape(self.outer, self.outer_extra, self.group, core)


def _shape(node: Node) -> _Shape:
    if (  # centered form: group_neutralize(rank(core), group)
        isinstance(node, Call)
        and node.name == "group_neutralize"
        and len(node.args) == 2
        and isinstance(node.args[0], Call)
        and node.args[0].name in FINAL_OPS
        and node.args[0].args
    ):
        inner = node.args[0]
        return _Shape(inner.name, inner.args[1:], node.args[1], inner.args[0])
    outer, extra = None, ()  # older form: rank(group_neutralize(core, group))
    if isinstance(node, Call) and node.name in FINAL_OPS and node.args:
        outer, extra, node = node.name, node.args[1:], node.args[0]
    group = None
    if isinstance(node, Call) and node.name == "group_neutralize" and len(node.args) == 2:
        group, node = node.args[1], node.args[0]
    return _Shape(outer, extra, group, node)


def signal_of(code: str) -> tuple[Node | None, bool]:
    """(the signal without its final rank and group_neutralize, True for a long-short book)"""
    node, _ = resolve(parse(code))
    return (None, False) if node is None else (_shape(node).core, sign_of(node) == "?")


def _build(shape: _Shape) -> Node:
    group = shape.group or Var("sector")
    outer = shape.outer if shape.outer in {"rank", "group_rank"} else "rank"
    extra = shape.outer_extra if outer == shape.outer else ()
    if outer == "group_rank" and not extra:
        extra = (Var("industry"),)
    return Call("group_neutralize", (Call(outer, (shape.core, *extra)), group))


def _contains(node: Node, name: str) -> bool:
    if isinstance(node, Call) and node.name == name:
        return True
    if isinstance(node, Var) and node.name == name:
        return True
    return any(_contains(c, name) for c in children(node))


def fields_of(node: Node, kb: KnowledgeBase) -> set[str]:
    if isinstance(node, Var):
        name = node.name
        return set() if name in kb.groups or name in kb.operators else {name}
    out: set[str] = set()
    for c in node.args if isinstance(node, Call) else children(node):
        out |= fields_of(c, kb)
    return out


def _is_fundamental(name: str, kb: KnowledgeBase) -> bool:
    rec = kb.get_field(name)
    return name.startswith(FUNDAMENTAL_PREFIXES) or bool(
        rec and rec.dataset in FUNDAMENTAL_DATASETS
    )


def _step(value: int, up: bool) -> int:
    if up:
        return next((v for v in LADDER if v > value), value)
    return next((v for v in reversed(LADDER) if v < value), value)


def _shift_lookbacks(node: Node, kb: KnowledgeBase, up: bool) -> Node:
    match node:
        case Call():
            args = [_shift_lookbacks(a, kb, up) for a in node.args]
            spec = kb.operators.get(node.name)
            if spec and spec.lookback is not None and spec.lookback < len(args):
                arg = args[spec.lookback]
                if isinstance(arg, Num) and arg.is_int:
                    args[spec.lookback] = Num(float(_step(int(arg.value), up)))
            kwargs = tuple((k, _shift_lookbacks(v, kb, up)) for k, v in node.kwargs)
            return Call(node.name, tuple(args), kwargs)
        case BinOp():
            return BinOp(
                node.op, _shift_lookbacks(node.left, kb, up), _shift_lookbacks(node.right, kb, up)
            )
        case Unary():
            return Unary(node.op, _shift_lookbacks(node.operand, kb, up))
        case Ternary():
            return Ternary(*(_shift_lookbacks(c, kb, up) for c in children(node)))
    return node


def _rank(node: Node) -> Node:
    return Call("rank", (node,))


def unwrap_tilt(node: Node) -> Node | None:
    """rank(x) * rank(adv20) -> x"""
    if (
        isinstance(node, BinOp)
        and node.op == "*"
        and isinstance(node.left, Call)
        and node.left.name == "rank"
        and node.right == _rank(Var(LIQUIDITY_FIELD))
    ):
        return node.left.args[0]
    return None


def _unwrap_blend(node: Node) -> Node | None:
    """w1 * rank(x) + w2 * rank(y) -> x"""
    if (
        isinstance(node, BinOp)
        and node.op == "+"
        and isinstance(node.left, BinOp)
        and node.left.op == "*"
        and isinstance(node.left.left, Num)
        and isinstance(node.left.right, Call)
        and node.left.right.name == "rank"
        and isinstance(node.right, BinOp)
        and node.right.op == "*"
        and isinstance(node.right.left, Num)
    ):
        return node.left.right.args[0]
    return None


def _peel(node: Node) -> tuple[str, Node] | None:
    """Take off the outermost layer that looks like a repair: (kind, what is inside)."""
    while isinstance(node, Unary) and node.op == "-":  # a reversed signal keeps its layers
        node = node.operand
    if isinstance(node, Call) and node.name in REPAIR_WRAPPERS and node.args:
        return node.name, node.args[0]
    if (inner := unwrap_tilt(node)) is not None:
        return "tilt", inner
    if (inner := _unwrap_blend(node)) is not None:
        return "blend", inner
    return None


def _layers(node: Node) -> list[tuple[str, Node]]:
    out: list[tuple[str, Node]] = []
    while (peeled := _peel(node)) is not None:
        out.append(peeled)
        node = peeled[1]
    return out


def _strip_added(node: Node, origin: Node | None) -> Node:
    """Undo only the layers the fixer added on top of ``origin``, the last version written by
    the user or the generator. Layers ``origin`` already has (a decay, a second signal added
    on purpose) are part of the idea and stay. Without a known origin nothing is removed."""
    if origin is None:
        return node
    layers, own = _layers(node), [kind for kind, _ in _layers(origin)]
    added = len(layers) - len(own)
    if added <= 0 or [kind for kind, _ in layers[added:]] != own:
        return node
    return layers[added - 1][1]


def pick_secondary(core: Node, kb: KnowledgeBase, *, unrelated: bool = False) -> Node:
    """A secondary signal that shares no field with the core; ``unrelated``: no dataset either."""
    used = fields_of(core, kb)
    datasets = {kb.get_field(f).dataset for f in used if kb.get_field(f)} if unrelated else set()
    if used and all(_is_fundamental(f, kb) for f in used):
        # slow fundamental core: blend with a faster attention/volume signal
        candidates = [DEFAULT_SECONDARY]
    else:
        ranked = sorted(
            (
                rec
                for rec in kb.fields.values()
                if rec.dataset in SECONDARY_DATASETS
                and rec.dataset not in datasets
                and rec.id not in used
                and kb.can_offer(rec.id)
            ),
            key=lambda r: (
                not r.priority,
                SECONDARY_DATASETS.index(r.dataset),
                -(r.coverage or 0),
                r.id,
            ),
        )
        candidates = [f"ts_rank({rec.id}, 60)" for rec in ranked[:5]] + [DEFAULT_SECONDARY]
    for src in candidates:
        node, _ = resolve(parse(src))
        if node is not None and not (fields_of(node, kb) <= used and used):
            return node
    node, _ = resolve(parse(DEFAULT_SECONDARY))
    return node


# ---- rungs -----------------------------------------------------------------------------
Fix = tuple[_Shape, str, str]

# Notes on versions that the fixer wrote, "<rung> for <hurdle>: ..." (see fix_note).
NOTE_RUNGS = (*RUNGS, "reverse", "structure")
_FIX_NOTE = re.compile(rf"^(?:{'|'.join(NOTE_RUNGS)}) for \w+: ")


def fix_note(rung: str, target: str, change: str) -> str:
    return f"{rung} for {target}: {change}"


def written_by_fixer(change_note: str | None) -> bool:
    return bool(_FIX_NOTE.match(change_note or ""))


def _decay_or_lengthen(shape: _Shape, kb: KnowledgeBase) -> Fix | None:
    if _contains(shape.core, "ts_decay_linear"):
        core = _shift_lookbacks(shape.core, kb, up=True)
        if core == shape.core:
            return None
        return (
            shape.with_core(core),
            "already decayed, so raised every ts_* lookback one step on the grid",
            "longer windows react to slower information, changing the holding horizon",
        )
    return (
        shape.with_core(Call("ts_decay_linear", (shape.core, Num(5.0)))),
        "wrapped the core signal in ts_decay_linear(x, 5) to smooth daily flips",
        (
            "a 5-day linear decay shifts positions towards a weighted recent history, "
            "so the time profile of the PnL changes"
        ),
    )


def _smooth(shape: _Shape, kb: KnowledgeBase, target: str, secondary: Node | None) -> Fix | None:
    if target == "turnover_min":
        core = _shift_lookbacks(shape.core, kb, up=False)
        if core == shape.core:
            return None
        return (
            shape.with_core(core),
            "lowered every ts_* lookback one step on the grid",
            "shorter windows trade on fresher changes, a different horizon from the parent",
        )
    if target == "fitness" and not _contains(shape.core, "hump"):
        return (
            shape.with_core(Call("hump", (shape.core, Num(0.01)))),
            "wrapped the core signal in hump(x, 0.01) to skip small, costly trades",
            (
                "positions only move on meaningful signal changes, so the trading pattern and "
                "turnover-cost profile change"
            ),
        )
    return _decay_or_lengthen(shape, kb)


def _tilt(shape: _Shape, kb: KnowledgeBase, target: str, secondary: Node | None) -> Fix | None:
    if _contains(shape.core, LIQUIDITY_FIELD):
        return None
    core = BinOp("*", _rank(shape.core), _rank(Var(LIQUIDITY_FIELD)))
    return (
        shape.with_core(core),
        "liquidity tilt: rank(x) * rank(adv20) leans the book towards liquid names",
        (
            "weights move towards high-ADV stocks, so the cross-sectional bets differ from the "
            "parent; this is what lifts the sub-universe (top 1000) Sharpe"
        ),
    )


def _blend(shape: _Shape, kb: KnowledgeBase, target: str, secondary: Node | None) -> Fix | None:
    crowded = target == "self_correlation"
    if _unwrap_blend(shape.core) is not None and not crowded:
        return None
    sec = secondary or pick_secondary(shape.core, kb, unrelated=crowded)
    w1, w2 = BLEND_WEIGHTS
    core = BinOp(
        "+",
        BinOp("*", Num(w1), _rank(shape.core)),
        BinOp("*", Num(w2), _rank(sec)),
    )
    return (
        shape.with_core(core),
        f"blended {w1:g} * rank(x) + {w2:g} * rank({to_source(sec)})",
        (
            f"{w2:.0%} of the signal now comes from an independent input "
            f"({to_source(sec)}), so the return stream is no longer a copy of the parent"
        ),
    )


def _simplify(shape: _Shape, origin: Node | None) -> Fix | None:
    core = _strip_added(shape.core, origin)
    if core == shape.core:
        return None
    return (
        shape.with_core(core),
        "removed the repair layers added by earlier fixes: back to the original signals",
        "close to the original idea: check self-correlation against it before submitting",
    )


_RUNG_FIXES: dict[str, Callable[[_Shape, KnowledgeBase, str, Node | None], Fix | None]] = {
    "smooth": _smooth,
    "tilt": _tilt,
    "blend": _blend,
}


def _reverse(node: Node) -> Node:
    """The same signal with the opposite sign."""
    if isinstance(node, Unary) and node.op == "-":
        return node.operand
    return Unary("-", node)


# ---- planning --------------------------------------------------------------------------
def fix_order(evaluation: Evaluation) -> list[HurdleResult]:
    """Failed hurdles: hard limits first, then the biggest relative miss."""
    failed = evaluation.failed()
    hard = [h for name in HARD_LIMITS for h in failed if h.name == name]
    rest = sorted((h for h in failed if h.name not in HARD_LIMITS), key=lambda h: -h.relative_miss)
    return hard + rest


def fail_streaks(evaluations: Sequence[Evaluation]) -> dict[str, int]:
    """Consecutive failures per hurdle, counting back from the last evaluation (oldest first)."""
    streaks: dict[str, int] = {}
    for ev in evaluations:
        failed = {h.name for h in ev.failed()}
        streaks = {name: streaks.get(name, 0) + 1 for name in failed}
    return streaks


def propose_fixes(
    expression: str,
    evaluation: Evaluation,
    kb: KnowledgeBase,
    *,
    version: int = 1,
    hurdles: Hurdles | None = None,
    max_candidates: int = 3,
    streaks: dict[str, int] | None = None,
    unrelated: str | None = None,
    origin: str | None = None,
) -> FixPlan:
    """``unrelated``: a signal from other data, blended in when self-correlation failed.
    ``origin``: code of the last version in this lineage that the fixer did not write; the
    simplify rung goes back to it and never further."""
    hurdles = hurdles or Hurdles()
    ordered = fix_order(evaluation)
    order = [h.name for h in ordered]
    streaks = dict(streaks or {})
    for name in order:
        streaks[name] = max(streaks.get(name, 0), 1)

    if version >= hurdles.max_version:
        return FixPlan(
            [],
            refused=f"this lineage is already at v{version} (cap v{hurdles.max_version}): "
            "scrap this lineage and start from a fresh idea",
            order=order,
        )
    stuck = [n for n in order if streaks.get(n, 0) >= hurdles.max_same_fail]
    if stuck:
        return FixPlan(
            [],
            refused=f"{stuck[0]} has failed {streaks[stuck[0]]} times in a row "
            f"(limit {hurdles.max_same_fail}): give up on this lineage and start a fresh idea",
            order=order,
        )

    output, _ = resolve(parse(expression))
    if output is None:
        return FixPlan([], refused="no output expression to fix", order=order)
    base = _shape(output)
    one_sided = sign_of(output) != "?"
    notes: list[str] = []
    sharpe = None if one_sided else evaluation.by_name("sharpe").value
    if sharpe is not None and abs(sharpe) < hurdles.drop_sharpe:
        return FixPlan(
            [],
            refused=f"Sharpe {sharpe:.2f} is close to zero (under {hurdles.drop_sharpe:g} either "
            "way): the signal shows no edge, so drop this idea and start a fresh one",
            order=order,
        )
    reverse = sharpe is not None and sharpe <= hurdles.reverse_sharpe
    if reverse:
        base = base.with_core(_reverse(base.core))
        notes.append(
            f"Sharpe {sharpe:.2f} is clearly negative, so the signal points the wrong way. "
            f"Reversed, expect a Sharpe of about {-sharpe:+.2f}; every candidate below uses the "
            "reversed signal. Keep it only if the opposite direction makes economic sense"
        )
    if one_sided:
        notes.append(
            "parent was one-sided (never negative/positive, so long-only or short-only with "
            "Neutralization None): every candidate is centered as group_neutralize(rank(x), group)"
            ", so its results will differ a lot from the parent's"
        )
    if base.group is None:
        notes.append("added group_neutralize(x, sector): neutralization must be in the code")
    if base.outer not in {"rank", "group_rank"}:
        notes.append("final operator set to rank(...)")
    if "max_weight" in order:
        notes.append(
            "weight test failed: usually sparse coverage. Keep rank() last and prefer fields "
            "with high coverage (no automatic rewrite)"
        )

    targets = [n for n in order if n in LADDERS]
    turnover = evaluation.by_name("turnover_max").value
    slow = turnover is not None and turnover < FITNESS_TURNOVER_FLOOR
    if slow and "fitness" in targets:
        notes.append(
            f"turnover {turnover:.1%} is already under {FITNESS_TURNOVER_FLOOR:.1%}, where Fitness "
            "no longer rewards trading less: returns or Sharpe must rise instead"
        )
    other_node = resolve(parse(unrelated))[0] if unrelated else None

    if "turnover_min" in targets:
        fields = fields_of(base.core, kb)
        if fields and all(_is_fundamental(f, kb) for f in fields):
            notes.append(
                "signal uses only fundamental/analyst fields: the blend rung mixes in a faster "
                "volume signal; a full price-volume swap is never done automatically"
            )

    # (target, rung) pairs: escalations of the first target, then the others' current rung
    steps: list[tuple[str, str]] = []
    for i, target in enumerate(targets):
        ladder = LADDERS[target]
        if slow and target == "fitness":
            ladder = tuple(r for r in ladder if r != "smooth")
        start = min(streaks.get(target, 1) - 1, len(ladder) - 1)
        rungs = ladder[start:] if i == 0 else ladder[start : start + 1]
        steps.extend((target, rung) for rung in rungs)
    if reverse:
        steps.insert(0, ("sharpe", "reverse"))
    if not steps and (one_sided or base.group is None or base.outer not in {"rank", "group_rank"}):
        steps = [("structure", "structure")]

    origin_core = None
    if origin:
        origin_node, _ = resolve(parse(origin))
        origin_core = _shape(origin_node).core if origin_node is not None else None

    original = to_source(output)
    candidates: list[Candidate] = []
    seen: set[str] = {original}
    for target, rung in steps:
        if len(candidates) >= max_candidates:
            break
        if rung == "structure":
            fixed: Fix | None = (
                base,
                "added the missing structure: group_neutralize(rank(x), group)",
                "neutralizing by sector removes the sector bet, changing the exposures",
            )
        elif rung == "reverse":
            fixed = (
                base,
                f"reversed the signal inside rank(): was {sharpe:.2f}, expect {-sharpe:+.2f}",
                "every position flips, so correlation with other alphas changes sign too",
            )
        elif rung == "simplify":
            fixed = _simplify(base, origin_core)
        else:
            second = other_node if target == "self_correlation" else None
            fixed = _RUNG_FIXES[rung](base, kb, target, second)
        if fixed is None:
            continue
        shape, change, corr = fixed
        if reverse and rung != "reverse":
            change = f"reversed the signal, and {change}"
        code = to_source(_build(shape))
        if code in seen:
            continue
        check = lint(code, kb)
        if not check.ok or "W107" in check.codes():
            continue  # never ship a candidate that fails lint or double-decays
        seen.add(code)
        candidates.append(
            Candidate(
                label=f"v{version + 1}",
                code=code,
                target=target,
                change_note=change,
                correlation_note=corr,
                rung=rung,
                warnings=[f"{w.code}: {w.message}" for w in check.warnings],
            )
        )
    if len(candidates) > 1:  # alternatives for the same next version: v2a, v2b, v2c
        for letter, cand in zip("abcdefgh", candidates, strict=False):
            cand.label = f"v{version + 1}{letter}"
    return FixPlan(candidates, notes=notes, order=order)
