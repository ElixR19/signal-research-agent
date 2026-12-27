"""The next version of a promising signal, inside a research round.

Which change it gets follows from what is wrong with it, by fixed rules, and every version changes
exactly one thing. Nothing here looks at several variants and picks the best, turns a signal round
after its result, fills gaps in the data or changes a window to fit: each of those makes the past
look better and the future not. A line stops when its problem is gone and it kept its strength,
after three versions, or when it gets too weak.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lark.exceptions import LarkError

from research_agent.adapt import USABLE, Evidence, Score, form_scores
from research_agent.blends import KEPT_SHARE, widest
from research_agent.evaluate import evaluate
from research_agent.fixer import _build, _shape, _tilt, fields_of
from research_agent.forms import COMPARED, FORM_TEXT, in_form, measure
from research_agent.generate import run_once
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import Families, shape_of, used_up_yield
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.knowledge.labels import UNKNOWN, label_of
from research_agent.lint import LintResult, lint
from research_agent.lint.grammar import BinOp, Call, Node, Num, Unary, Var, parse
from research_agent.lint.inliner import resolve, substitute, to_source
from research_agent.lint.linter import is_vector
from research_agent.ranking import (
    PLACED_SMOOTH,
    SMOOTH_ENOUGH,
    SMOOTHERS,
    kinds_of,
    likely_turnover,
    too_fast,
    unplaced,
)
from research_agent.store import Store

MIN_SHARPE = 0.6
MAX_VERSIONS = 3
FAST = 0.40  # turnover from which it is smoothed more
MORE_COVERAGE = 0.10
# Words in a field name for the period it is about. Quarterly and annual figures of the same item
# are the same measure; the mean and the median of the forecasts are not a repair for each other.
PERIODS = (("quarterly", "annual"), ("qtr", "ann"), ("quarter", "year"), ("q", "a"))
THIN, TURNOVER, SUB, WEAK = "too few stocks", "turnover", "sub-universe", "Sharpe"


@dataclass
class FollowUp:
    parent: int
    lint: LintResult
    trigger: str  # what was wrong: THIN, TURNOVER, SUB or WEAK
    change: str  # sibling / smoothing / liquidity / form
    reason: str  # both in words, written before the run
    added: float  # Sharpe the parent adds to the submitted and ready alphas

    @property
    def note(self) -> str:
        return f"follow-up of #{self.parent}: {self.reason}"


# ---- the four changes ----------------------------------------------------------------------
def _same_but_period(one: str, other: str) -> bool:
    a, b = one.split("_"), other.split("_")
    if len(a) != len(b):
        return False
    apart = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    if len(apart) != 1:
        return False
    x, y = apart[0]
    if any({x, y} == set(p) for p in PERIODS):
        return True
    # a letter in front of a code, as in q1 and a1
    return {x[0], y[0]} == {"q", "a"} and x[1:] == y[1:] and bool(re.search(r"\d", x))


def sibling(name: str, kb: KnowledgeBase, coverage: float | None = None) -> str | None:
    """The same measure for another period, on clearly more stocks. ``coverage``: what to go by
    when the notes do not say how many stocks this field covers."""
    rec = kb.get_field(name)
    if rec is None or label_of(rec) == UNKNOWN:
        return None
    known = coverage if rec.coverage is None else rec.coverage
    if known is None:
        return None
    found = [
        r
        for r in kb.fields.values()
        if r.dataset == rec.dataset
        and r.coverage is not None
        and r.coverage >= known + MORE_COVERAGE - 1e-9
        and _same_but_period(name, r.id)
        and label_of(r) == label_of(rec)
        and is_vector(r.description) == is_vector(rec.description)
        and kb.can_offer(r.id)
    ]
    return max(found, key=lambda r: (r.coverage, r.id)).id if found else None


def _wider(core: Node, kb: KnowledgeBase, held: float) -> tuple[Node, str] | None:
    """``held``: the share of the stocks that this signal holds, for data of unknown coverage."""
    known = {f: kb.get_field(f) for f in fields_of(core, kb)}
    covered = {f: held if r.coverage is None else r.coverage for f, r in known.items() if r}
    if not covered:
        return None
    swap = {f: s for f in covered if (s := sibling(f, kb, held))}
    if min(covered, key=covered.get) not in swap:
        return None  # what holds it back has no such sibling
    words = ", ".join(f"{s} instead of {f}" for f, s in sorted(swap.items()))
    return substitute(core, {f: Var(s) for f, s in swap.items()}), words


def _slower(core: Node, kb: KnowledgeBase) -> tuple[Node, str] | None:
    """Twice the outermost smoothing window; of two averages, the short one. When there is none, a
    five-day one, or what this data needs."""

    def windows(node: Node) -> list[int]:
        if isinstance(node, Unary):
            return windows(node.operand)
        if isinstance(node, BinOp):
            return windows(node.left) + windows(node.right)
        if isinstance(node, Call) and node.name in SMOOTHERS and len(node.args) == 2:
            return [int(node.args[1].value)] if isinstance(node.args[1], Num) else []
        return []

    def double(node: Node, days: int) -> Node:
        if isinstance(node, Unary):
            return Unary(node.op, double(node.operand, days))
        if isinstance(node, BinOp):
            return BinOp(node.op, double(node.left, days), double(node.right, days))
        if windows(node) == [days]:
            return Call(node.name, (node.args[0], Num(2.0 * days)))
        return node

    if found := windows(core):
        days = min(found)
        return double(core, days), f"smoothing over {2 * days} days instead of {days}"
    days = max(5, unplaced(core, kinds_of(fields_of(core, kb), kb), 0))
    return Call("ts_decay_linear", (core, Num(float(days)))), f"smoothing over {days} days"


def _rebuilt(core: Node, used: set[str], forms: dict[str, Score], kb: KnowledgeBase):
    """The same measure in the forms this line has not used, the best record first. Data that
    changes every day keeps the smoothing it needs."""
    if (found := measure(core)) is None:
        return
    sign, x = found
    days = SMOOTH_ENOUGH | PLACED_SMOOTH
    need = max((days.get(k, 0) for k in kinds_of(fields_of(core, kb), kb)), default=0)
    for key in sorted(COMPARED, key=lambda k: (-forms[k].record, COMPARED.index(k))):
        if key not in used:
            new = in_form(key, sign, x)
            if likely_turnover(new, kb) == "fast":
                new = in_form(key, sign, Call("ts_mean", (x, Num(float(need)))))
            yield new, f"the same data, now {FORM_TEXT[key][1]}"


# ---- which signals -------------------------------------------------------------------------
def blocks(alpha_id: int, evidence: Evidence, store: Store, hurdles: Hurdles) -> list[str]:
    """What keeps this signal from being used, apart from its strength."""
    result = store.latest_result(alpha_id)
    out = [THIN] if evidence.signals[alpha_id].thin else []
    if (result.turnover or 0) > FAST:
        out.append(TURNOVER)
    if evaluate(result, hurdles).by_name("sub_universe_sharpe").status == "fail":
        out.append(SUB)
    return out


def stopped(line: int, evidence: Evidence, store: Store, hurdles: Hurdles) -> str | None:
    """Why this line gets no other version."""
    versions = [s for _, s in sorted(evidence.signals.items()) if s.line == line]
    last = versions[-1]
    if len(versions) >= MAX_VERSIONS or evidence.alphas[last.id].version >= MAX_VERSIONS:
        return f"it has {MAX_VERSIONS} versions"
    if last.sharpe < MIN_SHARPE:
        return f"its Sharpe is under {MIN_SHARPE}"
    if len(versions) > 1 and not blocks(last.id, evidence, store, hurdles):
        parent = evidence.signals.get(evidence.alphas[last.id].parent or 0, versions[-2])
        if last.sharpe >= KEPT_SHARE * parent.sharpe:
            return "it is ready to be used in blends"
    return None


def find_follow_ups(
    store: Store,
    kb: KnowledgeBase,
    hurdles: Hurdles,
    evidence: Evidence,
    n: int,
    used_up: Families | None = None,
) -> list[FollowUp]:
    """At most ``n``, each from another line: first those held back by one thing that a change can
    fix, then those that add the most to the submitted and ready alphas."""
    refused, forms = store.not_in_blends(), form_scores(evidence)
    tested = {
        shape_of(resolve(parse(store.get(i).code_inline))[0], kb): i for i in evidence.signals
    }
    once = run_once(store, kb, hurdles.one_tests)
    lines: dict[int, list[int]] = {}
    for i, s in sorted(evidence.signals.items()):
        lines.setdefault(s.line, []).append(i)
    found: list[tuple[tuple, FollowUp]] = []
    for line, ids in lines.items():
        last = evidence.signals[ids[-1]]
        added = last.added
        if added is None or added < USABLE:
            continue
        if last.copy_of is not None or (refused | once.keys()) & set(ids):
            continue
        if stopped(line, evidence, store, hurdles):
            continue
        core = evidence.alphas[last.id].core
        if used_up_yield(core, used_up or {}, kb):
            continue
        if not all(kb.can_offer(f) for f in fields_of(core, kb)):
            continue
        used = {evidence.signals[i].form for i in ids}
        wrong = blocks(last.id, evidence, store, hurdles)
        held = (evidence.alphas[last.id].stocks or 0) / max(widest(evidence.alphas), 1)
        made = _next_version(store, kb, hurdles, last, core, wrong, used, forms, tested, held)
        if made is not None:
            found.append(((len(wrong) != 1, -added, last.id), made))
    return [f for _, f in sorted(found, key=lambda x: x[0])][:n]


def _next_version(
    store, kb, hurdles, last, core, wrong, used, forms, tested, held
) -> FollowUp | None:
    node, _ = resolve(parse(store.get(last.id).code_inline))
    shape = _shape(node)

    def ready(new: Node, repeat_is_fine: bool = False) -> LintResult | None:
        try:
            lr = lint(to_source(_build(shape.with_core(new))), kb)
        except (LarkError, ValueError):
            return None
        if not lr.ok or {i.code for i in lr.warnings} & {"W107", "W110", "W114"}:
            return None
        built, _ = resolve(parse(lr.inlined))
        if store.find_by_hash(lr.ast_hash) or not repeat_is_fine and shape_of(built, kb) in tested:
            return None  # that would only be another window on something tested before
        return None if too_fast(built, kb) else lr

    def follow(made: tuple[Node, str] | None, change: str, why: str, **kw) -> FollowUp | None:
        lr = ready(made[0], **kw) if made else None
        if lr is None:
            return None
        return FollowUp(last.id, lr, trigger, change, f"{why} One change: {made[1]}.", last.added)

    trigger = wrong[0] if wrong else WEAK
    if trigger == THIN:
        return follow(
            _wider(core, kb, held), "sibling", "It holds too few stocks to be used in a blend."
        )
    result = store.latest_result(last.id)
    if trigger == TURNOVER:
        why = f"Turnover is {result.turnover:.0%}, over {FAST:.0%}."
        return follow(_slower(core, kb), "smoothing", why, repeat_is_fine=True)
    if trigger == SUB:
        fix = _tilt(shape, kb, "sub_universe_sharpe", None)
        made = (fix[0].core, "it leans towards the most traded stocks") if fix else None
        return follow(made, "liquidity", "It is weak among the largest stocks.")
    if last.sharpe >= hurdles.sharpe_min:
        return None  # nothing is wrong with it
    why = f"Nothing holds it back but its Sharpe of {last.sharpe:.2f}."
    options = (follow(made, "form", why) for made in _rebuilt(core, used, forms, kb))
    return next((f for f in options if f is not None), None)


def outcome(
    alpha_id: int,
    parent_id: int,
    trigger: str,
    evidence: Evidence,
    store: Store,
    hurdles: Hurdles,
) -> str:
    """What the new version showed, for the summary of the round."""
    new, old = evidence.signals.get(alpha_id), evidence.signals.get(parent_id)
    if new is None or old is None:
        return "It cannot be compared with the version before."
    kept = new.sharpe >= KEPT_SHARE * old.sharpe
    told = f"Sharpe {new.sharpe:.2f}, after {old.sharpe:.2f} in #{parent_id}."
    left = blocks(alpha_id, evidence, store, hurdles)
    if trigger in left:
        return f"{told} The problem is still there ({trigger})."
    if left:
        return f"{told} Now something else is wrong ({left[0]})."
    if kept:
        return f"{told} Blends use this version from now on, and the line stops here."
    return f"{told} The change cost too much, so blends keep using the version before."
