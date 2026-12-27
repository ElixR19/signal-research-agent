"""Which of a round's ideas are worth a simulation: plain rules, no model.

Gemini is asked for more ideas than are kept. Every idea that passes the checks gets points for
what makes a run likely to teach us something, and the best ones are saved. The rules and the
reasons are in plain words, so the page can show why an idea was kept or set aside.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field, replace

from research_agent.idea_checks import names_in
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.lint.grammar import BinOp, Call, Node, Num, Unary, Var, children
from research_agent.lint.inliner import substitute, to_source

# What a dataset is about, by name prefix: coarser than the field labels.
KINDS = (
    ("analyst", "analyst data"),
    ("fundamental", "company accounts"),
    ("news", "news"),
    ("socialmedia", "social media"),
    ("sentiment", "social media"),
    ("option", "options"),
    ("pv_links", "connected companies"),
    ("pv", "price and volume"),
    ("model_risk", "market risk"),
    ("model", "model scores"),
)
SCALERS = "price and volume"  # usually only what something is divided by
OTHER = "other data"
# operators that compare a value with the same company's own past
OWN_PAST = frozenset(
    {"ts_rank", "ts_zscore", "ts_delta", "ts_av_diff", "ts_scale", "ts_quantile", "ts_returns"}
)
SMOOTHERS = frozenset({"ts_mean", "ts_decay_linear", "ts_sum", "ts_median", "ts_decay_exp_window"})
FAST_KINDS = frozenset({"news", "social media", "connected companies", "price and volume"})
SLOW_KINDS = frozenset({"analyst data", "company accounts"})
EVENT_KINDS = frozenset({"news", "social media"})  # values come and go with events
SMOOTH_ENOUGH = {"news": 40, "social media": 20, "connected companies": 20, "price and volume": 20}
# The place of today's value among the company's own past ones. For data that moves every day it
# jumps about, so without smoothing it trades far too much.
PLACED = frozenset({"ts_rank", "ts_zscore", "ts_scale", "ts_quantile"})
PLACED_SMOOTH = {"options": 20}

GOOD_COVERAGE, LOW_COVERAGE = 0.7, 0.45
MAX_PER_FORM = 2  # kept ideas with the same form in one round
SAME_KIND = 2.0  # points lost for every idea already chosen on the same kind of data


def kind_of(dataset: str | None) -> str:
    name = (dataset or "").lower()
    return next((kind for prefix, kind in KINDS if name.startswith(prefix)), OTHER)


def kinds_of(fields: Iterable[str], kb: KnowledgeBase) -> set[str]:
    """The kinds of data behind these fields; price and volume only when there is nothing else."""
    found = {kind_of(kb.fields[f].dataset) for f in fields if f in kb.fields}
    return (found - {SCALERS}) or found


def signal_fields(fields: Iterable[str], kb: KnowledgeBase) -> frozenset[str]:
    """The fields without price and volume ones, which are mostly scalers."""
    return frozenset(
        f for f in fields if f in kb.fields and kind_of(kb.fields[f].dataset) != SCALERS
    )


def calls(node: Node) -> list[Call]:
    found = [node] if isinstance(node, Call) else []
    for c in node.args if isinstance(node, Call) else children(node):
        found += calls(c)
    return found


def against_own_past(node: Node) -> bool:
    return any(c.name in OWN_PAST for c in calls(node))


def _window(node: Node, names: Collection[str], kb: KnowledgeBase) -> int:
    """The longest lookback among these operators, 0 without one."""
    out = 0
    for c in calls(node):
        spec = kb.operators.get(c.name)
        if c.name in names and spec and spec.lookback is not None:
            arg = c.args[spec.lookback] if spec.lookback < len(c.args) else None
            out = max(out, int(arg.value) if isinstance(arg, Num) else 0)
    return out


def unplaced(node: Node, kinds: Collection[str], smooth: int) -> int:
    """The smoothing that a comparison with the own past needs for this data and does not have."""
    if not any(c.name in PLACED for c in calls(node)):
        return 0
    return max((n for k, n in PLACED_SMOOTH.items() if k in kinds and smooth < n), default=0)


def likely_turnover(node: Node, kb: KnowledgeBase) -> str:
    """Is it "fast", "slow" or "fine"? A guess from the kind of data and the smoothing. Reports and
    estimates change a few times a year, so on their own they hardly trade; news and social media
    change every day, so without smoothing they trade too much."""
    kinds = kinds_of(names_in(node), kb)
    smooth = _window(node, SMOOTHERS, kb)
    if any(smooth < SMOOTH_ENOUGH[k] for k in kinds & FAST_KINDS) or unplaced(node, kinds, smooth):
        return "fast"
    if kinds and kinds <= SLOW_KINDS and not against_own_past(node):
        return "slow"
    return "fine"


def too_fast(node: Node, kb: KnowledgeBase) -> str | None:
    """News and social media that are hardly smoothed are not worth a run: the holdings change
    with every event. The same goes for option data against its own past. None when the idea is fine, otherwise what it would need."""
    every = kinds_of(names_in(node), kb)
    kinds, smooth = every & EVENT_KINDS, _window(node, SMOOTHERS, kb)
    if days := unplaced(node, every, smooth):
        return (
            f"option data against its own past needs smoothing over at least {days} days, or it"
            " trades too much"
        )
    short = sorted(k for k in kinds if smooth < SMOOTH_ENOUGH[k])
    if not short:
        return None
    kind = max(short, key=SMOOTH_ENOUGH.get)
    return f"{kind} needs smoothing over at least {SMOOTH_ENOUGH[kind]} days, or it trades too much"


def form_of(node: Node) -> str:
    """The structure of a formula without its fields, groups, numbers and signs. Two ideas with
    the same form are the same recipe on different data."""

    def bare(n: Node) -> Node:
        if isinstance(n, Num):
            return Var("n")
        if isinstance(n, Unary) and n.op == "-":
            return bare(n.operand)
        if isinstance(n, Call):
            return replace(n, args=tuple(map(bare, n.args)), kwargs=())
        if isinstance(n, BinOp):
            return replace(n, left=bare(n.left), right=bare(n.right))
        return n

    return to_source(bare(substitute(node, {name: Var("x") for name in names_in(node)})))


@dataclass
class Score:
    points: float = 0.0
    good: list[str] = field(default_factory=list)
    bad: list[str] = field(default_factory=list)

    def add(self, points: float, why: str) -> None:
        self.points += points
        (self.good if points > 0 else self.bad).append(why)


@dataclass
class Context:
    """What the ideas of a round are compared with."""

    submitted_kinds: set[str] = field(default_factory=set)
    failed: list[tuple[frozenset[str], int]] = field(default_factory=list)  # fields, alpha


def score(node: Node, fields: Collection[str], kb: KnowledgeBase, ctx: Context) -> Score:
    out = Score()
    mine = signal_fields(fields, kb) or frozenset(fields)
    if mine and kb.confirmed and mine <= set(kb.confirmed):
        out.add(2, "its fields are confirmed on BRAIN")
    coverage = [kb.fields[f].coverage for f in mine if f in kb.fields]
    known = [c for c in coverage if c is not None]
    if known and len(known) == len(coverage) and min(known) >= GOOD_COVERAGE:
        out.add(1, "its data covers most stocks")
    elif known and min(known) < LOW_COVERAGE:
        out.add(-1, "its data covers fewer than half of the stocks")
    kinds = kinds_of(fields, kb)
    if kinds and not kinds & ctx.submitted_kinds:
        out.add(2, f"no submitted or ready alpha uses {' or '.join(sorted(kinds))}")
    near = next((a for names, a in ctx.failed if names and names <= mine), None)
    if near is not None:
        out.add(-2, f"it uses the same data as #{near}, which failed")
    speed = likely_turnover(node, kb)
    if speed == "slow":
        out.add(-2, "it would probably hardly trade")
    elif speed == "fast":
        out.add(-1, "it would probably trade a lot")
    else:
        out.add(1, "its turnover is probably fine")
    return out


@dataclass
class Candidate:
    index: int  # place in the reply
    score: Score
    kinds: set[str]
    datasets: set[str]
    form: str = ""  # form_of the formula


def pick(
    candidates: list[Candidate],
    n: int,
    per_dataset: int,
    on_full: Callable[[int, list[str]], None] = lambda _i, _d: None,
    first: int | None = None,
) -> list[int]:
    """The best ``n``, best first, spread over kinds of data, with at most ``per_dataset`` per
    dataset and ``MAX_PER_FORM`` of the same form. ``on_full`` hears about those left out for
    such a limit: the full datasets, or none when it is the form. ``first`` is chosen before all."""
    left, chosen = list(candidates), []
    kinds: Counter[str] = Counter()
    datasets: Counter[str] = Counter()
    forms: Counter[str] = Counter()
    while left and len(chosen) < n:
        for c in [c for c in left if any(datasets[d] >= per_dataset for d in c.datasets)]:
            left.remove(c)
            on_full(c.index, sorted(d for d in c.datasets if datasets[d] >= per_dataset))
        for c in [c for c in left if c.form and forms[c.form] >= MAX_PER_FORM]:
            left.remove(c)
            on_full(c.index, [])
        if not left:
            break
        best = max(
            left,
            key=lambda c: (
                c.index == first,
                c.score.points - SAME_KIND * max((kinds[k] for k in c.kinds), default=0),
                -c.index,
            ),
        )
        left.remove(best)
        chosen.append(best.index)
        kinds.update(best.kinds)
        datasets.update(best.datasets)
        forms[best.form] += 1
    return chosen
