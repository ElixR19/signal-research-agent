"""Which tested signals go well together: estimates blends of two or three signals from the
saved daily profits (profit.py). Plain arithmetic, no model and no network.

The estimate treats a blend as holding its parts' positions side by side, by weight. BRAIN
ranks the mix again, so real numbers differ; ``self_check`` measures by how much on blends that
were really run, and ``Discounts`` takes the usual miss off again. Only a few fixed weights are tried,
to limit fitting to the past. Correlation is known against the user's own alphas; against those of
others it is a guess from the lists BRAIN gave with earlier results (outside.py).
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass, field, replace

from lark.exceptions import LarkError

from research_agent.datasets import PRICE_VOLUME_DATASETS
from research_agent.evaluate import NEAR_MISS_TOLERANCE, HurdleResult, evaluate
from research_agent.fixer import FINAL_OPS, _shape, fields_of, unwrap_tilt
from research_agent.generate import (
    HALF_WORKING_SHARPE,
    is_blend,
    run_once,
)
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import Families, used_up_yield
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.lint import LintResult, lint
from research_agent.lint.grammar import BinOp, Call, Node, Num, Unary, Var, children, parse
from research_agent.lint.inliner import resolve, substitute, to_source
from research_agent.lint.linter import is_vector, sign_of
from research_agent.outside import Outside, outside_lists
from research_agent.profit import (
    MIN_DAYS,
    TRADING_DAYS,
    ProfitCache,
    daily_profits,
    own_runs,
)
from research_agent.ranking import EVENT_KINDS, calls, kind_of
from research_agent.store import Store

PAIR_WEIGHTS = ((0.3, 0.7), (0.4, 0.6), (0.5, 0.5), (0.6, 0.4), (0.7, 0.3))
TRIPLE_WEIGHTS = ((0.4, 0.3, 0.3), (0.3, 0.4, 0.3), (0.3, 0.3, 0.4))
# A repair may add a fourth part: the heaviest keeps its place, the others and the new one share the
# rest. One set of weights, so there is nothing to fit.
FOURTH_WEIGHTS = (0.4, 0.2, 0.2, 0.2)
# What a fourth part may count for in its own check: signals picked on some years keep only part of
# their Sharpe in the others.
FOURTH_WORTH = 0.5
MAX_PARTS = 16  # strongest signals considered
MAX_PART_CORRELATION = 0.5  # parts closer than this are the same bet twice
RECENT_YEARS = 2
SHOW = 5
MIN_CHECKS = 2
RECENT_CHECKS = 3
LARGE_SHARPE_ERROR = 0.30  # typical error from which the order of blends means nothing
CORRELATION_MARGIN = 0.05  # estimates this close to the limit count as over it, own or others'
SAME_SIGNAL = 0.95  # signals this close, either way round, count as one
FINE_PAIRS, FINE_STEP = 3, 0.05  # the best pairs are also tried 5% either side
ROOM = 0.10  # room on every hurdle that is enough; more does not move a blend up the list
MAX_RISK_SHARE = 0.60
FILL_DAYS = 120  # how long an old value may stand in for a missing one: about two quarters
# What to take off an estimated Sharpe, in Sharpe points. The best of many combinations always
# looks a little too good; the other two hold until the log has such a blend of its own.
MIN_DISCOUNT = 0.10
MOVED_DISCOUNT = 0.15  # a part was tested within another group than the blend uses
REVERSED_DISCOUNT = 0.50  # a part was turned round after its result was seen
TILTED_DISCOUNT = 0.40  # a part leans towards the most traded stocks
VERSION_DISCOUNT = 0.05  # for every other version of a part that was tried
KEPT_SHARE = 0.85  # of its Sharpe, that a new version of a signal has to keep to replace it


# ---- reading expressions -------------------------------------------------------------------
def _weighted(term: Node) -> tuple[float, Node] | None:
    """w * rank(x) or rank(x) -> (w, x)"""
    weight = 1.0
    if isinstance(term, BinOp) and term.op == "*" and isinstance(term.left, Num):
        weight, term = float(term.left.value), term.right
    if isinstance(term, Call) and term.name == "rank" and len(term.args) == 1:
        return weight, term.args[0]
    return None


def components(core: Node) -> list[tuple[float, Node]]:
    """The direct parts of ``w1 * rank(a) + w2 * rank(b)``; [] when it is something else."""

    def terms(node: Node) -> list[Node]:
        if isinstance(node, BinOp) and node.op == "+":
            return [*terms(node.left), *terms(node.right)]
        return [node]

    found = [_weighted(t) for t in terms(core)]
    return found if len(found) >= 2 and all(found) else []


def leaves(core: Node) -> list[Node]:
    parts = components(core)
    return [leaf for _, part in parts for leaf in leaves(part)] if parts else [core]


def signature(core: Node) -> tuple[str, ...]:
    """The same for one signal with other lookbacks or the opposite sign."""
    return tuple(sorted(re.findall(r"[A-Za-z_]\w*", to_source(core))))


def negate(core: Node) -> Node:
    return core.operand if isinstance(core, Unary) and core.op == "-" else Unary("-", core)


def is_single(code: str) -> bool:
    """Is this expression one signal, not a blend?"""
    try:
        node, _ = resolve(parse(code))
    except (LarkError, ValueError):
        return False
    return node is not None and not is_blend(_shape(node).core)


@dataclass
class Tested:
    """An alpha of the log with a result and, when it was downloaded, its daily profit."""

    id: int
    core: Node
    group: str
    sharpe: float
    fitness: float | None
    turnover: float | None
    returns: float | None
    sub_universe: float | None
    single: bool
    usable: bool  # group_neutralize(rank(x), group), long-short
    stocks: int | None = None  # held on average, long and short
    line: int = 0  # the number of its first version
    version: int = 1
    parent: int | None = None


def widest(alphas: dict[int, Tested]) -> int:
    """The most stocks that any single signal holds."""
    return max((a.stocks or 0 for a in alphas.values() if a.single and a.usable), default=0)


def is_thin(a: Tested, min_coverage: float, most: int) -> bool:
    return a.stocks is not None and a.stocks < min_coverage * most


def chosen_versions(singles: Collection[Tested], min_coverage: float, most: int) -> dict[int, int]:
    """{line: the one version of it that counts}: the latest that holds enough stocks and kept
    its strength. Not the best-looking one: that would reward trying many."""
    out: dict[int, Tested] = {}
    for a in sorted(singles, key=lambda a: a.id):
        now = out.get(a.line)
        if now is None or (
            not is_thin(a, min_coverage, most)
            and (is_thin(now, min_coverage, most) or a.sharpe >= KEPT_SHARE * now.sharpe)
        ):
            out[a.line] = a
    return {line: a.id for line, a in out.items()}


def logged_alphas(store: Store) -> dict[int, Tested]:
    out: dict[int, Tested] = {}
    counts = stock_counts(store)
    for alpha in store.alphas():
        result = store.latest_result(alpha.id)
        if result is None or result.sharpe is None:
            continue
        try:
            node, _ = resolve(parse(alpha.code_inline))
        except (LarkError, ValueError):
            continue
        if node is None:
            continue
        shape = _shape(node)
        out[alpha.id] = Tested(
            id=alpha.id,
            core=shape.core,
            group=to_source(shape.group) if shape.group else "subindustry",
            sharpe=result.sharpe,
            fitness=result.fitness,
            turnover=result.turnover,
            returns=result.returns,
            sub_universe=result.sub_universe_sharpe,
            single=not is_blend(shape.core),
            usable=shape.group is not None and shape.outer in FINAL_OPS and sign_of(node) == "?",
            stocks=counts.get(alpha.id),
            line=alpha.lineage_id or alpha.id,
            version=alpha.version,
            parent=alpha.parent_id,
        )
    return out


def stock_counts(store: Store) -> dict[int, int]:
    """{alpha number: long + short stocks held on average}, where BRAIN's reply gave them."""
    out = {}
    for row in store.results():
        if (row.raw_text or "").startswith('{"source":"BRAIN API"'):
            stats = json.loads(row.raw_text).get("is")
            held = [stats.get(k) for k in ("longCount", "shortCount")] if stats else [None]
            if all(isinstance(n, int | float) for n in held):
                out[row.alpha_id] = int(sum(held))
    return out


# ---- statistics ----------------------------------------------------------------------------
class Stats:
    """Means and covariances of daily profits over the days every alpha has, whole and by
    year: a blend then costs a few multiplications instead of a pass over every day."""

    def __init__(self, profits: dict[int, dict[str, float]]) -> None:
        most = max((len(p) for p in profits.values()), default=0)
        self.short = sorted(a for a, p in profits.items() if len(p) < 0.9 * most)
        self.ids = [a for a in profits if a not in self.short]
        self.index = {a: i for i, a in enumerate(self.ids)}
        days = set.intersection(*(set(profits[a]) for a in self.ids)) if self.ids else set()
        self.days = sorted(days)
        self.enough = len(self.days) >= MIN_DAYS
        by_year: dict[str, list[str]] = {}
        for d in self.days:
            by_year.setdefault(d[:4], []).append(d)
        self.years = [y for y, ds in by_year.items() if len(ds) >= 60]
        recent = [d for y in self.years[-RECENT_YEARS:] for d in by_year[y]]
        spans = {"all": self.days, "recent": recent, **{y: by_year[y] for y in self.years}}
        self.moments = {k: self._moments(profits, ds) for k, ds in spans.items() if ds}

    def _moments(self, profits, days) -> tuple[list[float], list[list[float]]]:
        n, series = len(days), []
        means = []
        for a in self.ids:
            values = [profits[a][d] for d in days]
            mean = sum(values) / n
            means.append(mean)
            series.append([v - mean for v in values])
        size = len(series)
        cov = [[0.0] * size for _ in range(size)]
        for i in range(size):
            for j in range(i, size):
                c = math.sumprod(series[i], series[j]) / max(n - 1, 1)
                cov[i][j] = cov[j][i] = c
        return means, cov

    def sharpe(
        self, w: dict[int, float], span: str = "all", worth: dict[int, float] | None = None
    ) -> float | None:
        """``worth``: the share of its profit that a part is taken to earn, 1 if not given. Its
        risk stays."""
        means, cov = self.moments[span]
        ix = [(self.index[a], x) for a, x in w.items()]
        var = sum(x * y * cov[i][j] for i, x in ix for j, y in ix)
        if var <= 0:
            return None
        mean = sum(x * (worth or {}).get(a, 1.0) * means[self.index[a]] for a, x in w.items())
        return mean / math.sqrt(var) * math.sqrt(TRADING_DAYS)

    def correlation(self, a: dict[int, float], b: dict[int, float]) -> float:
        _, cov = self.moments["all"]

        def c(u, v):
            return sum(
                x * y * cov[self.index[i]][self.index[j]]
                for i, x in u.items()
                for j, y in v.items()
            )

        size = math.sqrt(max(c(a, a), 0) * max(c(b, b), 0))
        return c(a, b) / size if size else 0.0

    def risk(self, w: dict[int, float]) -> float:
        """Standard deviation of the daily profit."""
        _, cov = self.moments["all"]
        ix = [(self.index[a], x) for a, x in w.items()]
        return math.sqrt(max(sum(x * y * cov[i][j] for i, x in ix for j, y in ix), 0))

    def risk_shares(self, w: dict[int, float]) -> dict[int, float]:
        """How much of the blend's risk each part brings; adds up to 1."""
        _, cov = self.moments["all"]
        total = self.risk(w) ** 2
        return {
            a: x * sum(y * cov[self.index[a]][self.index[b]] for b, y in w.items()) / total
            for a, x in w.items()
        }


def _fitness(sharpe: float | None, returns: float | None, turnover: float | None) -> float | None:
    if None in (sharpe, returns, turnover):
        return None
    return sharpe * math.sqrt(abs(returns) / max(turnover, 0.125))


@dataclass
class Estimate:
    sharpe: float
    recent: float | None  # Sharpe of the last two years
    yearly: dict[str, float | None]
    turnover: float | None
    returns: float | None
    fitness: float | None
    # a rough guide only: the parts' own numbers by weight and risk, as if the parts were as
    # independent among the liquid stocks as they are among all of them
    sub_universe: float | None = None
    # after the usual miss is taken off (Discounts); what the hurdles are held against
    discount: float = 0.0
    expected: float | None = None
    expected_fitness: float | None = None
    sub_discount: float = 0.0
    expected_sub_universe: float | None = None

    def less(self, discount: float, sub_discount: float = 0.0) -> Estimate:
        """The same estimate with the discounts taken off. Fitness falls faster than Sharpe,
        because returns fall with it."""
        expected = self.sharpe - discount
        share = max(expected, 0) / self.sharpe if self.sharpe > 0 else 1.0
        fitness = None if self.fitness is None else self.fitness * share**1.5
        sub = None if self.sub_universe is None else self.sub_universe - sub_discount
        return replace(
            self,
            discount=discount,
            expected=expected,
            expected_fitness=fitness,
            sub_discount=sub_discount,
            expected_sub_universe=sub,
        )


def estimate(
    w: dict[int, float],
    alphas: dict[int, Tested],
    stats: Stats,
    worth: dict[int, float] | None = None,
) -> Estimate | None:
    """``w``: weight per alpha, negative for a reversed signal. ``worth``: see Stats.sharpe."""
    share = dict.fromkeys(w, 1.0) | (worth or {})
    sharpe = stats.sharpe(w, worth=share)
    if sharpe is None:
        return None
    # the parts partly cancel out, and BRAIN scales the book back up
    size = sum(abs(x) for x in w.values())
    shrink = sum(
        x * y * stats.correlation({i: 1.0}, {j: 1.0}) for i, x in w.items() for j, y in w.items()
    )
    known = all(alphas[i].returns is not None for i in w)
    returns = None
    if known and shrink > 0:
        returns = sum(x * share[i] * alphas[i].returns for i, x in w.items())
        returns /= max(math.sqrt(shrink), size / math.sqrt(len(w)))
    turnovers = [alphas[i].turnover for i in w]
    # pessimistic on purpose: the fastest signal sets the pace, even at a small weight
    turnover = max(turnovers) if None not in turnovers else None
    subs = {i: alphas[i].sub_universe for i in w}
    sub_universe = None
    if None not in subs.values():
        sub_universe = sum(x * share[i] * stats.risk({i: 1.0}) * subs[i] for i, x in w.items())
        sub_universe /= stats.risk(w)
    return Estimate(
        sharpe=sharpe,
        recent=stats.sharpe(w, "recent", share),
        yearly={y: stats.sharpe(w, y, share) for y in stats.years},
        turnover=turnover,
        returns=returns,
        fitness=_fitness(sharpe, returns, turnover),
        sub_universe=sub_universe,
    )


def is_tilted(node: Node) -> bool:
    """Somewhere in it a signal is made to lean towards the most traded stocks."""
    parts = node.args if isinstance(node, Call) else children(node)
    return unwrap_tilt(node) is not None or any(is_tilted(p) for p in parts)


# ---- self-check ----------------------------------------------------------------------------
@dataclass
class Discounts:
    """How much lower than its estimate a blend tends to come out, from the blends that were
    really run: for any blend, and on top of that for the things the estimate cannot see."""

    base: float = MIN_DISCOUNT
    moved: float = MOVED_DISCOUNT
    reversed: float = REVERSED_DISCOUNT
    tilted: float = TILTED_DISCOUNT
    sub_universe: float = 0.0  # taken off the estimated sub-universe Sharpe
    seen: dict[str, int] = field(default_factory=dict)  # how many real blends each is based on

    @classmethod
    def fit(
        cls, blends: list[dict], sub_floor: float = 0.0, tilt_floor: float = TILTED_DISCOUNT
    ) -> Discounts:
        """``sub_floor``: the least to take off the sub-universe Sharpe, ``tilt_floor``: the least
        extra for a tilted part (both in hurdles.toml)."""
        out = cls(sub_universe=sub_floor, tilted=tilt_floor)
        subs = [
            b["sub_universe"] - b["real_sub_universe"]
            for b in blends
            if None not in (b.get("sub_universe"), b.get("real_sub_universe"))
        ]
        if len(subs) >= MIN_CHECKS:
            out.sub_universe = max(sum(subs) / len(subs), sub_floor)

        def mean_miss(rows: list[dict], less: Callable[[dict], float]) -> float | None:
            misses = [b["sharpe"] - b["real_sharpe"] - less(b) for b in rows]
            return sum(misses) / len(misses) if misses else None

        # the tilted ones are kept apart, or they would raise the discount of all the others
        tilted = [b for b in blends if b.get("tilted")]
        level = [b for b in blends if not b.get("tilted")]
        plain = [b for b in level if not b["moved"] and not b["reversed"]]
        moved = [b for b in level if b["moved"] and not b["reversed"]]
        turned = [b for b in level if b["reversed"]]
        if (miss := mean_miss(plain, lambda _b: 0.0)) is not None:
            out.base = max(miss, MIN_DISCOUNT)
        if (miss := mean_miss(moved, lambda _b: out.base)) is not None:
            out.moved = max(miss, 0.0)
        if (miss := mean_miss(turned, lambda b: out.of(b["moved"], False))) is not None:
            out.reversed = max(miss, 0.0)
        if (miss := mean_miss(tilted, lambda b: out.of(b["moved"], b["reversed"]))) is not None:
            out.tilted = max(miss, tilt_floor)
        out.seen = {"plain": len(plain), "moved": len(moved), "reversed": len(turned)}
        out.seen["tilted"] = len(tilted)
        out.seen["sub_universe"] = len(subs)
        return out

    def of(self, moved: bool, turned: bool, tilted: bool = False) -> float:
        extra = self.moved * moved + self.reversed * turned + self.tilted * tilted
        return self.base + extra


@dataclass
class SelfCheck:
    blends: list[dict] = field(default_factory=list)  # estimate against the real run
    correlations: list[dict] = field(default_factory=list)
    sharpe_error: float | None = None  # mean absolute error
    # the same after the discounts, each blend with those worked out from the others only
    expected_error: float | None = None
    sub_universe_error: float | None = None
    correlation_error: float | None = None
    recent_bias: float | None = None  # estimate minus real Sharpe, the last blends only
    # the closest alpha of someone else, guessed from what was known before each blend
    outside_miss: float = 0.0  # how much too low the guess usually is
    discounts: Discounts = field(default_factory=Discounts)

    @property
    def trusted(self) -> bool:
        """The estimates were close to the real runs, or were off by what the discounts take off."""
        errors = [e for e in (self.sharpe_error, self.expected_error) if e is not None]
        close = bool(errors) and min(errors) <= LARGE_SHARPE_ERROR
        return len(self.blends) >= MIN_CHECKS and close


def _mean_error(rows: list[dict], a: str, b: str) -> float | None:
    gaps = [abs(r[a] - r[b]) for r in rows if r[a] is not None and r[b] is not None]
    return sum(gaps) / len(gaps) if gaps else None


def made_of(alphas: dict[int, Tested], stats: Stats) -> dict[int, tuple[dict[int, float], str]]:
    """{blend: (weight per tested alpha, negative when turned round; its group)}, for the blends
    of which every part has a saved history."""
    by_code: dict[str, tuple[int, float]] = {}
    known = [a for a in alphas.values() if a.id in stats.index and a.usable]
    for a in known:
        by_code.setdefault(to_source(a.core), (a.id, 1.0))
    for a in known:  # only a signal that was never run this way round counts as reversed
        by_code.setdefault(to_source(negate(a.core)), (a.id, -1.0))
    out = {}
    for a in alphas.values():
        found = [(w, by_code.get(to_source(part))) for w, part in components(a.core)]
        if found and all(hit is not None and hit[0] != a.id for _, hit in found):
            out[a.id] = {hit[0]: w * hit[1] for w, hit in found}, a.group
    return out


def self_check(
    store: Store,
    alphas: dict[int, Tested],
    stats: Stats,
    submitted: list[int],
    sub_floor: float = 0.0,
    tilt_floor: float = TILTED_DISCOUNT,
) -> SelfCheck:
    check = SelfCheck()
    if not stats.enough:
        return check
    lists = outside_lists(store)
    for i, (mix, group) in made_of(alphas, stats).items():
        a = alphas[i]
        est = estimate(mix, alphas, stats)
        if est is not None:
            guess = Outside(lists, stats, before=a.id).nearest(mix) if a.id in lists else None
            check.blends.append(
                {
                    "id": a.id,
                    "sharpe": est.sharpe,
                    "real_sharpe": a.sharpe,
                    "turnover": est.turnover,
                    "real_turnover": a.turnover,
                    "sub_universe": est.sub_universe,
                    "real_sub_universe": a.sub_universe,
                    "moved": any(alphas[i].group != group for i in mix),
                    "reversed": any(w < 0 for w in mix.values()),
                    "tilted": any(is_tilted(alphas[i].core) for i in mix),
                    "outside": guess[0] if guess else None,
                    "real_outside": max(c for c, _ in lists[a.id].values()) if guess else None,
                }
            )
    check.discounts = Discounts.fit(check.blends, sub_floor, tilt_floor)
    left = []
    for b in check.blends:
        others = Discounts.fit([x for x in check.blends if x is not b], tilt_floor=tilt_floor)
        expected = b["sharpe"] - others.of(b["moved"], b["reversed"], b["tilted"])
        left.append(abs(expected - b["real_sharpe"]))
    check.expected_error = sum(left) / len(left) if left else None
    low = [b["real_outside"] - b["outside"] for b in check.blends if b["outside"] is not None]
    if len(low) >= MIN_CHECKS:
        check.outside_miss = max(sum(low) / len(low), 0.0)
    last = sorted(check.blends, key=lambda b: b["id"])[-RECENT_CHECKS:]
    if len(last) == RECENT_CHECKS:
        check.recent_bias = sum(b["sharpe"] - b["real_sharpe"] for b in last) / len(last)
    ids = {brain_id: i for i, (brain_id, _) in own_runs(store).items() if i in stats.index}
    seen: set[frozenset[int]] = set()

    def compare(a: int, b: int, real: float) -> None:
        if a != b and frozenset((a, b)) not in seen:
            seen.add(frozenset((a, b)))
            est = stats.correlation({a: 1.0}, {b: 1.0})
            check.correlations.append({"id": a, "other": b, "estimate": est, "real": real})

    for a in alphas:
        result = store.latest_result(a) if a in stats.index else None
        if result is None:
            continue
        for c in result.correlated:
            if c.id in ids:
                compare(a, ids[c.id], c.correlation)
        # "Self-correlation 0.88 is above ...", higher than on the day of the run: something
        # submitted since then is closer, which can only be one of the user's submitted alphas
        said = re.search(r"\b0\.\d+", result.verdict.reason) if result.verdict else None
        real = float(said.group()) if said else 0.0
        later = [s for s in submitted if s in stats.index and s != a]
        if later and real > (result.self_correlation or 1.0) + 0.005:
            closest = max(later, key=lambda s: stats.correlation({a: 1.0}, {s: 1.0}))
            compare(a, closest, real)
    check.sharpe_error = _mean_error(check.blends, "sharpe", "real_sharpe")
    check.sub_universe_error = _mean_error(check.blends, "sub_universe", "real_sub_universe")
    check.correlation_error = _mean_error(check.correlations, "estimate", "real")
    return check


# ---- finding blends ------------------------------------------------------------------------
@dataclass
class Blend:
    code: str
    parts: list[dict]  # id, weight, reversed
    estimate: Estimate
    sub_universe_needed: float
    closest_submitted: dict | None  # id, correlation
    closest_outside: float | None  # guessed, with someone else's alpha
    reason: str
    room: float  # on the tightest hurdle, as a share of its limit; below 0 it is missed
    tightest: str  # that hurdle with the numbers, in words
    warnings: list[str]
    change_note: str


@dataclass
class Report:
    blends: list[Blend]
    check: SelfCheck
    signals: list[int]  # usable single signals
    pool: list[dict] = field(default_factory=list)  # the same with id, sharpe, reversed, code
    left_out: list[dict] = field(default_factory=list)  # id, why, by_user
    tried: int = 0  # combinations looked at
    too_close: int = 0
    too_close_outside: int = 0  # to someone else's alpha
    already_run: int = 0
    submitted: list[int] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # why there are no suggestions
    notes: list[str] = field(default_factory=list)
    unused: dict[int, str] = field(default_factory=dict)  # histories that failed the check

    def to_dict(self) -> dict:
        data = asdict(self)
        data["check"]["trusted"] = self.check.trusted
        data["unused"] = [{"id": k, "why": v} for k, v in self.unused.items()]
        return data


def expression(parts: list[tuple[float, Node]], group: str) -> str:
    total: Node | None = None
    for weight, core in parts:
        term = BinOp("*", Num(weight), Call("rank", (core,)))
        total = term if total is None else BinOp("+", total, term)
    return to_source(Call("group_neutralize", (Call("rank", (total,)), Var(group))))


def with_gaps_filled(code: str, kb: KnowledgeBase) -> LintResult | None:
    """The same signal with the last known value carried forward. It covers more stocks only when
    values come and go. None when it already does that."""
    node, _ = resolve(parse(code))
    known = {f: rec for f in fields_of(node, kb) if (rec := kb.get_field(f))}
    gappy = [f for f, rec in known.items() if rec.dataset not in PRICE_VOLUME_DATASETS]
    if not gappy or any(c.name == "ts_backfill" for c in calls(node)):
        return None
    if any(
        is_vector(known[f].description) or kind_of(known[f].dataset) in EVENT_KINDS for f in gappy
    ):
        return None  # a vector needs vec_avg() first, and old news should not be carried along
    fill = {f: Call("ts_backfill", (Var(f), Num(FILL_DAYS))) for f in gappy}
    lr = lint(to_source(substitute(node, fill)), kb)
    return lr if lr.ok else None


def _ids(ids) -> str:
    names = [f"#{i}" for i in ids]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _blends_in_log(store: Store) -> set[frozenset]:
    """The signals of every blend already saved, run or not."""
    out = set()
    for alpha in store.alphas():
        try:
            node, _ = resolve(parse(alpha.code_inline))
        except (LarkError, ValueError):
            continue
        if node is not None and is_blend(core := _shape(node).core):
            out.add(frozenset(signature(leaf) for leaf in leaves(core)))
    return out


def _rooms(est: Estimate, near: float | None, hurdles: Hurdles) -> dict[str, tuple[float, str]]:
    """{hurdle: (room as a share of the limit, the numbers in words)}; below 0 it is missed."""
    h, out = hurdles, {}
    sharpe = est.sharpe if est.expected is None else est.expected
    fitness = est.fitness if est.expected_fitness is None else est.expected_fitness
    out["Sharpe"] = (
        sharpe / h.sharpe_min - 1,
        f"{sharpe:.2f}, needs over {h.sharpe_min:.2f}",
    )
    if fitness is not None:
        out["Fitness"] = (
            fitness / h.fitness_min - 1,
            f"{fitness:.2f}, needs over {h.fitness_min:.2f}",
        )
    if est.turnover is not None:
        out["turnover"] = (
            min(1 - est.turnover / h.turnover_max, est.turnover / h.turnover_min - 1),
            f"{est.turnover:.0%}, allowed {h.turnover_min:.0%} to {h.turnover_max:.0%}",
        )
    needed = h.sub_universe_threshold(sharpe)
    sub = est.sub_universe if est.expected_sub_universe is None else est.expected_sub_universe
    if sub is not None and needed > 0:
        out["sub-universe Sharpe"] = sub / needed - 1, f"{sub:.2f}, needs {needed:.2f}"
    if near is not None:
        limit = h.self_correlation_max
        out["self-correlation"] = 1 - near / limit, f"{near:.2f}, needs under {limit:.2f}"
    return out


def _least_room(est: Estimate, near: float | None, hurdles: Hurdles) -> float:
    """What the order of the list goes by first. An unknown number counts as no room."""
    room = min(r for r, _ in _rooms(est, near, hurdles).values())
    unknown = None in (est.fitness, est.turnover, est.sub_universe)
    return min(room, 0.0 if unknown else ROOM)


def _choose(
    ids: list[int],
    report: Report,
    alphas: dict[int, Tested],
    stats: Stats,
    refused: set[int],
    min_coverage: float,
    versions: dict[int, int],
) -> list[int]:
    """Of the signals, strongest first, those worth blending; the others go in the report."""
    kept: list[int] = []

    def same_as(i: int, others) -> int | None:
        near = {j: abs(stats.correlation({i: 1.0}, {j: 1.0})) for j in others if j != i}
        best = max(near, key=near.get, default=None)
        return best if best is not None and near[best] > SAME_SIGNAL else None

    def leave_out(i: int, why: str, by_user: bool = False, thin: bool = False) -> None:
        report.left_out.append({"id": i, "why": why, "by_user": by_user, "thin": thin})

    def thin(i: int) -> str | None:
        """In a blend a stock without a value in one part drops out, so a part with few stocks
        shrinks the whole blend to those, which the estimate cannot see."""
        if not is_thin(alphas[i], min_coverage, most):
            return None
        return (
            f"it holds only about {alphas[i].stocks:,} stocks, against {most:,} for the widest"
            " signal, and a"
            " blend would shrink to those"
        )

    most = widest(alphas)
    no = [i for i in refused if i in stats.index]
    for i in ids:
        if i in refused:
            leave_out(i, "you chose not to use it", by_user=True)
        elif (twin := same_as(i, no)) is not None:
            leave_out(i, f"it is nearly the same signal as #{twin}, which you chose not to use")
        elif why := thin(i):
            leave_out(i, why, thin=True)
        elif (used := versions[alphas[i].line]) != i:
            leave_out(i, f"#{used} is the version of this signal that blends use")
        elif (twin := same_as(i, kept)) is not None:
            leave_out(i, f"it is nearly the same signal as #{twin}, which is used instead")
        else:
            kept.append(i)
    return kept


def find_blends(
    store: Store,
    kb: KnowledgeBase,
    hurdles: Hurdles,
    cache: ProfitCache,
    *,
    show: int = SHOW,
    used_up: Families | None = None,
    also_avoid: dict[int, dict[int, float]] | None = None,
    repair: int | None = None,
) -> Report:
    """``used_up``: yields that every submitted alpha already uses; signals with one are left
    out (idea_checks.load_used_up). ``also_avoid``: more alphas to stay away from, by the parts
    and weights they are made of, for those without a saved history yet. Alphas that are ready
    to submit count as submitted. ``repair``: only this blend with one part changed and the weights
    left alone, or, when it has three parts, with a fourth one (see ``shortfall``)."""
    alphas = logged_alphas(store)
    ready = store.ready()
    submitted = sorted(store.reserved())
    profits, unused = daily_profits(store, cache)
    stats = Stats({a: p.days for a, p in profits.items() if a in alphas})
    unused |= {a: "covers fewer days than the others" for a in stats.short}
    check = self_check(
        store,
        alphas,
        stats,
        submitted,
        hurdles.blend_sub_universe_discount,
        hurdles.blend_tilted_discount,
    )
    report = Report([], check, [], submitted=submitted, unused=unused)
    once = run_once(store, kb, hurdles.one_tests)

    def signal(a: Tested) -> tuple[Node, float] | None:
        """(code, +1 or -1) in the direction that makes money; None when it is too weak."""
        if a.sharpe >= hurdles.drop_sharpe:
            return a.core, 1.0
        if a.sharpe <= hurdles.reverse_sharpe and a.id not in once:  # that would be a second try
            return negate(a.core), -1.0
        return None

    parts = {
        a.id: found
        for a in alphas.values()
        if a.single
        and a.usable
        and a.id in stats.index
        and all(kb.can_offer(f) for f in fields_of(a.core, kb))
        and (found := signal(a)) is not None
    }
    for i in list(parts):
        if name := used_up_yield(alphas[i].core, used_up or {}, kb):
            del parts[i]
            why = f"it uses {name} over price or market value, which is used up"
            report.left_out.append({"id": i, "why": why, "by_user": False})
    refused = store.not_in_blends()
    versions = chosen_versions(
        [alphas[i] for i in parts if i not in refused], hurdles.blend_min_coverage, widest(alphas)
    )
    tries = Counter(a.line for a in alphas.values() if a.single)
    strongest = _choose(
        sorted(parts, key=lambda i: (-abs(alphas[i].sharpe), i)),
        report,
        alphas,
        stats,
        refused,
        hurdles.blend_min_coverage,
        versions,
    )[:MAX_PARTS]
    for out in report.left_out:
        a = alphas[out["id"]]
        if out.get("thin") and abs(a.sharpe) >= HALF_WORKING_SHARPE:
            out["why"] = f"it scores well alone (Sharpe {a.sharpe:.2f}), but {out['why']}"
            out["scores_well"] = True
            filled = with_gaps_filled(store.get(a.id).code_inline, kb)
            tested = store.find_by_hash(filled.ast_hash) if filled else None
            out["filled"] = filled.inlined if filled and not tested else None
            held = tested and tested.id in alphas and alphas[tested.id].stocks
            if held and held < 1.1 * a.stocks:
                out["why"] += f". Filling the gaps in its data did not help: #{tested.id} holds"
                out["why"] += f" {held:,}, so the other stocks probably have no such data"
    report.signals = sorted(strongest)
    report.pool = [
        {
            "id": i,
            "sharpe": alphas[i].sharpe,
            "reversed": parts[i][1] < 0,
            "code": to_source(alphas[i].core),
        }
        for i in strongest
    ]
    if len(strongest) < 2:
        report.problems.append(
            "At least two tested single signals with a saved profit history are needed."
        )
    if not stats.enough and len(strongest) >= 2:
        report.problems.append("The saved profit histories share too few days.")
    missing = [i for i in submitted if i not in stats.index]
    if missing:
        report.problems.append(
            f"No usable profit history for {_ids(missing)}, which you submitted or will submit, so"
            " blends too close to it cannot be left out."
        )
    if report.problems:
        return report
    if ready:
        report.notes.append(
            f"{_ids(sorted(ready))} passed BRAIN's check and {'is' if len(ready) == 1 else 'are'}"
            " ready to submit. Blends too close to it are left out, as if it were submitted."
        )
    if not submitted:
        report.notes.append(
            "No alpha is marked as submitted, so nothing was left out for being too close."
        )

    data = {
        i: {
            f
            for f in fields_of(alphas[i].core, kb)
            if not (kb.get_field(f) and kb.get_field(f).dataset in PRICE_VOLUME_DATASETS)
        }
        for i in parts
    }
    run = _blends_in_log(store)
    avoid = {s: {s: 1.0} for s in submitted}
    for a, w in (also_avoid or {}).items():
        if a not in avoid and w and all(i in stats.index for i in w):
            avoid[a] = w
    outside = Outside(outside_lists(store), stats)
    margin = max(CORRELATION_MARGIN, check.correlation_error or 0)
    limit = hurdles.self_correlation_max - margin
    found: dict[frozenset, tuple[tuple, dict[int, float], Estimate, float, tuple | None]] = {}

    def consider(
        ids: tuple, ws: tuple, key: frozenset, closest: float, enough=None, fourth: int = 0
    ) -> None:
        """``enough``: what a repair has to make up for. ``fourth``: the part that a repair adds."""
        report.tried += 1
        w = {i: x * parts[i][1] for i, x in zip(ids, ws, strict=True)}
        near = max(((stats.correlation(w, v), s) for s, v in avoid.items()), default=None)
        if near is not None and near[0] >= limit:
            report.too_close += 1
            return
        est = estimate(w, alphas, stats)
        if est is None or est.sharpe <= 0:
            return
        group = alphas[max(w, key=lambda i: abs(w[i]))].group
        moved = any(alphas[i].group != group for i in w)
        off = check.discounts.of(
            moved, any(x < 0 for x in w.values()), any(is_tilted(alphas[i].core) for i in w)
        ) + VERSION_DISCOUNT * sum(tries[alphas[i].line] - 1 for i in w)
        est = est.less(off, check.discounts.sub_universe)
        # over the limit is fine against an alpha whose Sharpe the blend beats clearly enough
        beaten = est.expected / hurdles.self_corr_sharpe_ratio
        other = outside.nearest(w, beaten)
        if other and other[0] >= hurdles.self_correlation_max - CORRELATION_MARGIN:
            report.too_close_outside += 1
            return
        judged = est
        if fourth:
            # every extra part makes a lucky fit easier, so this one is judged, also against the
            # swaps, as if it earned only part of what it showed
            judged = estimate(w, alphas, stats, {fourth: FOURTH_WORTH})
            judged = judged.less(off, check.discounts.sub_universe)
            if _least_room(judged, near[0] if near else None, hurdles) <= 0:
                return
        if enough and not enough(_rooms(judged, near[0] if near else None, hurdles)):
            return
        held = min(judged.recent if judged.recent is not None else judged.sharpe, judged.sharpe)
        if check.trusted:  # some room on every hurdle first, then the higher Sharpe
            score = judged.expected + held - judged.discount - max(near[0] if near else 0, 0)
            rank = (round(_least_room(judged, near[0] if near else None, hurdles), 2), score)
        else:  # the estimates are no good for ranking: least like the submitted first
            rank = (-(near[0] if near else closest),)
        if key not in found or rank > found[key][0]:
            found[key] = (rank, w, est, closest, near)

    if repair is not None:
        old, _ = made_of(alphas, stats).get(repair, ({}, ""))
        good = {i for i in parts if i not in refused}
        good -= {i for i in good if is_thin(alphas[i], hurdles.blend_min_coverage, widest(alphas))}
        miss = shortfall(store, alphas, stats, check, repair, old, hurdles)
        if miss is None:
            report.problems.append(f"#{repair} did not miss exactly one hurdle by a known amount.")
        for gone in old if miss else ():
            rest = [i for i in old if i != gone]
            if not all(i in good and parts[i][1] == math.copysign(1, old[i]) for i in rest):
                continue
            # another signal, or the same one in a form that was tested too, such as tilted
            forms = {i for i in good if _same_base(alphas[i].core, alphas[gone].core)}
            for new in sorted((set(strongest) | forms) - set(old)):
                pairs = itertools.combinations((new, *rest), 2)
                near = [stats.correlation({a: parts[a][1]}, {b: parts[b][1]}) for a, b in pairs]
                key = frozenset(signature(alphas[i].core) for i in (new, *rest))
                if max(near) <= MAX_PART_CORRELATION and key not in run:
                    ids, ws = zip(
                        *((new if i == gone else i, abs(w)) for i, w in old.items()), strict=True
                    )
                    consider(ids, ws, frozenset(ids), max(near), miss)
        # a fourth part, for what an estimate can measure: not how much weight one stock gets
        same = all(i in good and parts[i][1] == math.copysign(1, w) for i, w in old.items())
        known = miss and missed_once(store, repair, hurdles).name != "max_weight"
        three = sorted(old, key=lambda i: -abs(old[i])) if same and known and len(old) == 3 else ()
        for new in sorted(set(strongest) - set(old)) if three else ():
            ids = (*three, new)
            pairs = list(itertools.combinations(ids, 2))
            near = max(stats.correlation({a: parts[a][1]}, {b: parts[b][1]}) for a, b in pairs)
            key = frozenset(signature(alphas[i].core) for i in ids)
            if any(data[a] & data[b] for a, b in pairs) or near > MAX_PART_CORRELATION:
                continue
            if key not in run:
                consider(ids, FOURTH_WEIGHTS, frozenset(ids), near, miss, fourth=new)

    for size, weights in ((2, PAIR_WEIGHTS), (3, TRIPLE_WEIGHTS)) if repair is None else ():
        for ids in itertools.combinations(strongest, size):
            pairs = list(itertools.combinations(ids, 2))
            if any(data[a] & data[b] for a, b in pairs):
                continue
            closest = max(stats.correlation({a: parts[a][1]}, {b: parts[b][1]}) for a, b in pairs)
            if closest > MAX_PART_CORRELATION:
                continue
            key = frozenset(signature(alphas[i].core) for i in ids)
            if key in run:
                report.already_run += 1
                continue
            for ws in weights:
                consider(ids, ws, key, closest)

    # smaller steps, but only around the best pairs: more steps mean more fitting to the past
    pairs_found = sorted((f for f in found.items() if len(f[1][1]) == 2), key=lambda f: f[1][0])
    pairs_found = pairs_found if repair is None else []
    for key, (_, w, _, closest, _) in pairs_found[::-1][:FINE_PAIRS]:
        ids = tuple(w)
        first = abs(w[ids[0]])
        for step in (-FINE_STEP, FINE_STEP):
            share = round(first + step, 2)
            consider(ids, (share, round(1 - share, 2)), key, closest)

    used: Counter[int] = Counter()
    for _, w, est, closest, near in sorted(found.values(), key=lambda f: f[0], reverse=True):
        if len(report.blends) >= show:
            break
        # not the same signal in every suggestion; a repair only needs the best one
        if repair is None and any(used[i] >= 3 for i in w):
            continue
        heavy = max(w, key=lambda i: abs(w[i]))
        lr = lint(
            expression([(abs(x), parts[i][0]) for i, x in w.items()], alphas[heavy].group), kb
        )
        if not lr.ok or store.find_by_hash(lr.ast_hash):
            continue
        used.update(w.keys())  # the signals, not their weights
        other = outside.nearest(w)
        other = min(other[0] + check.outside_miss, 1.0) if other else None
        report.blends.append(
            _describe(lr.inlined, w, est, closest, near, other, alphas, stats, hurdles)
        )
        group = alphas[heavy].group
        other = [i for i in w if alphas[i].group != group]
        if other:
            tested = " and ".join(dict.fromkeys(alphas[i].group for i in other))
            report.blends[-1].warnings.append(
                f"{_ids(other)} {'was' if len(other) == 1 else 'were'} tested within {tested}, but"
                f" this blend uses {group}. The estimate cannot see what that changes."
            )
    if repair is not None:
        for b in report.blends:
            b.change_note = f"repair of #{repair}: {b.change_note.removeprefix('blend finder: ')}"
            if len(b.parts) > len(old):
                b.reason += (
                    f" #{b.parts[-1]['id']} is a fourth part. The blend clears every hurdle here also"
                    f" when that part earns only {FOURTH_WORTH:.0%} of what it showed."
                )
    elif not report.blends:
        report.notes.append("No new blend looks worth a run. Test more single signals first.")
    return report


def _same_base(one: Node, other: Node) -> bool:
    """The same signal, whether or not one of them leans towards the most traded stocks."""
    return to_source(unwrap_tilt(one) or one) == to_source(unwrap_tilt(other) or other)


def missed_once(store: Store, alpha_id: int, hurdles: Hurdles) -> HurdleResult | None:
    """The one hurdle this alpha missed; None when it missed none, several, or by an unknown
    amount."""
    result = store.latest_result(alpha_id)
    failed = evaluate(result, hurdles).failed() if result else []
    return (
        failed[0] if len(failed) == 1 and failed[0].relative_miss <= NEAR_MISS_TOLERANCE else None
    )


def shortfall(store, alphas, stats, check, blend: int, mix: dict[int, float], hurdles):
    """A test for changed versions of a blend: is what it missed made up for? Its estimate had
    room on that hurdle and was wrong, so a new estimate has to be better than the old one by at
    least what was missing. None when the blend is no near miss."""
    miss = missed_once(store, blend, hurdles)
    old = estimate(mix, alphas, stats) if mix and miss else None
    name = {
        "sharpe": "Sharpe",
        "fitness": "Fitness",
        "turnover_max": "turnover",
        "turnover_min": "turnover",
        "sub_universe_sharpe": "sub-universe Sharpe",
    }
    if old is None:
        return None
    kinds = next((b for b in check.blends if b["id"] == blend), None)
    if kinds:
        d = check.discounts
        old = old.less(d.of(kinds["moved"], kinds["reversed"], kinds["tilted"]), d.sub_universe)
    if miss.name not in name:  # too close to another alpha: those are looked at one by one
        return lambda rooms: True
    hurdle = name[miss.name]
    before = _rooms(old, None, hurdles).get(hurdle, (0.0, ""))[0]
    return lambda rooms: hurdle in rooms and rooms[hurdle][0] >= before + miss.relative_miss


def _describe(code, w, est, closest, near, other, alphas, stats, hurdles) -> Blend:
    closest = max(closest, 0.0)
    reason = f"The signals of {_ids(w)} move " + (
        "almost independently" if closest < 0.2 else "partly independently"
    )
    reason += f" (highest correlation {closest:.2f})."
    last = est.yearly.get(stats.years[-1]) if len(stats.years) > 1 else None
    if last is not None:
        reason += f" In {stats.years[-1]} alone the estimated Sharpe is {last:.2f}, " + (
            "clearly weaker than"
            if last < 0.6 * est.sharpe
            else "weaker than"
            if last < 0.9 * est.sharpe
            else "in line with"
            if last <= 1.1 * est.sharpe
            else "better than"
        )
        reason += f" the {est.sharpe:.2f} over all years."
    rooms = _rooms(est, near[0] if near else None, hurdles)
    tight = min(rooms, key=lambda k: rooms[k][0])
    reason += f" The tightest hurdle is {tight}: about {rooms[tight][1]}."
    warnings = []
    shares = stats.risk_shares(w)
    top = max(shares, key=shares.get)
    if shares[top] > MAX_RISK_SHARE:
        warnings.append(
            f"#{top} brings {shares[top]:.0%} of the estimated risk, so this is mostly one signal."
        )
    needed = hurdles.sub_universe_threshold(est.expected)
    sub = est.expected_sub_universe
    weak = [
        i
        for i, x in w.items()
        if alphas[i].sub_universe is not None
        and math.copysign(1, x) * alphas[i].sub_universe
        < hurdles.sub_universe_threshold(abs(alphas[i].sharpe))
    ]
    if sub is not None and sub < needed:
        warnings.append(
            f"It may fail the sub-universe test: the rough guide is {sub:.2f} and it"
            f" needs about {needed:.2f}."
            + (f" {_ids(weak)} did poorly on the most liquid stocks." if weak else "")
        )
    if min(est.sharpe, est.expected) <= hurdles.sharpe_min:
        warnings.append("The expected Sharpe is under the hurdle.")
    if est.fitness is not None and est.expected_fitness <= hurdles.fitness_min:
        warnings.append("Fitness may miss the hurdle if turnover is as high as the fastest part.")
    if near is not None and near[0] >= hurdles.self_correlation_max - 0.1:
        warnings.append(f"Close to your #{near[1]}: it may end up over the limit.")
    if other is not None:
        reason += f" With the closest alpha of someone else it is probably about {other:.2f}."
    turned = [i for i, x in w.items() if x < 0]
    if turned:
        warnings.append(
            f"{_ids(turned)} {'is' if len(turned) == 1 else 'are'} turned round after the result"
            " was seen. Such blends came out clearly lower than estimated."
        )
    mix = ", ".join(f"{abs(x):.0%} #{i}{' reversed' if x < 0 else ''}" for i, x in w.items())
    return Blend(
        code=code,
        parts=[{"id": i, "weight": abs(x), "reversed": x < 0} for i, x in w.items()],
        estimate=est,
        sub_universe_needed=needed,
        closest_submitted={"id": near[1], "correlation": near[0]} if near else None,
        closest_outside=other,
        reason=reason,
        room=rooms[tight][0] if len(rooms) >= 4 + (near is not None) else -1.0,
        tightest=f"{tight} is about {rooms[tight][1]}",
        warnings=warnings,
        change_note=f"blend finder: {mix}; estimated Sharpe {est.sharpe:.2f}"
        f", expected about {est.expected:.2f}",
    )


def report_stamp(store: Store, cache: ProfitCache) -> str:
    """Changes when the log or the saved histories do."""
    try:
        log = store.path.stat().st_mtime_ns
    except OSError:
        log = 0
    return json.dumps([log, *cache.stamp()])
