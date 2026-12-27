"""What the next round should ask for, worked out from the log alone.

Two questions about every tested signal, answered from its saved daily profit:
* how much it adds to the alphas that are submitted or ready ("added Sharpe"): the Sharpe of what is
  left of its profit when theirs is taken out. This scores the kinds of data;
* how well it did alone. This scores the forms: that a kind of data is used up says nothing against
  the form.

Few tests prove little, so every average is pulled towards the overall one, and data with few tests
gets a small extra. Eight of twelve slots follow the scores; four go to what was tried least and
do not look at any score. That keeps the comparison honest (track_record.py) and stops one lucky
result from steering everything. Only the mix of ideas changes here: never a hurdle or a limit.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass, field

from research_agent.blends import (
    SAME_SIGNAL,
    Stats,
    Tested,
    chosen_versions,
    is_thin,
    logged_alphas,
    made_of,
    widest,
)
from research_agent.fixer import fields_of
from research_agent.forms import FORM_TEXT, form_name, forms_for
from research_agent.generate import (
    ASKED_PER_DATASET,
    EXPLORING,
    FAMILY_DATA,
    FAVOURED,
    MIN_FIELDS,
    RoundPlan,
    Slot,
    datasets_used,
    family_of,
)
from research_agent.hurdles import Hurdles
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.outside import solve
from research_agent.profit import TRADING_DAYS, ProfitCache, daily_profits
from research_agent.ranking import kind_of
from research_agent.store import Store

EXPLORING_SLOTS = 4  # of 12, and more when too little data is worth favouring
REOPENED_SLOTS = 2  # the most for data with 3 dead ideas in a row, and only for its untried fields
MAX_VALUE = 1.5
PULL = 2  # extra tests with the overall average, for every score
CURIOSITY = 0.3
RIDGE = 0.01  # of the average variance: keeps near-equal alphas from cancelling each other
SAME_SHARE = 0.01  # less of its variance left than this: it is a mix of what I have
MAX_ASKED_PER_FORM = 4
MAX_CHANGE = 2  # slots a kind of data or a form may gain or lose from one round to the next
USABLE = 0.4  # added Sharpe from which a signal is worth having


# ---- what a signal adds --------------------------------------------------------------------
def added_sharpe(alpha: int, base: Sequence[int], stats: Stats) -> float | None:
    """The yearly Sharpe of what is left of an alpha's daily profit after a regression on those
    in ``base``, with the intercept left in."""
    if alpha not in stats.index or not stats.enough:
        return None
    base = [b for b in base if b in stats.index and b != alpha]
    means, cov = stats.moments["all"]
    y, xs = stats.index[alpha], [stats.index[b] for b in base]
    beta: list[float] = []
    if xs:
        extra = RIDGE * sum(cov[i][i] for i in xs) / len(xs)
        ridge = [[cov[i][j] + (extra if i == j else 0) for j in xs] for i in xs]
        beta = solve(ridge, [cov[i][y] for i in xs])
    mean = means[y] - sum(b * means[i] for b, i in zip(beta, xs, strict=True))
    var = cov[y][y] - 2 * sum(b * cov[i][y] for b, i in zip(beta, xs, strict=True))
    var += sum(
        b * c * cov[i][j]
        for b, i in zip(beta, xs, strict=True)
        for c, j in zip(beta, xs, strict=True)
    )
    if var <= SAME_SHARE * cov[y][y]:
        return 0.0
    return mean / math.sqrt(var) * math.sqrt(TRADING_DAYS)


@dataclass
class Signal:
    """A single signal of the log with a result."""

    id: int
    line: int
    form: str
    datasets: frozenset[str]
    sharpe: float
    added: float | None  # None: no saved history yet
    thin: bool  # holds too few stocks for a blend
    copy_of: int | None = None  # an earlier test of another line that earned the same

    @property
    def value(self) -> float | None:
        """For the scores: nothing below 0 counts, and nothing that a blend cannot use."""
        if self.thin or self.copy_of is not None:
            return 0.0
        return None if self.added is None else min(max(self.added, 0.0), MAX_VALUE)

    @property
    def worth(self) -> float | None:
        """For the scores of the data: the lower of what it adds and its own Sharpe. A weak signal
        that only gains when the alphas I have lose adds a lot, but shows little by itself."""
        return None if self.value is None else min(self.value, max(self.sharpe, 0.0))

    @property
    def usable(self) -> bool:
        return (self.value or 0.0) >= USABLE


@dataclass
class Evidence:
    signals: dict[int, Signal] = field(default_factory=dict)
    alphas: dict[int, Tested] = field(default_factory=dict)
    chosen: dict[int, int] = field(default_factory=dict)  # line -> the version that counts
    unread: list[int] = field(default_factory=list)  # submitted or ready, without a history
    usable: frozenset[int] = frozenset()  # lines that a blend could use when tested

    def per_line(self) -> list[Signal]:
        return [self.signals[i] for i in self.chosen.values()]


def load_evidence(
    store: Store, kb: KnowledgeBase, hurdles: Hurdles, cache: ProfitCache
) -> Evidence:
    alphas = logged_alphas(store)
    profits, _ = daily_profits(store, cache)
    stats = Stats({a: p.days for a, p in profits.items() if a in alphas})
    base = sorted(a for a in store.reserved() if a in alphas)
    out = Evidence(alphas=alphas, unread=sorted(store.reserved() - set(stats.index)))
    singles, most = {}, widest(alphas)
    for a in alphas.values():
        fields = {f for f in fields_of(a.core, kb) if f in kb.fields}
        if a.single and a.usable and fields and all(kb.blocked_by(f) is None for f in fields):
            singles[a.id] = a
            out.signals[a.id] = Signal(
                id=a.id,
                line=a.line,
                form=form_name(a.core),
                datasets=frozenset(datasets_used(fields, kb)),
                sharpe=a.sharpe,
                added=added_sharpe(a.id, base, stats),
                thin=is_thin(a, hurdles.blend_min_coverage, most),
            )
    known = [i for i in sorted(singles) if i in stats.index]
    for n, i in enumerate(known):
        for j in known[:n]:
            if singles[i].line == singles[j].line:
                continue
            if abs(stats.correlation({i: 1.0}, {j: 1.0})) >= SAME_SIGNAL:
                out.signals[i].copy_of = j
                break
    out.chosen = chosen_versions(singles.values(), hurdles.blend_min_coverage, most)
    good = usable_when_tested(store, alphas, stats, hurdles.blend_min_coverage)
    mixes = made_of(alphas, stats)
    for a in base:  # BRAIN accepted it, so what it is made of was of use
        good |= set(mixes[a][0]) if a in mixes else {a} if alphas[a].single else set()
    out.usable = frozenset(alphas[i].line for i in good)
    return out


def usable_when_tested(
    store: Store, alphas: dict[int, Tested], stats: Stats, min_coverage: float
) -> set[int]:
    """The single signals that added enough to what was submitted or ready before their result.
    Against today's alphas, one that went into them would look worthless afterwards. Only what was
    known then counts, so once usable is always usable."""
    tested, since = store.first_results(), store.reserved_since()
    out, earlier = set(), []
    for a in sorted(alphas.values(), key=lambda a: (tested[a.id], a.id)):
        earlier.append(a)
        if not (a.single and a.usable and a.id in stats.index):
            continue
        base = sorted(i for i, at in since.items() if at < tested[a.id] and i in alphas)
        added = added_sharpe(a.id, base, stats)
        if added is None or added < USABLE:
            continue
        if is_thin(a, min_coverage, widest({x.id: x for x in earlier})):
            continue
        if not any(
            abs(stats.correlation({a.id: 1.0}, {x.id: 1.0})) >= SAME_SIGNAL
            for x in earlier
            if x.line != a.line and x.single and x.usable and x.id in stats.index
        ):
            out.add(a.id)
    return out


# ---- scores --------------------------------------------------------------------------------
@dataclass
class Score:
    tested: int = 0
    average: float | None = None  # as measured
    record: float = 0.0  # pulled towards the overall average
    score: float = 0.0  # with the extra for few tests


def _scores(values: dict[str, list[float]], keys: Collection[str], overall: float) -> dict:
    out = {}
    for k in keys:
        v = values.get(k, [])
        record = (sum(v) + PULL * overall) / (len(v) + PULL)
        average = sum(v) / len(v) if v else None
        out[k] = Score(len(v), average, record, record + CURIOSITY / math.sqrt(len(v) + 1))
    return out


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def dataset_scores(evidence: Evidence, datasets: Collection[str]) -> dict[str, Score]:
    values: dict[str, list[float]] = {}
    lines = [s for s in evidence.per_line() if s.worth is not None]
    for s in lines:
        for d in s.datasets:
            values.setdefault(d, []).append(s.worth)
    return _scores(values, datasets, _mean([s.worth for s in lines]))


def form_scores(evidence: Evidence) -> dict[str, Score]:
    newest = {(s.line, s.form): s.sharpe for _, s in sorted(evidence.signals.items())}
    values: dict[str, list[float]] = {}
    for (_, form), sharpe in newest.items():
        values.setdefault(form, []).append(min(max(sharpe, 0.0), MAX_VALUE))
    return _scores(values, FORM_TEXT, _mean([v for vs in values.values() for v in vs]))


def well_covered(
    datasets: Collection[str], kb: KnowledgeBase, hurdles: Hurdles, evidence: Evidence
) -> list[str]:
    """The kinds of data with enough fields that a blend could use: on as many stocks as the widest
    signal asks for. A field of unknown coverage counts, or it could never be tried."""
    fields = {d: [] for d in datasets}
    for r in kb.fields.values():
        if r.dataset in fields and kb.can_offer(r.id):
            fields[r.dataset].append(r.id)
    return list(wide_fields(fields, kb, hurdles, evidence)) or list(datasets)


def wide_fields(
    fields: dict[str, list[str]], kb: KnowledgeBase, hurdles: Hurdles, evidence: Evidence
) -> dict[str, list[str]]:
    """The same for a choice of fields: those on enough stocks, by dataset, where enough are left."""
    need = hurdles.blend_min_coverage * max(1.0, widest(evidence.alphas) / hurdles.universe_size)
    out = {
        d: [f for f in names if (c := kb.fields[f].coverage) is None or c >= need]
        for d, names in fields.items()
    }
    return {d: names for d, names in out.items() if len(names) >= MIN_FIELDS}


# ---- the plan ------------------------------------------------------------------------------
def _bounds(
    keys: Sequence[str], low: int, high: int, before: Counter[str] | None, n: int
) -> tuple[dict[str, int], dict[str, int]]:
    """The fewest and most slots of each. With too few keys to fill the round, the most rises."""
    high = max(high, math.ceil(n / len(keys)))
    lo, hi = dict.fromkeys(keys, low), dict.fromkeys(keys, high)
    if before:
        for k in keys:
            hi[k] = min(high, max(before[k] + MAX_CHANGE, low))
            lo[k] = min(max(low, before[k] - MAX_CHANGE), hi[k])
        if sum(hi.values()) < n:
            hi = dict.fromkeys(keys, high)
    return lo, hi


def _share_out(
    n: int, scores: dict[str, Score], taken: Counter[str], lo: dict[str, int], hi: dict[str, int]
) -> Counter[str]:
    """``n`` slots in proportion to the squared scores, one at a time: the next goes to the highest
    one per slot already given. What is below its fewest comes first."""
    given: Counter[str] = Counter()
    order = {k: i for i, k in enumerate(scores)}
    for _ in range(n):
        total = {k: taken[k] + given[k] for k in scores}
        pool = [k for k in scores if total[k] < lo[k]] or [k for k in scores if total[k] < hi[k]]
        best = max(pool or scores, key=lambda k: (scores[k].score ** 2 / (given[k] + 1), -order[k]))
        given[best] += 1
    return given


def _explore(
    n: int,
    datasets: Sequence[str],
    tested: Counter[tuple[str, str]],
    asked: Counter[tuple[str, str]],
    most: dict[str, int] | None = None,
) -> list[tuple[str, str]]:
    """The pairs of data and form that were tested least, data without any test first. Every
    pick is another kind of data and another form while there are some left. No scores here.
    ``most``: the most picks of each kind of data. A larger ``n`` only adds picks at the end."""
    by_data, by_form = Counter(), Counter()
    for (d, f), k in tested.items():
        by_data[d] += k
        by_form[f] += k
    place = {d: i for i, d in enumerate(datasets)}
    turn = {f: i for i, f in enumerate(FORM_TEXT)}
    picked: list[tuple[str, str]] = []
    while len(picked) < n:
        data, forms = Counter(d for d, _ in picked), Counter(f for _, f in picked)
        pairs = [
            (d, f)
            for d in datasets
            for f in forms_for(d)
            if (d, f) not in picked and (most is None or data[d] < most[d])
        ]
        if not pairs:
            break
        picked.append(
            min(
                pairs,
                key=lambda p: (
                    data[p[0]],
                    forms[p[1]],
                    by_data[p[0]] > 0,
                    tested[p],
                    asked[p],
                    by_data[p[0]],
                    by_form[p[1]],
                    (turn[p[1]] - place[p[0]]) % len(turn),
                    place[p[0]],
                ),
            )
        )
    return picked


def _family(dataset: str, plan: RoundPlan) -> str:
    """A family that suits the data and is not used up, if there is one."""
    usual = family_of(dataset)
    fits = [f for f, starts in FAMILY_DATA.items() if dataset.startswith(starts)]
    fits.sort(key=lambda f: f != usual)
    avoid = {f for f, d in plan.avoid_pairs if d == dataset} | set(plan.exhausted_families)
    return next((f for f in fits if f not in avoid), usual or "quality")


def _reason(s: Score, exploring: int, key: str, reopened: bool = False) -> str:
    if reopened:
        return "Its last 3 ideas or more failed, so only its untried fields are explored."
    if not s.tested:
        return "Not tested yet."
    what = "counted for {:.2f} Sharpe" if key == "dataset" else "had a Sharpe of {:.2f}"
    count = (
        "1 signal tested, it " if s.tested == 1 else f"{s.tested} signals tested, on average they "
    )
    words = count + what.format(s.average) + "."
    if not exploring:
        return words
    few = "it was tried least" if key == "dataset" else "it was tried little on some data"
    return f"{words} Also asked for because {few}."


@dataclass
class Mix:
    """The mix of ideas for a round, with what it is based on; saved with the round."""

    slots: list[dict]  # dataset, form, kind, family
    datasets: list[dict]  # name, slots, exploring, tested, average, score
    forms: list[dict]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_slots(self) -> list[Slot]:
        """Those that the model fills: not the one that a single test takes (generate.py)."""
        return [
            Slot(s["family"], s["dataset"], form=s["form"], kind=s["kind"])
            for s in self.slots
            if not s.get("theme")
        ]

    def kinds_of(self, ideas: Sequence[tuple[set[str], str]]) -> list[str | None]:
        """Which kind of slot each idea (its data, its form) fills. It explores only when it is
        exactly the pair asked for; a favoured slot also takes the right data in another form.
        None: not what was asked for."""
        left = self.to_slots()
        out: list[str | None] = [None] * len(ideas)
        for exact in (True, False):
            for i, (datasets, form) in enumerate(ideas):
                for s in left if out[i] is None else ():
                    if s.dataset in datasets and (s.form == form if exact else s.kind == FAVOURED):
                        out[i] = s.kind
                        left.remove(s)
                        break
        return out


def plan_mix(
    evidence: Evidence,
    datasets: Sequence[str],
    plan: RoundPlan,
    n: int = 12,
    past: Sequence[dict] = (),
) -> Mix:
    """``datasets``: those with fields on offer. ``plan``: what the ordinary plan found used up.
    ``past``: the saved plans of earlier rounds, oldest first. The same log gives the same mix."""
    datasets, reopened = sorted(datasets), sorted(plan.reopened)
    every = sorted({*datasets, *reopened})
    data, forms = dataset_scores(evidence, every), form_scores(evidence)
    tested = Counter((d, s.form) for s in evidence.signals.values() for d in s.datasets)
    asked = Counter((s["dataset"], s["form"]) for p in past for s in p["slots"])
    before = past[-1]["slots"] if past else []
    was = [Counter(s[k] for s in before) or None for k in ("dataset", "form")]
    lo, hi = _bounds(
        datasets, 0, ASKED_PER_DATASET, was[0], max(n - REOPENED_SLOTS * len(reopened), 1)
    )
    # Data whose every test counted for nothing is not favoured. Slots that the rest cannot take
    # within the limits explore too, and only when nothing is left to explore they are shared out.
    hopeful = {d: data[d] for d in datasets if data[d].average is None or data[d].average > 0}
    hopeful = hopeful or {d: data[d] for d in datasets}
    explore = _explore(min(EXPLORING_SLOTS, n // 3), every, tested, asked)
    taken = Counter(d for d, _ in explore)
    room = min(n - len(explore), sum(max(hi[d] - taken[d], 0) for d in hopeful))
    for_data = _share_out(room, hopeful, taken, lo, hi)
    if (short := n - len(explore) - room) > 0:
        most = {d: REOPENED_SLOTS if d in reopened else hi[d] - for_data[d] for d in every}
        explore = _explore(len(explore) + short, every, tested, asked, most)
        taken = Counter(d for d, _ in explore)
        left = n - len(explore) - room
        for_data += _share_out(left, {d: data[d] for d in datasets}, taken + for_data, lo, hi)
    slots = [Slot(_family(d, plan), d, form=f, kind=EXPLORING) for d, f in explore]
    for_form = _share_out(
        n - len(slots),
        forms,
        Counter(f for _, f in explore),
        *_bounds(list(forms), 1, MAX_ASKED_PER_FORM, was[1], n),
    )
    pairs = Counter(explore)
    # the data with the most slots chooses first; new pairs before those tested already
    order = sorted(
        for_data.items(), key=lambda x: (len(forms_for(x[0])), -x[1], -data[x[0]].score, x[0])
    )
    for d, k in order:
        for _ in range(k):
            left = +for_form
            f = min(
                [f for f in forms_for(d) if left[f]] or forms_for(d),
                key=lambda f: (pairs[d, f], tested[d, f], -forms[f].score, -left[f], f),
            )
            for_form[f if left[f] else max(left, key=left.get)] -= 1
            pairs[d, f] += 1
            slots.append(Slot(_family(d, plan), d, form=f, kind=FAVOURED))

    def rows(scores: dict[str, Score], key: str) -> list[dict]:
        total = Counter(getattr(s, key) for s in slots)
        new = Counter(getattr(s, key) for s in slots if s.kind == EXPLORING)
        out = [
            {
                "name": k,
                "slots": total[k],
                "exploring": new[k],
                "tested": s.tested,
                "average": None if s.average is None else round(s.average, 2),
                "score": round(s.score, 2),
                "why": _reason(s, new[k], key, key == "dataset" and k in reopened),
            }
            for k, s in scores.items()
        ]
        return sorted(out, key=lambda r: (-r["slots"], -r["score"], r["name"]))

    mix = Mix(
        slots=[
            {"dataset": s.dataset, "form": s.form, "kind": s.kind, "family": s.family}
            for s in slots
        ],
        datasets=[{**r, "label": kind_of(r["name"])} for r in rows(data, "dataset")],
        forms=[{**r, "label": FORM_TEXT[r["name"]][1]} for r in rows(forms, "form")],
    )
    if evidence.unread:
        names = ", ".join(f"#{i}" for i in evidence.unread)
        mix.notes.append(f"Not counted yet, their profit history is not saved: {names}.")
    return mix


def summarise(rows: Sequence[dict]) -> list[dict]:
    """Favoured against exploring, from the ideas saved with their slot: does adjusting help?"""
    out = []
    for kind, label in ((FAVOURED, "Follows the scores"), (EXPLORING, "Explores")):
        mine = [r for r in rows if r["kind"] == kind and r["value"] is not None]
        out.append(
            {
                "kind": kind,
                "label": label,
                "tested": len(mine),
                "usable": sum(r["value"] >= USABLE for r in mine),
                "average": round(_mean([r["value"] for r in mine]), 2) if mine else None,
            }
        )
    return out
