"""Would the rules have chosen well? Goes back through the log and asks every rule again, each time
with only what was known at that moment. Read-only: it works on temporary copies and never changes
a rule. Two limits: a run that a rule prevented has no result, so only what was really run can be
judged; and the list of known fields is today's, because its past is not kept.
"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from research_agent import blends as B
from research_agent.adapt import (
    Evidence,
    dataset_scores,
    form_scores,
    load_evidence,
    usable_when_tested,
)
from research_agent.fixer import fields_of
from research_agent.forms import form_name
from research_agent.generate import (
    IdeaOut,
    Known,
    Memory,
    Streak,
    check_idea,
    field_usage,
    too_fast,
)
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import Families, family_name
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.knowledge.labels import label_of
from research_agent.outside import Outside, outside_lists
from research_agent.profit import ProfitCache, daily_profits
from research_agent.ranking import score, signal_fields
from research_agent.store import Store


@contextmanager
def as_it_was(path: Path, before: datetime | None = None) -> Iterator[Store]:
    """A temporary copy of the log with only what was in it ``before`` that moment."""
    folder = Path(tempfile.mkdtemp())
    copy = folder / path.name
    try:
        with (
            closing(sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)) as old,
            closing(sqlite3.connect(copy)) as new,
        ):
            old.backup(new)
            tables = [
                t for (t,) in new.execute("select name from sqlite_master where type='table'")
            ]
            has = {t: {c[1] for c in new.execute(f"pragma table_info({t})")} for t in tables}
            if before is not None:
                when = before.strftime("%Y-%m-%d %H:%M:%S.%f")
                for t in tables:
                    if "created_at" in has[t]:
                        new.execute(f"delete from {t} where created_at >= ?", (when,))
                for t in tables:
                    if "alpha_id" in has[t]:
                        new.execute(f"delete from {t} where alpha_id not in (select id from alpha)")
            new.commit()
        store = Store(copy)
        try:
            yield store
        finally:
            store.engine.dispose()
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@dataclass
class Idea:
    """One tested idea with what the rules said about it before its run, and what came of it."""

    id: int
    dataset: str
    reason: str  # what it measures and in which form
    dead: bool  # it failed, and no blend can use it
    usable: bool  # it added enough to what there was at the time
    sharpe: float
    data_score: float = 0.0
    form_score: float = 0.0
    points: float = 0.0
    problems: list[str] = field(default_factory=list)


@dataclass
class Past:
    """One blend that was run, with the estimate and the rules of that moment."""

    id: int
    good: bool
    expected: float
    real: float
    verdicts: dict[str, bool]  # {rule: would the blend have been allowed without it?}
    allowed: bool


@dataclass
class _Moment:
    """What was known about a blend just before its run."""

    estimate: B.Estimate
    near: float | None  # the closest of my own alphas
    outside: Outside
    mix: dict[int, float]
    hurdles: Hurdles

    def allowed(self, d: B.Discounts, kinds: tuple, own: bool = True, others: bool = True) -> bool:
        h, est = self.hurdles, self.estimate.less(d.of(*kinds), d.sub_universe)
        limit = h.self_correlation_max - B.CORRELATION_MARGIN
        if own and self.near is not None and self.near >= limit:
            return False
        other = self.outside.nearest(self.mix, est.expected / h.self_corr_sharpe_ratio)
        if others and other and other[0] >= limit:
            return False
        return min(room for room, _ in B._rooms(est, None, h).values()) > 0


@dataclass
class Tally:
    """What a rule did: right when it stopped a run that failed, wrong when that run was good."""

    right: list[int] = field(default_factory=list)
    wrong: list[int] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if not self.right and not self.wrong:
            return "made no difference"
        return "helped" if len(self.right) > len(self.wrong) else "hurt or no gain"


class Replay:
    def __init__(
        self,
        store: Store,
        kb: KnowledgeBase,
        hurdles: Hurdles,
        cache: ProfitCache,
        *,
        families: Families | None = None,
        same: Families | None = None,
        used_up: Families | None = None,
    ) -> None:
        self.store, self.kb, self.hurdles, self.cache = store, kb, hurdles, cache
        self.families, self.same, self.used_up = families or {}, same or {}, used_up or {}
        self.alphas = B.logged_alphas(store)
        profits, _ = daily_profits(store, cache)
        self.stats = B.Stats({a: p.days for a, p in profits.items() if a in self.alphas})
        self.mixes = B.made_of(self.alphas, self.stats)
        self.created = {a.id: a.created_at for a in store.alphas()}
        self.first_result = store.first_results()
        failed = {
            row.alpha.id for row in store.history() if row.verdict == "failed"
        }  # by BRAIN's own check
        self.good = {
            row.alpha.id
            for row in store.history()
            if row.grade in ("PASS", "CHECK") and row.alpha.id not in failed
        }
        self.good &= store.reserved()

    # ---- ideas -------------------------------------------------------------------------
    def reason_of(self, alpha_id: int) -> str:
        a = self.alphas[alpha_id]
        names = sorted(signal_fields(fields_of(a.core, self.kb), self.kb))
        what = {
            family_name(f, self.families) or label_of(self.kb.fields[f])
            for f in names
            if f in self.kb.fields
        }
        return f"{' and '.join(sorted(what)) or 'price and volume'}, {form_name(a.core)}"

    def ideas(self) -> list[Idea]:
        """The first version of every single signal, in the order of the runs."""
        memory = Memory.load(self.store, self.kb, self.hurdles)
        dead = {o.lineage_id: memory.is_dead(o) for o in memory.outcomes}
        origin = {i.alpha_id: i for i in self.store.ideas()}
        firsts = [
            a
            for a in self.alphas.values()
            if a.single and a.usable and a.id == a.line and a.id in self.first_result
        ]
        usable = usable_when_tested(
            self.store, self.alphas, self.stats, self.hurdles.blend_min_coverage
        )
        out = []
        for a in sorted(firsts, key=lambda a: (self.first_result[a.id], a.id)):
            idea = origin.get(a.id)
            row = Idea(
                a.id,
                (idea.dataset if idea else None) or "?",
                self.reason_of(a.id),
                dead.get(a.line, False),
                False,
                a.sharpe,
            )
            row.usable = a.id in usable
            with as_it_was(self.store.path, self.created[a.id]) as then:
                self._ask(row, a, idea, then)
            out.append(row)
        return out

    def _ask(self, row: Idea, a: B.Tested, idea, then: Store) -> None:
        before: Evidence = load_evidence(then, self.kb, self.hurdles, self.cache)
        row.data_score = dataset_scores(before, [row.dataset])[row.dataset].score
        row.form_score = form_scores(before)[form_name(a.core)].score
        known = Known.load(then, self.kb, self.families, self.used_up, self.same)
        code = self.store.get(a.id).code_inline
        raw = IdeaOut(
            family=idea.family if idea else "quality",
            expression=code,
            economic_intuition="not kept",
        )
        checked = check_idea(raw, self.kb, field_usage(then.alphas(), self.kb), known)
        row.problems = list(checked.problems)
        if fast := too_fast(a.core, self.kb):
            row.problems.append(fast)
        row.points = score(a.core, checked.fields, self.kb, known.context).points

    # ---- blends ------------------------------------------------------------------------
    def blends(self) -> list[Past]:
        """Every blend that was run, judged with the estimates and lists of that moment."""
        out: list[Past] = []
        seen: list[dict] = []
        lists = outside_lists(self.store)
        rows = {b["id"]: b for b in self._rows()}
        marked = self.store.reserved_since()
        for i in sorted(rows, key=lambda i: self.first_result[i]):
            mix, _ = self.mixes[i]
            h, b = self.hurdles, rows[i]
            floors = h.blend_sub_universe_discount, h.blend_tilted_discount
            fit = B.Discounts.fit(seen, *floors)
            est = B.estimate(mix, self.alphas, self.stats)
            others = [
                s for s, at in marked.items() if at < self.created[i] and s in self.stats.index
            ]
            near = max((self.stats.correlation(mix, {s: 1.0}) for s in others), default=None)
            moment = _Moment(est, near, Outside(lists, self.stats, before=i), mix, h)
            kinds = b["moved"], b["reversed"], b["tilted"]

            def allowed(d: B.Discounts = fit, m: _Moment = moment, kinds=kinds, **without) -> bool:
                return m.allowed(d, kinds, **without)

            out.append(
                Past(
                    i,
                    i in self.good,
                    est.sharpe - fit.of(*kinds),
                    b["real_sharpe"],
                    {
                        "discount for any blend": allowed(replace(fit, base=0.0)),
                        "extra discount for another group": allowed(replace(fit, moved=0.0)),
                        "extra discount for a turned part": allowed(replace(fit, reversed=0.0)),
                        "extra discount for a tilted part": allowed(replace(fit, tilted=0.0)),
                        "discount on the sub-universe Sharpe": allowed(
                            replace(fit, sub_universe=0.0)
                        ),
                        "distance to my own alphas": allowed(own=False),
                        "distance to other people's alphas": allowed(others=False),
                    },
                    allowed(),
                )
            )
            seen.append(b)
        return out

    def _rows(self) -> list[dict]:
        check = B.self_check(self.store, self.alphas, self.stats, sorted(self.store.reserved()))
        return check.blends


# ---- the closing rule ----------------------------------------------------------------------
def closed_ideas(
    ideas: Sequence[Idea], key: Callable[[Idea], str], in_a_row: bool = False
) -> tuple[list[Idea], dict[str, int]]:
    """(the ideas that would not have been run, {what was closed: after which alpha}). An idea that
    was not run cannot count for or against its kind."""
    streaks: dict[str, Streak] = {}
    stopped, closed = [], {}
    for i in ideas:
        k = key(i)
        if k in closed:
            stopped.append(i)
        else:
            streak = streaks.setdefault(k, Streak())
            streak.add(i.id, i.dead, in_a_row and i.usable)
            if streak.closed:
                closed[k] = i.id
    return stopped, closed


CLOSING = {
    "3 failed ideas in total, by kind of data (the old rule)": (lambda i: i.dataset, False),
    "3 in a row that no blend can use, by kind of data (now)": (lambda i: i.dataset, True),
    "3 failed ideas in total, by reason": (lambda i: i.reason, False),
}


def tally(items: Sequence, stopped: Callable, good: Callable) -> Tally:
    out = Tally()
    for x in items:
        if stopped(x):
            (out.wrong if good(x) else out.right).append(x.id)
    return out


# ---- in words --------------------------------------------------------------------------------
def _ids(ids: Sequence[int]) -> str:
    return ", ".join(f"#{i}" for i in ids) or "none"


def report(blends: Sequence[Past], ideas: Sequence[Idea]) -> list[str]:
    """What the replay says, one line each."""
    ok, no = [b for b in blends if b.allowed], [b for b in blends if not b.allowed]
    lines = [
        f"{len(blends)} blends, {sum(b.good for b in blends)} good (they passed BRAIN's check).",
        f"The finder's rules allow {len(ok)}, {sum(b.good for b in ok)} of them good, and stop"
        + f" {len(no)}, {sum(b.good for b in no)} of them good: {_ids([b.id for b in no])}.",
    ]
    for rule in blends[0].verdicts if blends else ():
        # only where this one rule decides
        t = tally(blends, lambda b, r=rule: b.verdicts[r] and not b.allowed, lambda b: b.good)
        lines.append(
            f"  {rule}: {t.verdict}. Rightly stopped {_ids(t.right)}, wrongly {_ids(t.wrong)}"
        )
    usable = [i for i in ideas if i.usable]
    lines.append(f"{len(ideas)} ideas, {len(usable)} usable, {sum(i.dead for i in ideas)} failed.")
    both = [i.id for i in usable if i.dead]
    lines.append(f"  Failed but usable, so not dead: {_ids(both)}")
    half = len(ideas) // 2
    for name, label in (
        ("data_score", "score of the kind of data"),
        ("form_score", "score of the form"),
        ("points", "points for the choice of what to test"),
    ):
        order = sorted(ideas, key=lambda i, n=name: -getattr(i, n))
        top, rest = order[:half], order[half:]
        lines.append(
            f"  {label}: usable {sum(i.usable for i in top)} of {len(top)} in the upper half,"
            f" {sum(i.usable for i in rest)} of {len(rest)} in the lower half"
        )
    refused = tally(ideas, lambda i: bool(i.problems), lambda i: i.usable)
    lines.append(
        f"  Checks before a test, as they are now: right for {_ids(refused.right)},"
        f" wrong for {_ids(refused.wrong)}"
    )
    for name, (key, in_a_row) in CLOSING.items():
        stopped, closed = closed_ideas(ideas, key, in_a_row)
        lines.append(
            f"Closed after {name}: {len(closed)} closed, {len(stopped)} later tests not run,"
            f" {_ids([i.id for i in stopped if i.usable])} of them usable"
        )
    return lines
