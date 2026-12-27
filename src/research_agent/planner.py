"""The order in which alphas that passed BRAIN's check get submitted, by hand and on BRAIN's site.

Everything here is worked out from the log and the saved profit histories. Nothing is sent anywhere
and nothing is submitted.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from research_agent.blends import CORRELATION_MARGIN, Stats
from research_agent.hurdles import Hurdles
from research_agent.profit import ProfitCache, brain_ids, daily_profits
from research_agent.results import SimResult
from research_agent.store import Store

DAY_ZONE = ZoneInfo("America/New_York")  # BRAIN's day of submissions starts at midnight there
HOME = ZoneInfo("Europe/London")
MOST_A_DAY = 2


def brain_day(moment: datetime) -> date:
    moment = moment if moment.tzinfo else moment.replace(tzinfo=UTC)
    return moment.astimezone(DAY_ZONE).date()


def day_starts(day: date) -> str:
    """When that day starts in the UK, e.g. 05:00."""
    start = datetime(day.year, day.month, day.day, tzinfo=DAY_ZONE)
    return f"{start.astimezone(HOME):%H:%M}"


def weakest(result: SimResult) -> tuple[int, float] | None:
    years = [(y.sharpe, y.year) for y in result.yearly if y.sharpe is not None]
    return (min(years)[1], min(years)[0]) if years else None


def rating(result: SimResult) -> float:
    """Better alphas first; one with a year below a Sharpe of 1 loses half of what is missing."""
    low = weakest(result)
    penalty = 0.5 * max(0.0, 1 - low[1]) if low else 0.0
    return ((result.sharpe or 0) + (result.fitness or 0)) / 2 - penalty


class Pairs:
    """How alike the daily profits of two alphas are, and whether one keeps the other out."""

    def __init__(self, stats: Stats | None, results: dict[int, SimResult], h: Hurdles) -> None:
        self.stats, self.results, self.h = stats, results, h

    def __call__(self, a: int, b: int) -> float | None:
        if self.stats is None or not {a, b} <= self.stats.index.keys():
            return None
        return self.stats.correlation({a: 1.0}, {b: 1.0})

    def closest(self, a: int, others: Iterable[int]) -> tuple[int, float] | None:
        known = [(c, b) for b in others if b != a and (c := self(a, b)) is not None]
        return (max(known)[1], max(known)[0]) if known else None

    def blocks(self, first: int, then: int) -> bool:
        """Whether ``then`` fails BRAIN's self-correlation test once ``first`` is submitted."""
        c = self(first, then)
        if c is None or c < self.h.self_correlation_max:
            return False
        mine, theirs = self.results[then].sharpe, self.results[first].sharpe
        return not (mine and theirs and mine >= self.h.self_corr_sharpe_ratio * theirs)

    def close(self, a: int, b: int) -> bool:
        c = self(a, b)
        limit = self.h.self_correlation_max
        return c is not None and limit - CORRELATION_MARGIN <= c < limit


def suggested(waiting: Collection[int], results: dict[int, SimResult], pairs: Pairs) -> list[int]:
    """The best first. One that is at or near the limit with a better one goes to the end."""
    order = sorted(waiting, key=lambda a: (-rating(results[a]), a))
    front: list[int] = []
    back: list[int] = []
    for a in order:
        risky = any(pairs.blocks(b, a) or pairs.close(b, a) for b in front)
        (back if risky else front).append(a)
    return front + back


def _warnings(a: int, before: list[int], done: Collection[int], after: list[int], pairs: Pairs):
    out = []
    for b in done:
        if pairs.blocks(b, a):
            out.append(f"Too close to #{b}, which is submitted already ({pairs(a, b):.2f}).")
        elif pairs.close(a, b):
            out.append(f"Close to the limit with #{b}, which is submitted ({pairs(a, b):.2f}).")
    for b in before:
        if pairs.blocks(b, a):
            out.append(f"Submitting #{b} first would block this one ({pairs(a, b):.2f}).")
        elif pairs.close(a, b):
            out.append(f"Close to the limit with #{b}, which goes first ({pairs(a, b):.2f}).")
    for b in after:
        if pairs.blocks(a, b):
            turned = "" if pairs.blocks(b, a) else f" Put #{b} first and both can go in."
            out.append(f"Submitting this would block #{b} ({pairs(a, b):.2f}).{turned}")
        elif pairs.close(a, b):
            out.append(f"Close to the limit with #{b} ({pairs(a, b):.2f}).")
    return out


def order_of(store: Store, pairs: Pairs, results: dict[int, SimResult]) -> list[int]:
    """The user's order; alphas that came later follow in the suggested one."""
    waiting = store.ready()
    own = [a for a in store.submission_order() if a in waiting]
    return own + suggested(waiting - set(own), results, pairs)


def submission_plan(
    store: Store, cache: ProfitCache, hurdles: Hurdles, now: datetime | None = None
) -> dict:
    now = now or datetime.now(UTC)
    today, marks = brain_day(now), store.submitted()
    waiting, done = store.ready(), sorted(marks)
    results = {a: store.latest_result(a) for a in [*waiting, *done]}
    profits, _ = daily_profits(store, cache)
    mine = {a: p.days for a, p in profits.items() if a in results}
    stats = Stats(mine) if len(mine) > 1 else None
    pairs = Pairs(stats if stats and stats.enough else None, results, hurdles)
    order, per_day = order_of(store, pairs, results), store.submissions_per_day()
    sent = sum(1 for t in marks.values() if brain_day(t) == today)
    ids, rows = brain_ids(store), []
    for i, a in enumerate(order):
        r, low = results[a], weakest(results[a])
        near, other = pairs.closest(a, done), pairs.closest(a, order)
        rows.append(
            {
                "id": a,
                "brain_id": ids.get(a),
                "day": (today + timedelta(days=(sent + i) // per_day)).isoformat(),
                "sharpe": r.sharpe,
                "fitness": r.fitness,
                "weakest": {"year": low[0], "sharpe": low[1]} if low else None,
                "submitted": {"id": near[0], "value": round(near[1], 2)} if near else None,
                "waiting": {"id": other[0], "value": round(other[1], 2)} if other else None,
                "warnings": _warnings(a, order[:i], done, order[i + 1 :], pairs),
            }
        )
    return {
        "today": today.isoformat(),
        "starts": day_starts(today + timedelta(days=1)),
        "per_day": per_day,
        "sent_today": sent,
        "own_order": bool(set(store.submission_order()) & waiting),
        "rows": rows,
        "scores": score_rows(store),
    }


def due_today(plan: dict) -> int | None:
    """The alpha to submit now, or None when today's are in."""
    return next((r["id"] for r in plan["rows"] if r["day"] == plan["today"]), None)


def score_rows(store: Store) -> dict:
    """The user's notes of their score. A score read on one day holds what was submitted on the
    days before, so a gain is shared by the submission days from one note up to the next."""
    days = sorted(brain_day(t) for t in store.submitted().values())
    rows, last = [], None
    for day, score in sorted(store.scores().items()):
        row = {"day": day.isoformat(), "score": score, "gain": None, "days": 0, "per_day": None}
        if last:
            row["gain"] = score - last[1]
            row["days"] = len({d for d in days if last[0] <= d < day})
            row["per_day"] = row["gain"] / row["days"] if row["days"] else None
        rows.append(row)
        last = day, score
    total = sum(r["days"] for r in rows)
    gain = sum(r["gain"] for r in rows if r["days"])
    return {"rows": rows[::-1], "per_day": gain / total if total else None, "days": total}
