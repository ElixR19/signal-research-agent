"""The plan of submissions, on invented alphas."""

import math
import random
from datetime import UTC, date, datetime, timedelta

import pytest

from research_agent import planner as P
from research_agent.hurdles import Hurdles
from research_agent.results import SimResult
from research_agent.results.model import YearStat
from tests.test_research import lab, past  # noqa: F401


def result(sharpe, fitness=1.2, low=1.0):
    return SimResult(sharpe=sharpe, fitness=fitness, yearly=[YearStat(year=2020, sharpe=low)])


class Fixed(P.Pairs):
    """Correlations typed in by hand."""

    def __init__(self, table, results):
        self.table, self.results, self.h = table, results, Hurdles()

    def __call__(self, a, b):
        return self.table.get((min(a, b), max(a, b)))


def test_the_best_go_first_and_a_blocked_one_last():
    results = {1: result(2.0), 2: result(1.9), 3: result(1.5), 4: result(2.1, low=-1.0)}
    pairs = Fixed({(1, 2): 0.8, (1, 3): 0.2}, results)
    assert P.suggested(results, results, pairs) == [1, 3, 4, 2]
    assert pairs.blocks(1, 2) and pairs.blocks(2, 1)
    said = P._warnings(1, [], [], [2, 3], pairs)
    assert said == ["Submitting this would block #2 (0.80)."]


def test_a_clearly_better_alpha_is_not_blocked_and_the_page_says_which_way_round():
    results = {1: result(1.5), 2: result(2.0)}
    pairs = Fixed({(1, 2): 0.75}, results)
    assert not pairs.blocks(1, 2) and pairs.blocks(2, 1)
    assert "Put #1 first and both can go in." in P._warnings(2, [], [], [1], pairs)[0]
    assert "would block this one" in P._warnings(1, [2], [], [], pairs)[0]
    assert P._warnings(1, [], [2], [], pairs) == [
        "Too close to #2, which is submitted already (0.75)."
    ]


def test_the_day_starts_at_five_in_the_uk():
    before, after = datetime(2026, 1, 9, 4, 59, tzinfo=UTC), datetime(2026, 1, 9, 5, 0, tzinfo=UTC)
    assert P.brain_day(before) == date(2026, 1, 8) and P.brain_day(after) == date(2026, 1, 9)
    assert P.day_starts(date(2026, 1, 9)) == "05:00" == P.day_starts(date(2026, 7, 9))


def waiting(lab, n=3):  # noqa: F811
    """The newest tested alphas of the invented log, each with a passed check."""
    s, done = lab.store, set(lab.store.submitted())
    ids = [a.id for a in s.alphas() if s.latest_result(a.id) and a.id not in done | s.ready()][-n:]
    for a in ids:
        s.add_submission(a, "passed")
    return s.ready()


def test_the_page_plans_one_a_day_and_moves_on(lab):  # noqa: F811
    ids, calls = waiting(lab), len(lab.brain.requests)
    d = lab.get("/api/submissions").json()
    assert {r["id"] for r in d["rows"]} == ids and d["per_day"] == 1 and not d["own_order"]
    days = [date.fromisoformat(r["day"]) for r in d["rows"]]
    first = date.fromisoformat(d["today"]) + timedelta(days=d["sent_today"])
    assert days == [first + timedelta(days=i) for i in range(len(days))]
    assert all(r["sharpe"] is not None and "warnings" in r for r in d["rows"])

    own = [r["id"] for r in d["rows"]][::-1]
    d = lab.post("/api/submissions/order", json={"order": own, "per_day": 2}).json()
    assert [r["id"] for r in d["rows"]] == own and d["own_order"]
    assert d["rows"][0]["day"] == d["rows"][1]["day"] or d["sent_today"] % 2
    lab.post(f"/api/alphas/{own[0]}/submitted", json={"submitted": True})
    after = lab.get("/api/submissions").json()
    assert [r["id"] for r in after["rows"]] == own[1:]
    assert after["sent_today"] == d["sent_today"] + 1
    assert lab.post("/api/submissions/order", json={"order": [], "per_day": 1}).json()["rows"]
    assert len(lab.brain.requests) == calls  # nothing was asked or sent


@pytest.mark.parametrize("order", [[99999], "twice"])
def test_a_wrong_order_is_refused(lab, order):  # noqa: F811
    a = min(waiting(lab))
    order = [a, a] if order == "twice" else order
    r = lab.post("/api/submissions/order", json={"order": order, "per_day": 1})
    assert r.status_code == 422
    r = lab.post("/api/submissions/order", json={"order": [], "per_day": 3})
    assert r.status_code == 422


def test_the_overview_follows_the_plan(lab):  # noqa: F811
    waiting(lab)
    rows = [r["id"] for r in lab.get("/api/submissions").json()["rows"]]
    lab.post("/api/submissions/order", json={"order": rows[::-1], "per_day": 2})
    d = lab.get("/api/submissions").json()
    due = [r["id"] for r in d["rows"] if r["day"] == d["today"]]
    text = lab.get("/api/overview").json()["next"]["text"]
    assert (f"#{due[0]} on BRAIN today" in text) if due else ("today" not in text)


def test_points_for_each_submission_day(lab):  # noqa: F811
    s = lab.store
    done = {P.brain_day(t) for t in s.submitted().values()}
    first, last = min(done), max(done) + timedelta(days=1)
    lab.post("/api/submissions/score", json={"day": first.isoformat(), "score": 500})
    lab.post("/api/submissions/score", json={"day": last.isoformat(), "score": 9000})
    d = lab.post("/api/submissions/score", json={"day": last.isoformat(), "score": 2500}).json()
    new, old = d["scores"]["rows"]
    assert old["gain"] is None and new["gain"] == 2000 and new["days"] == len(done)
    assert d["scores"]["per_day"] == pytest.approx(2000 / len(done))
    d = lab.post("/api/submissions/score", json={"day": last.isoformat(), "score": None}).json()
    assert len(d["scores"]["rows"]) == 1 and d["scores"]["per_day"] is None


def test_correlations_come_from_the_histories():
    rng = random.Random(3)
    days = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(900)]
    a = [rng.gauss(0, 1) for _ in days]
    b = [0.8 * x + 0.6 * rng.gauss(0, 1) for x in a]
    profits = {
        1: dict(zip(days, a, strict=True)),
        2: dict(zip(days, b, strict=True)),
        3: {d: rng.gauss(0, 1) for d in days},
    }
    results = {i: result(1.5) for i in profits}
    pairs = P.Pairs(P.Stats(profits), results, Hurdles())
    assert math.isclose(pairs(1, 2), 0.8, abs_tol=0.04) and pairs.blocks(1, 2)
    assert pairs.closest(1, [1, 2, 3])[0] == 2 and pairs(1, 9) is None
    assert P.Pairs(None, results, Hurdles()).closest(1, [2]) is None
