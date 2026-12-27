"""What luck alone would show, on made-up markets where the truth is known."""

import math
import random
from datetime import date, timedelta
from statistics import fmean

import pytest

from research_agent.blends import Stats
from research_agent.hurdles import Hurdles
from research_agent.luck import Null, luck_levels, tries_for
from tests.test_research import lab, past  # noqa: F401

DAYS = [(date(2020, 1, 1) + timedelta(days=i)).isoformat() for i in range(700)]


def signals(n, seed=1, copies=0):
    """``n`` unrelated signals without any worth; ``copies`` near-copies of the first."""
    rng = random.Random(seed)
    rows = [[rng.gauss(0, 1) for _ in DAYS] for _ in range(n)]
    rows += [[x + 0.05 * rng.gauss(0, 1) for x in rows[0]] for _ in range(copies)]
    return Stats({i: dict(zip(DAYS, r, strict=True)) for i, r in enumerate(rows)})


def test_the_best_of_unrelated_tries_grows_with_their_number():
    levels = [Null(signals(n), range(n)).levels(150)[0] for n in (3, 12, 30)]
    assert levels[0].typical < levels[1].typical < levels[2].typical
    # a turned signal counts as well, so each one is two tries
    assert levels[2].tries == pytest.approx(60, rel=0.35)
    assert tries_for(0.1) == 1


def test_near_copies_count_as_one():
    alone, copied = Null(signals(5), range(5)), Null(signals(5, copies=15), range(20))
    a, b = alone.levels(200)[0], copied.levels(200)[0]
    assert b.typical == pytest.approx(a.typical, abs=0.1) and b.tries < 20


def test_blending_adds_luck_and_the_same_log_gives_the_same_numbers():
    null = Null(signals(12), range(12))
    one, blend = null.levels(60)
    assert blend.typical > one.typical and null.levels(60)[1] == blend
    assert blend.chance(blend.typical) == pytest.approx(0.43, abs=0.03)
    assert blend.cautious(3.5) > blend.cautious(2.5)
    assert blend.to_dict(0.2)["cautious"] == 0


def test_the_cautious_number_is_nearer_the_truth_than_what_is_shown():
    rng, null = random.Random(5), Null(signals(30), range(30))
    level, shown, cautious = null.levels(80)[1], [], []
    for _ in range(40):
        truth = [0.9 if rng.random() < 0.3 else 0.0 for _ in null.ids]
        best, mix = null.best_blend([a + b for a, b in zip(truth, null.draw(rng), strict=True)])
        pairs = [(i, j, a * b) for i, a in mix.items() for j, b in mix.items()]
        risk = math.sqrt(sum(x * null.corr[i][j] for i, j, x in pairs))
        real = sum(w * truth[i] for i, w in mix.items()) / risk
        shown.append(abs(best - real))
        cautious.append(abs(level.cautious(best) - real))
    assert fmean(cautious) < 0.6 * fmean(shown)


def test_the_page_shows_it_and_the_order_stays(lab):  # noqa: F811
    d = lab.get("/api/blends").json()
    luck = d["luck"]
    assert luck["single"]["typical"] < luck["blend"]["typical"] and luck["signals"] >= 5
    assert d["blends"] and all(0 <= b["luck"]["chance"] <= 1 for b in d["blends"])
    plain = luck_levels(lab.store, lab.cache, Hurdles())
    assert plain["blend"].to_dict() == luck["blend"]
