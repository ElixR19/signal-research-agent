"""One repair for a blend that missed a single hurdle by a little: a part swapped or a fourth added."""

from types import SimpleNamespace

import pytest

from research_agent import blends
from research_agent.blends import Stats, estimate, logged_alphas, missed_once
from research_agent.hurdles import Hurdles
from research_agent.knowledge.parser import FieldRecord
from research_agent.profit import daily_profits
from research_agent.research import Research
from tests.test_blends import ONE, SIGNALS, Log, mixed, profit

TILT = "rank(ts_mean(opt_gap, 60)) * rank(cap)"


@pytest.fixture
def log(tmp_path):
    """value + options was run and did poorly among the liquid stocks, because of options."""
    log = Log(tmp_path)
    codes = SIGNALS | {"options tilted": TILT.replace("cap", "adv20")}
    log.kb.fields["adv20"] = log.kb.fields["cap"]
    wanted = {"value": 1.6, "options": 1.8, "buzz": 0.4, "news": 1.5, "options tilted": 1.7}
    log.p = {k: profit(i, s) for i, (k, s) in enumerate(wanted.items())}
    sub = {"options": 0.1, "buzz": 0.1}
    log.ids = {
        k: log.add(ONE.format(codes[k]), log.p[k], sub_universe_sharpe=sub.get(k, 1.2), fitness=1.1)
        for k in wanted
    }
    return log


def run(log, a, b, **kw):
    code = f"0.4 * rank({SIGNALS[a]}) + 0.6 * rank({SIGNALS[b]})"
    values = mixed((0.4, log.p[a]), (0.6, log.p[b]))
    return log.add(ONE.format(code), values, **({"fitness": 1.6} | kw))


def test_only_one_hurdle_missed_by_a_little_counts(log):
    miss = run(log, "value", "options", sub_universe_sharpe=0.85)
    assert missed_once(log.store, miss, Hurdles()).name == "sub_universe_sharpe"
    far = run(log, "options", "news", sub_universe_sharpe=0.1)
    two = run(log, "value", "news", sub_universe_sharpe=0.85, fitness=0.9)
    for other in (far, two, log.ids["value"] + 100):
        assert missed_once(log.store, other, Hurdles()) is None
    assert log.find(repair=two).blends == [] and log.find(repair=two).problems


def test_one_part_changes_and_the_weights_stay(log):
    run(log, "options", "buzz", sub_universe_sharpe=1.2)  # so that the estimates can be judged
    miss = run(log, "value", "options", sub_universe_sharpe=0.85)
    found = log.find(repair=miss).blends
    assert found and all(b.change_note.startswith(f"repair of #{miss}: ") for b in found)
    old = {log.ids["value"]: 0.4, log.ids["options"]: 0.6}
    for b in found:
        new = {p["id"]: p["weight"] for p in b.parts}
        kept = set(new) & set(old)
        assert len(kept) == 1 and sorted(new.values()) == [0.4, 0.6]
        assert all(new[i] == old[i] for i in kept)
        # the part that was weak among the liquid stocks is the one that goes
        assert log.ids["options"] not in new
    assert log.ids["options tilted"] in {i for b in found for i in (p["id"] for p in b.parts)}


def test_what_does_not_make_up_for_the_miss_is_not_proposed(log):
    miss = run(log, "value", "news", sub_universe_sharpe=0.85)
    # options are worse among the liquid stocks and buzz too, so neither can repair it
    names = {i for b in log.find(repair=miss).blends for i in (p["id"] for p in b.parts)}
    assert not names & {log.ids["options"], log.ids["buzz"]}


# ---- a fourth part ---------------------------------------------------------------------------
THREE = (("value", 0.4), ("options", 0.3), ("news", 0.3))
NEW = {"links": "ts_mean(link_ret, 40)"}


def three_parts(tmp_path, links=1.6, links_sub=1.4, parts=THREE, returns=0.1, **result):
    """A blend that was run and missed by a little, and one more tested signal: ``links``."""
    log = Log(tmp_path)
    log.kb.fields["link_ret"] = FieldRecord("link_ret", dataset="pv_links")
    codes = SIGNALS | NEW
    wanted = {"value": 1.3, "options": 1.2, "news": 1.2, "links": links}
    log.p = {k: profit(i, s) for i, (k, s) in enumerate(wanted.items())}
    log.ids = {
        k: log.add(
            ONE.format(codes[k]),
            log.p[k],
            sub_universe_sharpe=links_sub if k == "links" else 0.6,
            fitness=1.0,
            returns=0.1 if k == "links" else returns,
        )
        for k in wanted
    }
    for a, b in (("value", "options"), ("value", "news")):  # so that the estimates can be judged
        code = f"0.5 * rank({codes[a]}) + 0.5 * rank({codes[b]})"
        values = mixed((0.5, log.p[a]), (0.5, log.p[b]))
        log.add(ONE.format(code), values, sub_universe_sharpe=0.8, fitness=0.5)
    code = " + ".join(f"{w} * rank({codes[k]})" for k, w in parts)
    numbers = {"sub_universe_sharpe": 0.84, "fitness": 1.6} | result
    log.miss = log.add(ONE.format(code), mixed(*((w, log.p[k]) for k, w in parts)), **numbers)
    return log


def fourths(log):
    return [b for b in log.find(repair=log.miss).blends if len(b.parts) == 4]


def test_a_blend_of_three_may_get_a_fourth_part(tmp_path):
    log = three_parts(tmp_path)
    assert missed_once(log.store, log.miss, Hurdles()).name == "sub_universe_sharpe"
    (found,) = fourths(log)
    new = {p["id"]: p["weight"] for p in found.parts}
    # the heaviest keeps its place
    assert new == {log.ids[k]: 0.4 if k == "value" else 0.2 for k in log.ids}
    assert found.change_note.startswith(f"repair of #{log.miss}: 40% #{log.ids['value']}")
    assert f"#{log.ids['links']} is a fourth part" in found.reason and found.room > 0


def test_the_fourth_part_has_to_be_enough_at_half_of_what_it_showed(tmp_path, monkeypatch):
    """Good enough at its full worth is not enough: that is where luck gets in."""
    log = three_parts(tmp_path, links_sub=1.15)
    assert fourths(log) == []
    monkeypatch.setattr(blends, "FOURTH_WORTH", 1.0)
    assert len(fourths(log)) == 1


def test_at_half_worth_the_other_hurdles_count_too(tmp_path, monkeypatch):
    """The miss is made up for, but Fitness then rests on the new part."""
    log = three_parts(tmp_path, returns=0.005)
    assert fourths(log) == []
    monkeypatch.setattr(blends, "FOURTH_WORTH", 1.0)
    assert len(fourths(log)) == 1


def test_half_worth_lowers_the_profit_and_not_the_risk(tmp_path):
    log = three_parts(tmp_path)
    alphas, (profits, _) = logged_alphas(log.store), daily_profits(log.store, log.cache)
    stats, new = Stats({a: p.days for a, p in profits.items()}), log.ids["links"]
    mix = {log.ids[k]: 0.4 if k == "value" else 0.2 for k in log.ids}
    full, half, none = (estimate(mix, alphas, stats, {new: x}) for x in (1.0, 0.5, 0.0))
    assert full == estimate(mix, alphas, stats)
    for name in ("sharpe", "recent", "returns", "sub_universe"):
        a, b, c = (getattr(x, name) for x in (full, half, none))
        assert a > b > c and b == pytest.approx((a + c) / 2)
    assert half.turnover == full.turnover


@pytest.mark.parametrize(
    "case",
    [
        # the finder has tried every blend of three itself
        {"parts": (("options", 0.4), ("news", 0.6)), "sub_universe_sharpe": 0.62},
        {"sub_universe_sharpe": 1.2, "max_weight": 0.12},  # nothing here can estimate that
        {"links": 0.2},  # too weak to be a part
    ],
)
def test_no_fourth_part(tmp_path, case):
    log = three_parts(tmp_path, **case)
    assert missed_once(log.store, log.miss, Hurdles()) is not None
    assert fourths(log) == []


@pytest.mark.parametrize(("code", "allowed"), [("link_ret_2", 1), ("news_tone * link_ret_2", 0)])
def test_the_fourth_part_brings_its_own_data(tmp_path, code, allowed):
    log = three_parts(tmp_path)
    log.kb.fields["link_ret_2"] = FieldRecord("link_ret_2", dataset="pv_links")
    log.store.use_in_blends(log.ids["links"], False)
    numbers = {"sub_universe_sharpe": 1.4, "fitness": 1.0, "returns": 0.1}
    log.add(ONE.format(f"ts_mean({code}, 40)"), profit(9, 1.6), **numbers)
    assert len(fourths(log)) == allowed  # news is in the blend already


# ---- in a round ------------------------------------------------------------------------------
def a_round(rows, room=0.05, left=3, trusted=True):
    """A round whose own blends are done, with fakes around it."""
    r = Research.__new__(Research)
    asked, ran, saved = [], [], []
    best = SimpleNamespace(
        room=room,
        estimate=SimpleNamespace(expected=1.8),
        tightest="Sharpe",
        parts=[{"id": 1, "weight": 0.4, "reversed": False}],
    )

    def repair(alpha_id, avoid):
        asked.append(alpha_id)
        return SimpleNamespace(blends=[best], check=SimpleNamespace(trusted=trusted))

    r.tools = SimpleNamespace(repair=repair, save_blend=lambda b: saved.append(b) or 99)
    r._state = {"results": rows, "untested": []}
    r._now, r._go_on, r._left = "", lambda: None, lambda: left
    r.lines = []
    r._line = lambda *a, **k: r.lines.append(a)
    r._simulate = lambda step, alpha_id, *a: ran.append(alpha_id)
    return r, asked, ran


def row(i, what="blend", missed=("Fitness",), near=True):
    return {"id": i, "what": what, "missed": list(missed), "near": near}


def test_a_round_repairs_at_most_one_blend():
    rows = [
        row(1),
        row(2),
        row(3, what="idea"),
        row(4, missed=("Fitness", "Sharpe")),
        row(5, near=False),
    ]
    r, asked, ran = a_round(rows)
    assert r._repair({}, {}) == 1 and asked == [1, 2] and ran == [99]


def test_the_round_says_when_the_repair_is_a_fourth_part():
    r, _, ran = a_round([row(1)])
    assert r._repair({}, {}) == 1 and "fourth part" not in str(r.lines)
    r, _, ran = a_round([row(1)])
    part = {"id": 1, "weight": 0.2, "reversed": False}
    r.tools.repair(1, {}).blends[0].parts = [part] * 4
    assert r._repair({}, {}) == 1 and ran == [99]
    assert "the fourth part still helps enough at half of what it showed" in str(r.lines)


@pytest.mark.parametrize("how", [{"room": -0.01}, {"left": 0}, {"trusted": False}])
def test_no_run_without_room_a_run_or_trusted_estimates(how):
    r, _, ran = a_round([row(1)], **how)
    assert r._repair({}, {}) == 0 and ran == []
