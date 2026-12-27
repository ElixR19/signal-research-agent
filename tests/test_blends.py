"""The blend finder, its self-check and the Submitted mark, on made-up profits."""

import json
import math
import random
from datetime import date, timedelta

import pytest

from research_agent.blends import (
    Stats,
    components,
    find_blends,
    leaves,
    logged_alphas,
    signature,
)
from research_agent.hurdles import Hurdles
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint
from research_agent.lint.grammar import parse
from research_agent.lint.inliner import resolve
from research_agent.outside import Outside, outside_lists
from research_agent.profit import ProfitCache, sharpe_of
from research_agent.results import BrainVerdict, Correlated, SimResult
from research_agent.store import Store
from research_agent.ui.helpers import next_move
from tests.test_brain_cli_ui import GOOD, project  # noqa: F401  (fixture)
from tests.test_panel_dashboard import _save, panel  # noqa: F401  (fixtures)

DAYS = [
    d.isoformat()
    for i in range(5 * 365)
    if (d := date(2019, 1, 1) + timedelta(days=i)).weekday() < 5
]
ONE = "group_neutralize(rank({}), subindustry)"
SIGNALS = {
    "value": "ts_mean(anl_value / cap, 126)",
    "options": "ts_mean(opt_gap, 60)",
    "buzz": "ts_delta(scl_buzz, 5)",
    "news": "ts_mean(news_tone, 20)",
}


def profit(seed, sharpe):
    rnd = random.Random(seed)
    z = [rnd.gauss(0, 1) for _ in DAYS]
    mean = sum(z) / len(z)
    sd = math.sqrt(sum((x - mean) ** 2 for x in z) / (len(z) - 1))
    return [(x - mean) / sd + sharpe / math.sqrt(252) for x in z]


def mixed(*parts):
    return [sum(w * p[t] for w, p in parts) for t in range(len(DAYS))]


class Log:
    def __init__(self, folder):
        self.kb = KnowledgeBase.empty()
        for name, dataset in (
            ("cap", "pv_base"),
            ("anl_value", "analyst_a"),
            ("opt_gap", "option_a"),
            ("scl_buzz", "socialmedia_a"),
            ("news_tone", "news_a"),
        ):
            self.kb.fields[name] = FieldRecord(name, dataset=dataset)
        self.store, self.cache = Store(folder / "a.db"), ProfitCache(folder)

    def add(self, code, values, *, save=True, says=None, stocks=2800, **kw):
        lr = lint(code, self.kb)
        assert lr.ok, lr.errors
        alpha, _ = self.store.add_alpha(
            code_original=code, code_inline=lr.inlined, ast_hash=lr.ast_hash
        )
        brain_id = f"B{alpha.id}"
        raw = json.dumps(
            {
                "source": "BRAIN API",
                "brain_alpha_id": brain_id,
                "is": {"longCount": stocks // 2, "shortCount": stocks // 2},
            },
            separators=(",", ":"),
        )
        numbers = {"turnover": 0.2, "returns": 0.08, "sub_universe_sharpe": 1.0} | kw
        sharpe = says if says is not None else sharpe_of(values)
        self.store.add_result(alpha.id, SimResult(sharpe=sharpe, **numbers), "FAIL", raw_text=raw)
        if save:
            self.save(alpha.id, values)
        return alpha.id

    def save(self, alpha_id, values):
        total, points = 0.0, []
        for d, v in zip(DAYS, values, strict=True):
            total += v
            points.append((d, total))
        self.cache.save(alpha_id, f"B{alpha_id}", points)

    def find(self, **kw):
        return find_blends(self.store, self.kb, Hurdles(), self.cache, **kw)


@pytest.fixture
def log(tmp_path):
    return Log(tmp_path)


@pytest.fixture
def full(log):
    """Four single signals (buzz loses money as written), and two blends that were run."""
    p = {
        k: profit(i, s) for i, (k, s) in enumerate(zip(SIGNALS, (1.6, 1.8, -1.1, 0.9), strict=True))
    }
    log.ids = {k: log.add(ONE.format(SIGNALS[k]), p[k]) for k in SIGNALS}
    log.p = p
    both = "0.5 * rank({}) + 0.5 * rank({})"
    log.ids["value+options"] = log.add(
        ONE.format(both.format(SIGNALS["value"], SIGNALS["options"])),
        mixed((0.5, p["value"]), (0.5, p["options"])),
    )
    log.ids["news+buzz"] = log.add(
        ONE.format(both.format(SIGNALS["news"], "-" + SIGNALS["buzz"])),
        mixed((0.5, p["news"]), (-0.5, p["buzz"])),
    )
    return log


# ---- reading expressions ------------------------------------------------------------------
def core(text):
    return resolve(parse(text))[0]


def test_blends_are_taken_apart():
    nested = core("0.7 * rank(0.5 * rank(a) + 0.5 * rank(b)) + 0.3 * rank(ts_mean(c, 5))")
    assert [w for w, _ in components(nested)] == [0.7, 0.3] and len(leaves(nested)) == 3
    assert components(core("a - b")) == [] and components(core("rank(a) * rank(b)")) == []
    assert signature(core("ts_mean(a, 5)")) == signature(core("-ts_mean(a, 20)"))


# ---- estimates ----------------------------------------------------------------------------
def test_estimates_match_the_real_blend_and_are_checked_against_it(full):
    report = full.find()
    check = report.check
    assert check.trusted and check.sharpe_error == pytest.approx(0, abs=0.02)
    assert {b["id"] for b in check.blends} == {full.ids["value+options"], full.ids["news+buzz"]}
    assert report.signals == [full.ids[k] for k in SIGNALS]
    best = report.blends[0]
    w = {p["id"]: p["weight"] * (-1 if p["reversed"] else 1) for p in best.parts}
    names = {v: k for k, v in full.ids.items()}
    real = mixed(*((x, full.p[names[i]]) for i, x in w.items()))
    assert best.estimate.sharpe == pytest.approx(sharpe_of(real), abs=0.02)
    assert set(best.estimate.yearly) == {"2019", "2020", "2021", "2022", "2023"}


def test_losing_signals_are_reversed_and_the_code_is_ready_to_save(full):
    report = full.find()
    with_buzz = [b for b in report.blends if any(p["id"] == full.ids["buzz"] for p in b.parts)]
    assert with_buzz and all(
        p["reversed"] for b in with_buzz for p in b.parts if p["id"] == full.ids["buzz"]
    )
    for b in report.blends:
        lr = lint(b.code, full.kb)
        assert lr.ok and lr.inlined == b.code and b.code.startswith("group_neutralize(rank(0.")
        assert "-ts_delta(scl_buzz" in b.code or "scl_buzz" not in b.code
        full.store.add_alpha(code_original=b.code, code_inline=b.code, ast_hash=lr.ast_hash)
    shown = {b.code for b in report.blends}
    assert not shown & {b.code for b in full.find().blends}  # saved ones are not shown again


def test_blends_that_were_run_are_not_suggested_again(full):
    pairs = [{p["id"] for p in b.parts} for b in full.find(show=50).blends]
    ids = full.ids
    assert {ids["value"], ids["options"]} not in pairs and {ids["news"], ids["buzz"]} not in pairs
    assert pairs and full.find().already_run == 2


def test_turnover_is_that_of_the_fastest_part(log):
    log.add(ONE.format(SIGNALS["value"]), profit(1, 1.5), turnover=0.05)
    log.add(ONE.format(SIGNALS["buzz"]), profit(2, 1.2), turnover=0.48, sub_universe_sharpe=0.1)
    (b,) = log.find().blends
    assert b.estimate.turnover == 0.48
    assert any("#2 did poorly on the most liquid" in w for w in b.warnings)


def test_close_signals_and_shared_data_are_never_paired(log):
    p = profit(1, 1.5)
    log.add(ONE.format(SIGNALS["value"]), p)
    q = profit(2, 1.2)
    log.add(ONE.format("ts_delta(anl_value, 63)"), q)  # the same data
    log.add(ONE.format(SIGNALS["news"]), mixed((0.7, p), (0.7, q)))  # moves like both
    assert log.find().blends == []


# ---- submitted alphas ------------------------------------------------------------------------
def test_blends_near_a_submitted_alpha_are_left_out(full):
    assert "No alpha is marked as submitted" in full.find().notes[0]
    full.store.mark_submitted(full.ids["value+options"])
    report = full.find(show=50)
    assert report.submitted == [full.ids["value+options"]] and report.too_close
    assert report.blends and not report.notes
    assert all(b.closest_submitted["correlation"] < 0.65 for b in report.blends)
    full.store.mark_submitted(full.ids["value+options"], False)
    assert full.store.submitted() == {}


# ---- other people's alphas -------------------------------------------------------------------
def with_list(log, values, name, others, **kw):
    """A signal whose result lists these alphas of others; they are given as daily profits."""
    correlated = [
        Correlated(id=k, correlation=correlation(values, p), sharpe=s)
        for k, (p, s) in others.items()
    ]
    return log.add(ONE.format(SIGNALS[name]), values, correlated=correlated, **kw)


def correlation(a, b):
    n, ma, mb = len(a), sum(a) / len(a), sum(b) / len(b)
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / n
    va, vb = sum((x - ma) ** 2 for x in a) / n, sum((y - mb) ** 2 for y in b) / n
    return cov / math.sqrt(va * vb)


def test_a_blend_close_to_someone_elses_alpha_is_left_out(log):
    p, q = profit(1, 1.5), profit(2, 1.4)
    theirs = {"Theirs": (mixed((0.5, p), (0.5, q)), 9.0)}
    a, b = with_list(log, p, "value", theirs), with_list(log, q, "options", theirs)
    stats = Stats({i: dict(zip(DAYS, v, strict=True)) for i, v in ((a, p), (b, q))})
    near, name = Outside(outside_lists(log.store), stats).nearest({a: 0.5, b: 0.5})
    assert name == "Theirs" and near > 0.85  # neither part shows more than about 0.7 alone
    report = log.find()
    assert report.blends == [] and report.too_close_outside == report.tried > 0


def test_a_clearly_weaker_alpha_of_someone_else_is_no_obstacle(log):
    p, q = profit(1, 1.5), profit(2, 1.4)
    theirs = {"Theirs": (mixed((0.5, p), (0.5, q)), 0.8)}
    with_list(log, p, "value", theirs), with_list(log, q, "options", theirs)
    (blend,) = log.find().blends
    assert blend.closest_outside > 0.75 and "someone else" in blend.reason


def test_parts_that_offset_each_other_lower_the_guess(log):
    p, own = profit(1, 1.5), profit(2, 0.2)
    q = mixed((-0.5, p), (1.0, own))  # moves against the first
    a = with_list(log, p, "value", {"Theirs": (mixed((0.8, p), (0.6, profit(3, 0))), 2.0)})
    b = log.add(ONE.format(SIGNALS["options"]), q)
    stats = Stats({i: dict(zip(DAYS, v, strict=True)) for i, v in ((a, p), (b, q))})
    guess = Outside(outside_lists(log.store), stats)
    assert guess.nearest({a: 1.0})[0] > 0.7
    assert guess.nearest({a: 0.5, b: 0.5})[0] < 0.6


def test_the_guess_is_checked_with_what_was_known_before(full):
    assert full.find().check.outside_miss == 0.0  # no lists, nothing to check
    lists = {1: {"X": (0.6, 1.5)}, 9: {"X": (0.1, 1.5), "Y": (0.9, 1.0)}}
    days = {i: dict(zip(DAYS, profit(i, 1), strict=True)) for i in (1, 9)}
    assert list(Outside(lists, Stats(days), before=9).mixes) == ["X"]
    assert set(Outside(lists, Stats(days)).mixes) == {"X", "Y"}


def test_without_the_history_of_a_submitted_alpha_nothing_is_suggested(full):
    other = full.add(ONE.format("ts_mean(news_tone / cap, 60)"), profit(9, 1.4), save=False)
    full.store.mark_submitted(other)
    report = full.find()
    assert report.blends == [] and f"#{other}, which you submitted" in report.problems[0]


# ---- honesty ------------------------------------------------------------------------------
def test_a_history_that_does_not_give_brains_sharpe_is_not_used(log):
    log.add(ONE.format(SIGNALS["value"]), profit(1, 1.5), says=2.9)
    log.add(ONE.format(SIGNALS["news"]), profit(2, 1.5))
    report = log.find()
    assert "BRAIN says 2.90" in report.unused[1] and report.signals == [2]
    assert "At least two" in report.problems[0]


def test_a_miss_that_the_discounts_explain_does_not_stop_the_ranking(full):
    before = full.find().check
    assert before.trusted and before.sharpe_error < 0.05
    for seed, (name, other) in enumerate(
        (("value", "news"), ("options", "news"), ("news", "value"))
    ):
        part = f"rank({SIGNALS[name]}) * rank(adv20)"
        full.add(ONE.format(part), full.p[name])
        planned = sharpe_of(mixed((0.5, full.p[name]), (0.5, full.p[other])))
        code = f"0.5 * rank({part}) + 0.5 * rank({SIGNALS[other]})"
        full.add(ONE.format(code), profit(30 + seed, planned - 1.0))  # all as far off
    check = full.find().check
    assert check.sharpe_error > 0.3 >= check.expected_error and check.trusted


def test_bad_estimates_are_not_used_for_ranking(full):
    for name, weights in (("options", "news"), ("value", "news")):
        code = f"0.5 * rank({SIGNALS[name]}) + 0.5 * rank({SIGNALS[weights]})"
        full.add(ONE.format(code), profit(20 + len(name), 0.2))  # nothing like its parts
    full.store.mark_submitted(full.ids["value+options"])
    report = full.find()
    assert min(report.check.sharpe_error, report.check.expected_error) > 0.3
    assert not report.check.trusted
    near = [b.closest_submitted["correlation"] for b in report.blends]
    assert near == sorted(near)  # least like the submitted one first


def test_correlations_are_compared_with_what_brain_said(full):
    ids = full.ids
    first, second = ids["value"], ids["value+options"]
    row = full.store.results_for(first)[-1]
    result = SimResult.model_validate_json(row.parsed)
    result.self_correlation = 0.40
    result.correlated = [Correlated(id="Other", correlation=0.4, sharpe=1.2)]
    full.store.add_result(first, result, "FAIL", raw_text=row.raw_text)
    full.store.mark_submitted(second)
    assert full.find().check.correlations == []
    full.store.add_submission(
        first, "failed", test="self_correlation", reason="Self-correlation 0.7102 is above 0.7"
    )
    (c,) = full.find().check.correlations
    assert (c["id"], c["other"], c["real"]) == (first, second, 0.7102)
    assert c["estimate"] == pytest.approx(0.71, abs=0.05)
    result.correlated = [Correlated(id=f"B{second}", correlation=0.72, sharpe=2.0)]
    full.store.add_result(first, result, "FAIL", raw_text=row.raw_text)
    assert full.find().check.correlations[0]["real"] == 0.72
    assert BrainVerdict(outcome="passed").reason == ""
    assert logged_alphas(full.store)[first].single


# ---- which signals are used ------------------------------------------------------------------
def test_signals_with_few_stocks_are_left_out(full):
    thin = full.add(ONE.format("ts_mean(news_tone / cap, 60)"), profit(9, 1.4), stocks=660)
    report = full.find()
    assert thin not in report.signals
    (out,) = report.left_out
    assert out["id"] == thin and "only about 660 stocks, against 2,800" in out["why"]
    loose = find_blends(full.store, full.kb, Hurdles(blend_min_coverage=0.2), full.cache)
    assert thin in loose.signals and loose.left_out == []


def test_a_good_signal_with_few_stocks_gets_a_version_with_the_gaps_filled(full):
    code = ONE.format("ts_delta(fnd_sales / cap, 60)")
    full.kb.fields["fnd_sales"] = FieldRecord("fnd_sales", dataset="fundamental_b")
    thin = full.add(code, profit(9, 1.4), stocks=660)
    news = full.add(ONE.format("ts_mean(news_tone / cap, 60)"), profit(10, 1.4), stocks=660)
    out = {x["id"]: x for x in full.find().left_out}
    assert "scores well alone (Sharpe 1.40), but it holds only about 660" in out[thin]["why"]
    assert out[thin]["filled"] == code.replace("fnd_sales", "ts_backfill(fnd_sales, 120)")
    assert out[news]["scores_well"] and out[news]["filled"] is None  # old news is not carried on
    tested = full.add(out[thin]["filled"], profit(11, 1.0), stocks=640)
    again = {x["id"]: x for x in full.find().left_out}[thin]
    assert again["filled"] is None and f"did not help: #{tested} holds 640" in again["why"]


def test_nearly_equal_signals_count_as_one_and_can_be_refused(full):
    options = full.ids["options"]
    twin = full.add(
        ONE.format("-ts_mean(opt_gap / cap, 40)"),
        mixed((-1.0, full.p["options"]), (0.05, profit(30, 0))),
    )
    report = full.find(show=50)
    assert options in report.signals and twin not in report.signals
    assert f"nearly the same signal as #{options}, which is used" in report.left_out[0]["why"]
    full.store.use_in_blends(options, False)
    report = full.find(show=50)
    assert {o["id"]: o["by_user"] for o in report.left_out} == {options: True, twin: False}
    assert not any({options, twin} & {p["id"] for p in b.parts} for b in report.blends)
    full.store.use_in_blends(options)
    assert options in full.find().signals and full.store.not_in_blends() == set()


# ---- the order and the wording ---------------------------------------------------------------
def test_room_on_every_hurdle_comes_before_a_higher_sharpe(full):
    # the strongest signal does badly on liquid stocks, the weaker ones do well
    row = full.store.results_for(full.ids["options"])[-1]
    result = SimResult.model_validate_json(row.parsed)
    result.sub_universe_sharpe = -2.5
    full.store.add_result(full.ids["options"], result, "FAIL", raw_text=row.raw_text)
    row = full.store.results_for(full.ids["buzz"])[-1]
    result = SimResult.model_validate_json(row.parsed)
    result.sub_universe_sharpe = -1.0  # used reversed
    full.store.add_result(full.ids["buzz"], result, "FAIL", raw_text=row.raw_text)
    report = full.find(show=50)
    assert report.check.trusted
    clears = [b.estimate.sub_universe >= b.sub_universe_needed for b in report.blends]
    assert True in clears and False in clears and clears == sorted(clears, reverse=True)
    first, weak = report.blends[0], report.blends[clears.index(False)]
    assert first.estimate.sharpe < max(b.estimate.sharpe for b in report.blends)
    assert any("may fail the sub-universe test: the rough guide" in w for w in weak.warnings)


def test_five_percent_steps_only_for_pairs(full):
    full.store.mark_submitted(full.ids["value+options"])
    fine = {
        len(b.parts)
        for b in full.find(show=50).blends
        if any(round(p["weight"] * 100) % 10 for p in b.parts)
    }
    assert fine <= {2}
    pairs = 4 * 5 + 3 * 2  # four pairs not run yet, five weights each; three pairs, two more
    triples = 4 * 3
    assert full.find().tried == pairs + triples


def test_one_signal_is_in_at_most_three_suggestions(log):
    # the first is unlike the other five, which are too much alike for a blend of their own
    common, values = profit(40, 1.0), [profit(41, 1.5)]
    values += [mixed((0.8, common), (0.6, profit(42 + i, 1.0))) for i in range(5)]
    ids = []
    for i, daily in enumerate(values):
        name = f"made_up_{i}"
        log.kb.fields[name] = FieldRecord(name, dataset="analyst_a")
        ids.append(log.add(ONE.format(f"ts_mean({name}, 60)"), daily))
    blends = log.find().blends
    assert [ids[0] in [part["id"] for part in b.parts] for b in blends] == [True] * 3


def test_a_blend_that_is_mostly_one_signal_says_so(log):
    log.add(ONE.format(SIGNALS["value"]), profit(1, 1.5))
    log.add(ONE.format(SIGNALS["news"]), [5 * v for v in profit(2, 1.5)])
    (b,) = log.find().blends
    assert any(w.startswith("#2 brings ") and "mostly one signal" in w for w in b.warnings)


def test_a_part_tested_in_another_group_is_pointed_out(log):
    log.add(ONE.format(SIGNALS["value"]), profit(1, 1.5))
    log.add(ONE.format(SIGNALS["news"]).replace("subindustry", "sector"), profit(2, 1.0))
    (b,) = log.find().blends
    group = b.code.rsplit(", ", 1)[1].rstrip(")")
    other, tested = (2, "sector") if group == "subindustry" else (1, "subindustry")
    assert any(w.startswith(f"#{other} was tested within {tested}, but") for w in b.warnings)


def test_the_last_real_blends_show_which_way_the_estimate_misses(full):
    assert full.find().check.recent_bias is None  # two are too few
    code = f"0.5 * rank({SIGNALS['value']}) + 0.5 * rank({SIGNALS['news']})"
    values = mixed((0.5, full.p["value"]), (0.5, full.p["news"]))
    # no history of the blend itself is needed, only of its parts
    full.add(ONE.format(code), values, save=False, says=sharpe_of(values) - 0.6)
    assert full.find().check.recent_bias == pytest.approx(0.2, abs=0.02)


def test_the_last_year_is_judged_alone(log):
    p, q = profit(1, 2.0), profit(2, 2.0)
    last = [i for i, d in enumerate(DAYS) if d.startswith("2023")]
    for i in last:  # a lost last year
        p[i] -= 0.2
        q[i] -= 0.2
    log.add(ONE.format(SIGNALS["value"]), p)
    log.add(ONE.format(SIGNALS["news"]), q)
    (b,) = log.find().blends
    assert f"In 2023 alone the estimated Sharpe is {b.estimate.yearly['2023']:.2f}" in b.reason
    assert "clearly weaker than" in b.reason and "held up" not in b.reason
    assert "The tightest hurdle is" in b.reason


# ---- the panel -------------------------------------------------------------------------------
def test_submitted_is_set_by_hand_and_apart_from_the_check(panel):  # noqa: F811
    alpha = _save(panel, GOOD).json()["id"]
    url = f"/api/alphas/{alpha}/submitted"
    assert panel.post(url, json={}).status_code == 422
    panel.store.add_result(alpha, SimResult(sharpe=1.5), "PASS")
    panel.post(f"/api/alphas/{alpha}/submission", json={"outcome": "passed"})
    assert panel.get(f"/api/alphas/{alpha}/latest").json()["submitted"] is False
    assert panel.get(f"/api/alphas/{alpha}/latest").json()["next"]["title"] == "Submit it on BRAIN"
    assert "then mark it here" in panel.get("/api/overview").json()["next"]["text"]
    d = panel.post(url, json={}).json()
    assert d["submitted"] is True and d["verdict"]["outcome"] == "passed"
    assert d["next"]["kind"] == "done"
    assert panel.get("/api/history").json()["rows"][0]["submitted"] is True
    assert panel.post(url, json={"submitted": False}).json()["submitted"] is False
    assert panel.post("/api/alphas/99/submitted", json={}).status_code == 404
    assert panel.fake.requests == []


def test_blends_and_themes_reach_the_page(panel):  # noqa: F811
    d = panel.get("/api/blends").json()
    assert d["blends"] == [] and d["problems"] and d["check"]["trusted"] is False
    d = panel.get("/api/themes").json()
    assert (
        d["path"] == "private/idea_themes.md"
        and len(d["themes"]) == 3
        and "general examples" in d["note"]
    )


def test_blend_use_is_set_from_the_page(panel):  # noqa: F811
    alpha = _save(panel, GOOD).json()["id"]
    url = f"/api/alphas/{alpha}/blend-use"
    assert "pool" in panel.post(url, json={"use": False}).json()
    assert panel.store.not_in_blends() == {alpha}
    panel.post(url, json={"use": True})
    assert panel.store.not_in_blends() == set()
    assert panel.post(url, json={}).status_code == 422
    assert panel.post("/api/alphas/99/blend-use", json={"use": False}).status_code == 404


def test_a_round_of_old_blends_is_not_the_next_step(panel):  # noqa: F811
    def idea(code):
        alpha, _ = panel.store.add_alpha(code_original=code, code_inline=code, ast_hash=code)
        panel.store.add_idea(
            alpha.id,
            round_id="r1",
            family="value",
            dataset=None,
            horizon=None,
            fields=[],
            model=None,
        )

    idea(ONE.format("0.5 * rank(ts_mean(close, 5)) + 0.5 * rank(ts_mean(volume, 5))"))
    assert panel.get("/api/overview").json()["next"]["button"] == "Find signals"
    idea(ONE.format("ts_mean(volume, 5)"))
    assert "Test the 1 new signal of" in panel.get("/api/overview").json()["next"]["text"]


def test_the_next_step_follows_the_loop():
    row = {"id": 1, "sharpe": 1.5, "grade": "PASS", "verdict": None, "submitted": False}
    steps = [
        next_move([row], [], 0, None),
        next_move([row | {"verdict": "passed"}], [], 0, None, due=1),
        next_move([row | {"submitted": True}], [2, 3], 5, None),
        next_move([row | {"submitted": True}], [], 0, {"blends": [1]}),
        next_move([row | {"submitted": True}, row | {"id": 2, "grade": "FAIL"}], [], 5, None),
        next_move([], [], 0, {"blends": []}),
    ]
    assert [s["button"] for s in steps] == [
        "Open #1",
        "See the plan",
        "Go to the queue",
        "See the blends",
        "Blend signals",
        "Find signals",
    ]
