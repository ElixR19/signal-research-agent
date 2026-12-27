"""New versions of promising signals: which, why, and exactly one change. Invented data."""

import pytest

from research_agent import followups as F
from research_agent.adapt import load_evidence
from research_agent.blends import VERSION_DISCOUNT, chosen_versions, logged_alphas
from research_agent.hurdles import Hurdles
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint
from research_agent.lint.grammar import parse
from research_agent.lint.inliner import resolve
from tests.test_blends import ONE, SIGNALS, Log, profit

FIELDS = {  # name: dataset, our words for it, coverage
    "anl_quarter_x_mean": ("analyst_a", "Cash flow per share, consensus", 0.4),
    "anl_year_x_mean": ("analyst_a", "Cash flow per share, consensus", 0.8),
    "anl_year_x_median": ("analyst_a", "Cash flow per share, consensus", 0.9),
    "close": ("pv_base", "Closing price", 1.0),
    "adv20": ("pv_base", "Average daily dollar volume", 1.0),
    "opt_a": ("option_a", "Implied volatility of calls", 0.9),
}
CHANGE = "ts_decay_linear(ts_delta({} / close, 63), 20)"


@pytest.fixture
def log(tmp_path):
    made = Log(tmp_path)
    for name, (dataset, text, coverage) in FIELDS.items():
        made.kb.fields[name] = FieldRecord(
            name, description=text, dataset=dataset, coverage=coverage
        )
    made.add(ONE.format("ts_mean(news_tone, 60)"), profit(99, 0.1), stocks=3000)  # the widest

    def evidence():
        return load_evidence(made.store, made.kb, Hurdles(), made.cache)

    def follow(n=2, **kw):
        return F.find_follow_ups(made.store, made.kb, Hurdles(), evidence(), n, **kw)

    def run(new, values, **kw):
        """Save the new version as the round does, with a result."""
        store, inline = made.store, new.lint.inlined
        parent = {"parent_id": new.parent, "change_note": new.note}
        store.add_alpha(
            code_original=inline, code_inline=inline, ast_hash=new.lint.ast_hash, **parent
        )
        return made.add(inline, values, **kw)

    made.evidence, made.follow, made.run = evidence, follow, run
    return made


def test_too_few_stocks_takes_the_annual_field(log):
    i = log.add(ONE.format(CHANGE.format("anl_quarter_x_mean")), profit(1, 1.0), stocks=1200)
    (new,) = log.follow()
    assert (new.parent, new.trigger, new.change) == (i, F.THIN, "sibling")
    assert new.lint.inlined == ONE.format(CHANGE.format("anl_year_x_mean"))
    assert "too few stocks" in new.reason and "anl_year_x_mean instead of" in new.reason
    assert new.note.startswith(f"follow-up of #{i}: ")
    # without a coverage in the notes the number of stocks held says enough
    log.kb.fields["anl_quarter_x_mean"].coverage = None
    assert log.follow()[0].change == "sibling"
    # no sibling with 10 points more: no follow-up, and never the median for the mean
    log.kb.fields["anl_year_x_mean"].coverage = 0.45
    assert log.follow() == []


def test_a_single_test_gets_no_other_version(log):
    code = ONE.format(CHANGE.format("anl_quarter_x_mean"))
    log.add(code, profit(1, 1.0), stocks=1200)
    assert log.follow()
    once = Hurdles(one_tests=[("Some theme", code)])
    assert F.find_follow_ups(log.store, log.kb, once, log.evidence(), 2) == []


def test_a_sibling_measures_the_same(log):
    assert F.sibling("anl_quarter_x_mean", log.kb) == "anl_year_x_mean"
    assert F.sibling("anl_year_x_mean", log.kb) is None  # it is the widest already
    log.kb.fields["anl_year_x_mean"].description = "Implied volatility"
    assert F.sibling("anl_quarter_x_mean", log.kb) is None
    assert F._same_but_period("sales_quarterly", "sales_annual")
    assert not F._same_but_period("x_mean", "x_median") and not F._same_but_period("qa_x", "aa_x")


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("ts_mean(opt_a, 20)", "ts_mean(opt_a, 40)"),
        ("-ts_decay_linear(opt_a, 5)", "-ts_decay_linear(opt_a, 10)"),
        ("ts_delta(opt_a, 60)", "ts_decay_linear(ts_delta(opt_a, 60), 5)"),
        ("ts_rank(opt_a, 60)", "ts_decay_linear(ts_rank(opt_a, 60), 20)"),
        ("ts_mean(opt_a, 5) - ts_mean(opt_a, 60)", "ts_mean(opt_a, 10) - ts_mean(opt_a, 60)"),
    ],
)
def test_too_much_trading_doubles_the_smoothing(log, before, after):
    log.add(ONE.format(before), profit(1, 1.0), turnover=0.55)
    (new,) = log.follow()
    assert new.trigger == F.TURNOVER and new.lint.inlined == ONE.format(after)


def test_weak_among_the_largest_stocks_gets_the_liquidity_step(log):
    log.add(ONE.format("ts_mean(opt_a, 20)"), profit(1, 1.0), sub_universe_sharpe=0.1)
    (new,) = log.follow()
    assert new.trigger == F.SUB
    assert new.lint.inlined == ONE.format("rank(ts_mean(opt_a, 20)) * rank(adv20)")


def test_only_weak_gets_the_best_form_it_has_not_used(log):
    log.add(ONE.format("ts_rank(news_tone / close, 250)"), profit(5, 1.1))  # own past did well
    i = log.add(ONE.format("-ts_decay_linear(opt_a, 20)"), profit(1, 0.9))
    new = next(f for f in log.follow(9) if f.parent == i)
    assert (new.trigger, new.change) == (F.WEAK, "form")
    # the sign stays: it is never turned after a result
    assert new.lint.inlined == ONE.format("-ts_rank(ts_mean(opt_a, 20), 250)")


def test_data_that_changes_daily_keeps_its_smoothing(log):
    log.add(ONE.format("ts_rank(opt_a, 250)"), profit(5, 1.1))
    log.kb.fields["rel_x"] = FieldRecord("rel_x", description="Avg return", dataset="pv_links")
    i = log.add(ONE.format("ts_mean(rel_x, 20)"), profit(1, 0.9))
    new = next(f for f in log.follow(9) if f.parent == i)
    assert new.lint.inlined == ONE.format("ts_rank(ts_mean(rel_x, 20), 250)")


def test_who_gets_none(log):
    weak = log.add(ONE.format("ts_mean(opt_a, 20)"), profit(1, 0.5))
    assert log.follow() == []  # Sharpe under 0.6
    strong = log.add(ONE.format("ts_rank(opt_a, 60)"), profit(2, 1.5))
    assert log.follow() == []  # nothing is wrong with it
    fine = log.add(ONE.format(SIGNALS["options"]), profit(3, 0.9))
    assert [f.parent for f in log.follow()] == [fine]
    assert log.follow(used_up={"none": ["opt_gap"]})  # only over a price is it used up
    log.store.use_in_blends(fine, False)  # "Don't use"
    assert log.follow() == []
    log.store.use_in_blends(fine, True)
    log.kb.withheld = {"opt_gap"}
    assert log.follow() == []
    log.kb.withheld = set()
    # it adds nothing to an alpha that is submitted
    copy = log.add(ONE.format("ts_mean(scl_buzz, 60)"), profit(3, 0.9))
    log.store.mark_submitted(copy)
    assert log.follow() == [] and weak < strong


def test_one_fixable_problem_comes_first_then_the_most_added(log):
    a = log.add(ONE.format(SIGNALS["options"]), profit(1, 0.8))
    b = log.add(ONE.format("ts_mean(scl_buzz, 60)"), profit(2, 1.1))
    c = log.add(ONE.format("ts_mean(opt_a, 20)"), profit(3, 0.7), turnover=0.5)
    assert [f.parent for f in log.follow(9)] == [c, b, a]
    assert [f.parent for f in log.follow(1)] == [c]


def test_a_line_stops_when_fixed_and_at_the_third_version(log):
    i = log.add(ONE.format("ts_mean(opt_a, 5)"), profit(1, 1.0), turnover=0.6)
    two = log.run(log.follow()[0], profit(2, 0.95), turnover=0.45)
    alpha = log.store.get(two)
    assert (alpha.parent_id, alpha.version, alpha.lineage_id) == (i, 2, i)
    ev = log.evidence()
    assert "still there" in F.outcome(two, i, F.TURNOVER, ev, log.store, Hurdles())
    three = log.follow()[0]  # still over 40%: once more, on the new version
    assert three.parent == two and "ts_mean(opt_a, 20)" in three.lint.inlined
    last = log.run(three, profit(3, 0.9), turnover=0.5)
    assert log.follow() == [] and log.store.get(last).version == 3


@pytest.mark.parametrize(("sharpe", "stops"), [(0.86, True), (0.80, False)])
def test_fixed_and_85_percent_of_the_strength_is_enough(log, sharpe, stops):
    i = log.add(ONE.format("ts_mean(opt_a, 5)"), profit(1, 1.0), turnover=0.6)
    two = log.run(log.follow()[0], profit(2, sharpe), turnover=0.3)
    ev = log.evidence()
    assert bool(F.stopped(i, ev, log.store, Hurdles())) is stops
    said = F.outcome(two, i, F.TURNOVER, ev, log.store, Hurdles())
    assert ("line stops here" in said) is stops and ("cost too much" in said) is not stops
    assert ev.chosen[i] == (two if stops else i)


# ---- versions in blends -------------------------------------------------------------------
def version(log, parent, code, *a, **kw):
    lr = lint(ONE.format(code), log.kb)
    log.store.add_alpha(
        code_original=code, code_inline=lr.inlined, ast_hash=lr.ast_hash, parent_id=parent
    )
    return log.add(ONE.format(code), *a, **kw)


def test_blends_use_the_latest_usable_version_not_the_best_looking(log):
    one = log.add(ONE.format("ts_mean(opt_a, 5)"), profit(1, 1.3))
    two = version(log, one, "ts_mean(opt_a, 40)", profit(2, 1.2))
    version(log, two, "ts_mean(opt_a, 60)", profit(3, 0.6))  # lost too much
    log.add(ONE.format(SIGNALS["news"]), profit(4, 1.2))
    r = log.find()
    assert two in r.signals and one not in r.signals
    why = {x["id"]: x["why"] for x in r.left_out}
    assert why[one] == f"#{two} is the version of this signal that blends use"
    used = {p["id"] for b in r.blends for p in b.parts}
    assert used & {one, two, two + 1} <= {two}


def test_a_thin_version_gives_way_to_a_wide_one(log):
    one = log.add(ONE.format("ts_mean(opt_a, 5)"), profit(1, 1.3), stocks=1000)
    two = version(log, one, "ts_mean(opt_a, 40)", profit(2, 0.7))
    alphas = logged_alphas(log.store)
    mine = [a for a in alphas.values() if a.line == one]
    assert chosen_versions(mine, 0.6, 3000) == {one: two}


def test_every_other_version_takes_a_bit_off(log):
    one = log.add(ONE.format("ts_mean(opt_a, 5)"), profit(1, 1.3))
    other = log.add(ONE.format(SIGNALS["value"]), profit(4, 1.4))

    def discount():
        found = log.find().blends
        return next(b.estimate.discount for b in found if {p["id"] for p in b.parts} >= {other})

    before = discount()
    version(log, one, "ts_mean(opt_a, 40)", profit(2, 1.25))
    assert discount() == pytest.approx(before + VERSION_DISCOUNT)
    assert resolve(parse(log.store.get(one).code_inline))[0] is not None
