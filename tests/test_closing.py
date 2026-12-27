"""When a kind of data closes: after 3 dead ideas in a row, and a usable idea is not dead."""

import pytest

from research_agent.adapt import load_evidence
from research_agent.generate import FAMILIES, Memory, plan_round
from research_agent.hurdles import Hurdles
from research_agent.results import SimResult
from research_agent.ui.helpers import overview
from tests.test_blends import ONE, Log, mixed, profit


@pytest.fixture
def log(tmp_path):
    return Log(tmp_path)


def idea(log, days, sharpe, values=None, dataset="option_a", **kw):
    """A failed idea on option data; its profit is its own unless ``values`` are given."""
    values = values or profit(days, sharpe)
    i = log.add(ONE.format(f"ts_mean(opt_gap, {days})"), values, **kw)
    log.store.add_idea(
        i,
        round_id="r",
        family="sentiment",
        dataset=dataset,
        horizon="short",
        fields=["opt_gap"],
        model=None,
    )
    return i


def plan(log):
    usable = load_evidence(log.store, log.kb, Hurdles(), log.cache).usable
    memory = Memory.load(log.store, log.kb, Hurdles(), usable)
    why = {d: s.why() for d, s in memory.streaks().items()}
    return usable, plan_round(memory, 5).exhausted_datasets, why["option_a"]


def test_three_dead_ideas_in_a_row_close_the_data(log):
    a, b = idea(log, 5, 0.1), idea(log, 6, 0.1)
    usable, closed, why = plan(log)
    assert not usable and closed == [] and why.startswith(f"Open: #{a} and #{b} failed.")
    c = idea(log, 7, 0.1)
    _, closed, why = plan(log)
    assert closed == ["option_a"]
    assert why == f"Closed: #{a}, #{b} and #{c} failed in a row, and no blend can use them."


def test_a_usable_idea_is_not_dead_and_starts_the_count_again(log):
    idea(log, 5, 0.1), idea(log, 6, 0.1)
    good = idea(log, 7, 0.45)  # below what "half working" asks for, and still useful
    assert plan(log) == ({good}, [], f"Open: a blend can use #{good}.")
    x, y = idea(log, 8, 0.1), idea(log, 9, 0.1)
    assert plan(log)[1:] == (
        [],
        f"Open: a blend can use #{good}, and only #{x} and #{y} failed since.",
    )
    idea(log, 10, 0.1)
    assert plan(log)[1] == ["option_a"]
    idea(log, 11, 0.45)  # one of its untried fields worked: open again
    assert plan(log)[1] == []


def test_what_was_usable_when_tested_stays_so_after_its_blend_is_submitted(log):
    good = idea(log, 7, 0.45)
    code = "0.5 * rank(ts_mean(opt_gap, 7)) + 0.5 * rank(ts_mean(news_tone, 20))"
    blend = log.add(ONE.format(code), mixed((0.9, profit(7, 0.45)), (0.1, profit(99, 1.0))))
    log.store.mark_submitted(blend, True)
    found = load_evidence(log.store, log.kb, Hurdles(), log.cache)
    assert found.signals[good].added < 0.4 and good in found.usable


def test_a_copy_and_a_signal_on_few_stocks_are_no_use_to_a_blend(log):
    first = idea(log, 7, 0.45)
    idea(log, 8, 0.45, values=profit(7, 0.45))
    idea(log, 9, 0.45, stocks=300)
    assert plan(log)[0] == {first}


def test_the_order_is_that_of_the_first_results(log):
    good = idea(log, 7, 0.45)
    late = log.store.add_alpha(code_original="x", code_inline="x", ast_hash="x")[0].id
    a, b = idea(log, 8, 0.1), idea(log, 9, 0.1)
    log.store.add_idea(
        late,
        round_id="r",
        family="sentiment",
        dataset="option_a",
        horizon="short",
        fields=[],
        model=None,
    )
    assert plan(log)[2].endswith(f"only #{a} and #{b} failed since.")
    log.store.add_result(late, SimResult(sharpe=0.1, fitness=0.1), "FAIL")  # saved long before
    assert (
        plan(log)[2]
        == f"Closed: #{a}, #{b} and #{late} failed in a row, and no blend can use them."
    )
    assert good not in plan(log)[1]


def test_without_a_history_a_failed_idea_is_dead_until_it_can_be_judged(log):
    values = profit(7, 0.45)
    i = idea(log, 7, 0.45, values=values, save=False)
    assert plan(log)[0] == frozenset() and plan(log)[2].startswith(f"Open: #{i} failed.")
    log.save(i, values)
    assert plan(log)[2] == f"Open: a blend can use #{i}."


def test_neither_a_pass_nor_a_submission_of_a_blend_changes_what_is_closed(log):
    a, b = idea(log, 7, 0.45), idea(log, 8, 0.42)
    x, y = idea(log, 9, 0.1), idea(log, 10, 0.1)
    code = "0.5 * rank(ts_mean(opt_gap, 7)) + 0.5 * rank(ts_mean(opt_gap, 8))"
    blend = log.add(ONE.format(code), mixed((0.5, profit(7, 0.45)), (0.5, profit(8, 0.42))))
    before = plan(log)
    assert before[2].endswith(f"a blend can use #{b}, and only #{x} and #{y} failed since.")
    for step in (
        lambda: log.store.add_submission(blend, "passed"),
        lambda: log.store.mark_submitted(blend),
    ):
        step()
        now = plan(log)
        assert now[0] >= before[0] | {a, b} and now[1:] == before[1:]


def test_a_part_of_a_blend_that_brain_accepted_was_of_use(log):
    weak = idea(log, 7, 0.2)
    other = log.add(ONE.format("ts_mean(news_tone, 20)"), profit(99, 1.5))
    code = "0.5 * rank(ts_mean(opt_gap, 7)) + 0.5 * rank(ts_mean(news_tone, 20))"
    blend = log.add(ONE.format(code), mixed((0.5, profit(7, 0.2)), (0.5, profit(99, 1.5))))
    assert weak not in plan(log)[0]
    log.store.add_submission(blend, "passed")
    assert plan(log)[0] == {weak, other}


def test_everything_that_closes_uses_the_same_count(log):
    for days, sharpe in ((5, 0.1), (6, 0.1), (7, 0.45), (8, 0.1), (9, 0.1)):
        idea(log, days, sharpe)
    usable = load_evidence(log.store, log.kb, Hurdles(), log.cache).usable
    memory = Memory.load(log.store, log.kb, Hurdles(), usable)
    p = plan_round(memory, 5)
    assert not (p.exhausted_families or p.exhausted_datasets or p.exhausted_horizons)
    assert not p.avoid_pairs
    rows = overview(log.store, Hurdles(), FAMILIES, 3, memory)["families"]
    row = next(r for r in rows if r["family"] == "sentiment")
    assert (row["dead"], row["exhausted"]) == (2, False)
