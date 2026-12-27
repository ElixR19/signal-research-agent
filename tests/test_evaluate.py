import pytest

from research_agent.evaluate import Hurdles, evaluate
from research_agent.results import Check, SimResult, YearStat


def res(**kw) -> SimResult:
    base = {"sharpe": 1.5, "fitness": 1.2, "turnover": 0.25, "sub_universe_sharpe": 0.8}
    base.update(kw)
    return SimResult(**base)


def test_all_pass_is_pass_even_without_self_corr():
    ev = evaluate(res())
    assert ev.grade == "PASS"
    assert ev.by_name("self_correlation").status == "unknown"
    assert any("self-correlation unknown" in n for n in ev.notes)


def test_margins_and_statuses():
    ev = evaluate(res(sharpe=1.0, turnover=0.8))
    s = ev.by_name("sharpe")
    assert s.status == "fail" and s.margin == pytest.approx(-0.25)
    assert s.relative_miss == pytest.approx(0.2)
    tmax = ev.by_name("turnover_max")
    assert tmax.status == "fail" and tmax.margin == pytest.approx(-0.10)
    assert ev.by_name("turnover_min").status == "pass"


def test_near_miss_one_or_two_small_failures():
    assert evaluate(res(sharpe=1.10)).grade == "NEAR_MISS"  # 12% short
    assert evaluate(res(sharpe=1.10, fitness=0.85)).grade == "NEAR_MISS"


def test_fail_when_far_or_too_many():
    assert evaluate(res(sharpe=0.5)).grade == "FAIL"  # 60% short
    assert evaluate(res(sharpe=1.2, fitness=0.95, turnover=0.72)).grade == "FAIL"


def test_incomplete_when_core_missing_but_nothing_failed():
    assert evaluate(SimResult(sharpe=1.5)).grade == "INCOMPLETE"


def test_self_corr_fail_counts():
    assert evaluate(res(self_correlation=0.75)).grade == "NEAR_MISS"
    assert evaluate(res(self_correlation=0.95)).grade == "FAIL"


def test_custom_hurdles():
    assert evaluate(res(sharpe=1.3), Hurdles(sharpe_min=1.58)).grade == "NEAR_MISS"


def test_preferred_turnover_note():
    ev = evaluate(res(turnover=0.5))
    assert any("preferred" in n for n in ev.notes)


def test_stability_positive_share_and_decay():
    years = [YearStat(year=2016 + i, sharpe=s) for i, s in enumerate([2.0, 1.8, 2.2, 0.5, 0.6])]
    ev = evaluate(res(yearly=years))
    assert ev.stability.years == 5 and ev.stability.positive_share == 1.0
    assert ev.stability.decay


def test_stability_no_decay_and_negative_years():
    years = [YearStat(year=2016 + i, sharpe=s) for i, s in enumerate([1.0, -0.5, 1.2, 1.1])]
    st = evaluate(res(yearly=years)).stability
    assert not st.decay and st.positive_share == 0.75


def test_max_weight_hurdle():
    assert evaluate(res(max_weight=0.05)).by_name("max_weight").status == "pass"
    ev = evaluate(res(max_weight=0.12))
    assert ev.by_name("max_weight").status == "fail" and ev.grade == "NEAR_MISS"
    ev = evaluate(res())
    assert ev.by_name("max_weight").status == "unknown" and ev.grade == "PASS"
    assert any("max weight unknown" in n for n in ev.notes)


def test_self_corr_exception_when_sharpe_beats_correlated_alpha():
    ev = evaluate(res(sharpe=1.5, self_correlation=0.8, correlated_sharpe=1.3))
    assert ev.by_name("self_correlation").status == "check"  # 1.5 >= 1.1 * 1.3, one match known
    assert ev.grade == "CHECK" and any("submission check" in n for n in ev.notes)
    ev = evaluate(res(sharpe=1.5, self_correlation=0.8, correlated_sharpe=1.4))
    assert ev.by_name("self_correlation").status == "fail"  # needs 1.54
    assert any("1.54" in n for n in ev.notes)


def test_missing_core_field_still_incomplete():
    ev = evaluate(SimResult(sharpe=1.5, fitness=1.2, turnover=0.25))
    assert ev.by_name("sub_universe_sharpe").status == "unknown"
    assert ev.grade == "INCOMPLETE"


def test_max_weight_from_brains_own_check_without_a_number():
    def check(result):
        return [Check(name="CONCENTRATED_WEIGHT", result=result)]

    ev = evaluate(res(checks=check("PASS")))
    row = ev.by_name("max_weight")
    assert row.status == "pass" and row.value is None and ev.grade == "PASS"
    assert not any("max weight unknown" in n for n in ev.notes)

    ev = evaluate(res(checks=check("FAIL")))
    assert ev.by_name("max_weight").status == "fail" and ev.by_name("max_weight").value is None
    assert ev.grade == "FAIL"  # size unknown: never a near miss
    assert any("weight test failed" in n for n in ev.notes)

    ev = evaluate(res(checks=check("PENDING")))
    assert ev.by_name("max_weight").status == "unknown"
    # a known number still decides
    assert (
        evaluate(res(max_weight=0.12, checks=check("PASS"))).by_name("max_weight").status == "fail"
    )


@pytest.mark.parametrize(
    ("fitness", "said", "status"),
    [
        (1.00, "PASS", "pass"),  # shown as 1.00, but over it in BRAIN's exact numbers
        (1.00, "FAIL", "fail"),
        (1.00, None, "fail"),  # typed in by hand: not over the limit
        (0.98, "PASS", "fail"),  # not a matter of rounding
        (1.02, "FAIL", "pass"),
    ],
)
def test_brain_decides_when_a_number_sits_on_the_limit(fitness, said, status):
    checks = [Check(name="LOW_FITNESS", result=said)] if said else []
    assert evaluate(res(fitness=fitness, checks=checks)).by_name("fitness").status == status


def test_the_sub_universe_tie_is_settled_too():
    def grade(result):
        checks = [Check(name="LOW_SUB_UNIVERSE_SHARPE", result=result)]
        return evaluate(res(sub_universe_sharpe=0.65, checks=checks)).by_name("sub_universe_sharpe")

    assert grade("PASS").threshold == pytest.approx(0.6495, abs=1e-4)
    assert grade("PASS").status == "pass" and grade("FAIL").status == "fail"
