"""Results parser: synthetic pastes in several layouts (no real data)."""

import pytest

from research_agent.results import parse_results, result_from_values

SAME_LINE = """
Sharpe: 1.32
Fitness: 1.10
Turnover: 25.3%
Returns: 12.4%
Drawdown: 6.1%
Margin: 9.8bps
Sub-universe Sharpe: 0.72
Self-correlation: 0.41
"""

CONSECUTIVE = """Sharpe
1.32
Turnover
25.3%

Fitness
1.10
Returns
12.4%
Drawdown
6.1%
Margin
9.8\u2031
"""

HEADER_ROW = "Sharpe\tTurnover\tFitness\tReturns\tDrawdown\tMargin\n1.32\t25.3%\t1.10\t12.4%\t6.1%\t9.8\u2031\n"

YEARLY = """IS Summary
Year\tSharpe\tTurnover\tFitness\tReturns\tDrawdown\tMargin\tLong Count\tShort Count
2019\t1.80\t24.0%\t1.50\t14.0%\t4.0%\t11.0\u2031\t1500\t1490
2020\t1.20\t26.0%\t0.90\t10.0%\t7.0%\t8.0\u2031\t1510\t1480
2021\t\u22120.30\t25.0%\t\u22120.20\t\u22122.0%\t9.0%\t\u22121.0\u2031\t1490\t1500
2022\t0.40\t27.0%\t0.30\t3.0%\t5.0%\t2.0\u2031\t1500\t1500
"""

CHECKS = """
PASS Turnover of 25.30% is above cutoff of 1.00%.
PASS Turnover of 25.30% is below cutoff of 70.00%.
FAIL Sub-universe Sharpe of 0.45 is below cutoff of 0.61.
Sharpe of 1.05 is below cutoff of 1.25.
Fitness of 1.12 is above cutoff of 1.
Self-correlation of 0.82 is above cutoff of 0.7.
"""


def test_same_line_pairs():
    r = parse_results(SAME_LINE)
    assert r.sharpe == 1.32 and r.fitness == 1.10
    assert r.turnover == pytest.approx(0.253)
    assert r.returns == pytest.approx(0.124) and r.drawdown == pytest.approx(0.061)
    assert r.margin == pytest.approx(9.8)
    assert r.sub_universe_sharpe == 0.72 and r.self_correlation == 0.41
    assert r.warnings == []


def test_label_and_value_on_consecutive_lines():
    r = parse_results(CONSECUTIVE)
    assert r.sharpe == 1.32 and r.turnover == pytest.approx(0.253) and r.fitness == 1.10
    assert r.margin == pytest.approx(9.8)
    assert "missing sub universe sharpe" in r.warnings


def test_header_row_then_values():
    r = parse_results(HEADER_ROW)
    assert r.sharpe == 1.32 and r.fitness == 1.10 and r.turnover == pytest.approx(0.253)
    assert r.drawdown == pytest.approx(0.061)


def test_yearly_table_with_unicode_minus():
    r = parse_results(YEARLY)
    assert [y.year for y in r.yearly] == [2019, 2020, 2021, 2022]
    y2021 = r.yearly[2]
    assert y2021.sharpe == -0.30 and y2021.fitness == -0.20
    assert y2021.returns == pytest.approx(-0.02)
    assert r.yearly[0].turnover == pytest.approx(0.24)
    assert r.sharpe is None  # yearly rows never overwrite the summary


def test_check_sentences():
    r = parse_results(CHECKS)
    by = {(c.name.lower(), c.limit): c for c in r.checks}
    assert by[("sub-universe sharpe", 0.61)].result == "FAIL"
    assert by[("sharpe", 1.25)].result == "FAIL"  # inferred: below a min cutoff
    assert by[("fitness", 1.0)].result == "PASS"  # inferred: above a min cutoff
    assert by[("self-correlation", 0.7)].result == "FAIL"
    assert by[("turnover", 0.7)].result == "PASS"
    assert r.sub_universe_sharpe == 0.45 and r.sharpe == 1.05 and r.fitness == 1.12
    assert r.turnover == pytest.approx(0.253) and r.self_correlation == 0.82


def test_inferred_turnover_direction_without_status():
    r = parse_results(
        "Turnover of 74% is above cutoff of 70%.\nTurnover of 0.5% is below cutoff of 1%."
    )
    assert [c.result for c in r.checks] == ["FAIL", "FAIL"]


def test_mixed_layout_first_value_wins():
    text = SAME_LINE + "\n" + YEARLY + "\n" + CHECKS
    r = parse_results(text)
    assert r.sharpe == 1.32  # summary, not the check sentence's 1.05
    assert len(r.yearly) == 4 and len(r.checks) == 6


def test_several_pairs_on_one_line_and_label_space_value():
    r = parse_results("Sharpe: 1.4  Fitness: 1.2  Turnover: 30%\nSub-universe Sharpe  0.9")
    assert (r.sharpe, r.fitness, r.turnover, r.sub_universe_sharpe) == (1.4, 1.2, 0.3, 0.9)


def test_json_input():
    r = parse_results(
        '{"sharpe": 1.3, "fitness": "1.05", "turnover": "24%", "sub_universe_sharpe": 0.7,'
        ' "yearly": [{"year": 2020, "sharpe": 1.1}]}'
    )
    assert r.sharpe == 1.3 and r.fitness == 1.05 and r.turnover == pytest.approx(0.24)
    assert r.sub_universe_sharpe == 0.7 and r.yearly[0].year == 2020


def test_missing_fields_warn():
    r = parse_results("nothing useful here")
    assert r.is_empty()
    assert {"missing sharpe", "missing fitness", "missing turnover"} <= set(r.warnings)


def test_result_from_values_accepts_percent_or_fraction():
    assert result_from_values(turnover=24).turnover == pytest.approx(0.24)
    assert result_from_values(turnover=0.24).turnover == pytest.approx(0.24)
    r = result_from_values(sharpe=1.3, fitness=1.1, turnover=0.2, sub_universe_sharpe=0.7)
    assert r.warnings == []


def test_parses_max_weight_and_correlated_sharpe():
    r = parse_results("Sharpe 1.4\nMax weight: 8%\nCorrelated Sharpe: 1.2\nSelf-correlation 0.75")
    assert r.max_weight == 0.08 and r.correlated_sharpe == 1.2 and r.self_correlation == 0.75
    r = parse_results("FAIL Weight concentration of 12% is above cutoff of 10%")
    assert r.max_weight == 0.12 and r.checks[0].result == "FAIL"
