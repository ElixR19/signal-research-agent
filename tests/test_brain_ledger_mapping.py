"""Daily cap, single flight and limits clamping; mapping BRAIN responses into SimResult."""

import pytest

from research_agent.brain import BrainLimits, Busy, CapReached, Ledger, load_limits
from research_agent.brain.limits import MAX_DAILY_SIMULATIONS
from research_agent.brain.mapping import result_from_alpha, self_correlation_from, yearly_from
from research_agent.evaluate import evaluate
from research_agent.hurdles import Hurdles
from tests.brain_fakes import ALPHA, CORRELATIONS, YEARLY, Clock


# ---- ledger ---------------------------------------------------------------------------------
def test_daily_cap_counts_every_started_run_and_resets_at_utc_midnight(tmp_path):
    clock = Clock(start=1_766_361_600.0 - 3600)  # 23:00 UTC
    ledger = Ledger(tmp_path / "brain.db", clock=clock)
    for ok in (True, False, True):  # failed runs count too
        run = ledger.start(3, alpha_id=1, ast_hash="h")
        ledger.finish(run, ok=ok)
    assert ledger.used_today() == 3
    with pytest.raises(CapReached, match="3 of 3"):
        ledger.start(3, alpha_id=2, ast_hash="h2")
    clock.now += 3600  # midnight UTC
    assert ledger.used_today() == 0
    ledger.start(3, alpha_id=2, ast_hash="h2")


def test_one_simulation_at_a_time_across_processes(tmp_path):
    clock = Clock()
    a = Ledger(tmp_path / "brain.db", clock=clock)
    b = Ledger(tmp_path / "brain.db", clock=clock)  # e.g. the CLI while the panel runs
    run = a.start(50, alpha_id=1, ast_hash="h")
    with pytest.raises(Busy, match="alpha #1"):
        b.start(50, alpha_id=2, ast_hash="h2")
    assert b.running().alpha_id == 1
    a.finish(run, ok=True, brain_alpha_id="AbC123")
    b.start(50, alpha_id=2, ast_hash="h2")
    assert [r.brain_alpha_id for r in a.recent()] == [None, "AbC123"]


def test_crashed_run_stops_blocking_after_the_stale_limit(tmp_path):
    clock = Clock()
    ledger = Ledger(tmp_path / "brain.db", clock=clock)
    ledger.start(50, alpha_id=1, ast_hash="h")
    clock.now += 2 * 3600
    ledger.start(50, alpha_id=2, ast_hash="h2")


def test_private_limits_can_only_tighten(tmp_path):
    (tmp_path / "private").mkdir()
    path = tmp_path / "private" / "brain.toml"
    path.write_text(
        "[brain]\ndaily_cap = 500\npoll_seconds = 1\nmax_retries = 10\n"
        "max_consecutive_errors = 9\nsimulation_timeout_minutes = 600\nbackoff_seconds = 0\n"
    )
    lim = load_limits(tmp_path)
    assert lim.daily_cap == MAX_DAILY_SIMULATIONS == 50
    assert lim.poll_seconds == 5 and lim.max_retries == 3 and lim.max_consecutive_errors == 3
    assert lim.simulation_timeout_minutes == 60 and lim.backoff_seconds == 10
    assert lim.in_flight == 1
    path.write_text("[brain]\ndaily_cap = 10\npoll_seconds = 30\nfetch_yearly = false\n")
    lim = load_limits(tmp_path)
    assert (lim.daily_cap, lim.poll_seconds, lim.fetch_yearly) == (10, 30, False)
    path.write_text("not = [valid")
    assert load_limits(tmp_path) == BrainLimits()


def test_limits_default_without_a_file(tmp_path):
    assert load_limits(tmp_path).daily_cap == 50


# ---- mapping --------------------------------------------------------------------------------
def test_realistic_alpha_response_maps_into_the_results_model():
    r = result_from_alpha(ALPHA, yearly=YEARLY, correlations=CORRELATIONS)
    assert (r.sharpe, r.fitness) == (0.92, 1.04)
    assert r.turnover == pytest.approx(0.284)
    assert r.returns == pytest.approx(0.352) and r.drawdown == pytest.approx(0.41)
    assert r.margin == pytest.approx(25)  # fraction of book -> bps
    assert r.sub_universe_sharpe == -0.3
    assert r.self_correlation == 0.62 and r.correlated_sharpe == 1.31
    assert {c.name for c in r.checks} >= {"LOW_SHARPE", "LOW_SUB_UNIVERSE_SHARPE"}
    sub = next(c for c in r.checks if c.name == "LOW_SUB_UNIVERSE_SHARPE")
    assert (sub.result, sub.limit) == ("FAIL", 0.4)
    assert [y.year for y in r.yearly] == [2019, 2020, 2021, 2022, 2023]
    assert r.yearly[3].sharpe == -0.5 and r.yearly[0].turnover == pytest.approx(0.31)
    assert any("long-only" in w for w in r.warnings)

    ev = evaluate(r, Hurdles())
    assert ev.grade == "FAIL"
    failed = {h.name for h in ev.failed()}
    assert failed == {"sharpe", "sub_universe_sharpe"}


def test_missing_or_odd_shapes_become_warnings_not_crashes():
    r = result_from_alpha({"id": "x"})
    assert r.is_empty() and any("no 'is'" in w for w in r.warnings)
    r = result_from_alpha({"is": {"sharpe": "1.3", "checks": "oops", "turnover": 28.4}})
    assert r.sharpe == 1.3 and r.turnover == pytest.approx(0.284)  # percent-looking value
    assert any("not a list" in w for w in r.warnings)
    r = result_from_alpha(
        {"is": {"sharpe": 1, "checks": [{"bad": 1}, {"name": "X", "result": "ERROR"}]}}
    )
    assert [c.result for c in r.checks] == ["WARNING"]
    assert yearly_from({"records": "x"}) == [] and yearly_from(None) == []
    assert self_correlation_from({}) == (None, None)
    assert self_correlation_from({"records": [], "schema": {"properties": []}}) == (None, None)


def test_self_correlation_without_max_uses_the_table():
    data = {k: v for k, v in CORRELATIONS.items() if k != "max"}
    assert self_correlation_from(data) == (0.62, 1.31)


def test_weight_check_without_a_value_grades_the_hurdle():
    result = result_from_alpha(ALPHA)  # CONCENTRATED_WEIGHT: PASS, no value (the real shape)
    row = evaluate(result).by_name("max_weight")
    assert result.max_weight is None and row.value is None and row.status == "pass"
