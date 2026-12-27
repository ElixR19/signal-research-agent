"""Self-correlation: every matching alpha, BRAIN's own verdict, and blending as the repair."""

import pytest

from research_agent.brain.mapping import correlated_from, result_from_alpha
from research_agent.evaluate import Hurdles, evaluate
from research_agent.generate import Memory, building_blocks
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint
from research_agent.results import BrainVerdict, Check, Correlated, SimResult
from research_agent.store import Store
from research_agent.workflow import diagnose, unrelated_signal
from tests.brain_fakes import ALPHA
from tests.test_brain_cli_ui import GOOD, project  # noqa: F401  (fixture)
from tests.test_panel_dashboard import _save, families_kb, panel  # noqa: F401  (fixtures)

PENDING = Check(name="SELF_CORRELATION", result="PENDING")


def res(*matches, **kw) -> SimResult:
    """Made-up numbers of an alpha that BRAIN refuses after the app called it a pass."""
    base = {"sharpe": 1.75, "fitness": 1.15, "turnover": 0.25, "sub_universe_sharpe": 1.5}
    base |= {"self_correlation": 0.7512, "correlated_sharpe": 1.25, "checks": [PENDING]}
    rows = [Correlated(id=f"A{i}", correlation=c, sharpe=s) for i, (c, s) in enumerate(matches)]
    return SimResult(**(base | kw), correlated=rows)


def row(result):
    return evaluate(result).by_name("self_correlation")


# ---- reading BRAIN's list -------------------------------------------------------------------
def test_every_match_is_kept_with_its_numbers():
    names = ("id", "name", "correlation", "sharpe", "fitness", "returns", "turnover")
    data = {
        "schema": {"properties": [{"name": n} for n in names]},
        "records": [
            ["B", None, 0.41, 2.05, 1.2, 0.05, 0.3],
            ["A", "first", 0.7512, 1.25, 1.05, 0.08, 0.15],
            ["C", "bad row", None, 1, 1, 1, 1],
        ],
        "max": 0.7512,
    }
    top, second = correlated_from(data)
    assert (top.id, top.name, top.correlation, top.sharpe) == ("A", "first", 0.7512, 1.25)
    assert (top.fitness, top.returns, top.turnover) == (1.05, 0.08, 0.15)
    assert (second.id, second.name) == ("B", None)
    result = result_from_alpha(ALPHA, correlations=data)
    assert [c.id for c in result.correlated] == ["A", "B"]
    assert result.self_correlation == 0.7512 and result.correlated_sharpe == 1.25
    assert correlated_from(None) == [] and correlated_from({"records": "x"}) == []


# ---- grading ----------------------------------------------------------------------------------
def test_the_exception_must_hold_against_every_match():
    ev = evaluate(res((0.7512, 1.25), (0.72, 1.70), (0.3, 2.5)))
    assert ev.by_name("self_correlation").status == "fail" and ev.grade == "NEAR_MISS"
    assert any("1.87" in n for n in ev.notes)  # 1.1 x 1.70; the 2.5 is far enough away


def test_over_the_limit_is_never_a_plain_pass_while_brain_is_pending():
    ev = evaluate(res((0.7512, 1.25), (0.72, 1.5), (0.3, 2.5)))
    assert ev.by_name("self_correlation").status == "check" and ev.grade == "CHECK"
    assert ev.failed() == [] and any("all 2 alphas" in n for n in ev.notes)
    assert evaluate(res((0.7512, 1.25), (0.3, 2.5), fitness=0.95)).grade == "NEAR_MISS"


@pytest.mark.parametrize(
    ("result", "why"),
    [
        (res(), "may not be known"),  # results saved before the list was kept
        (res((0.7512, 1.25), (0.72, 1.3)), "cut short"),  # every row is over the limit
        (res((0.72, 1.25), (0.3, 1.0)), "cut short"),  # the closest one is not listed
        (res((0.7512, 1.25), (0.72, None), (0.3, 1.0)), "missing"),
    ],
)
def test_an_incomplete_list_is_not_trusted(result, why):
    ev = evaluate(result)
    assert ev.grade == "CHECK" and any(why in n for n in ev.notes)


def test_under_the_limit_passes_and_says_the_final_check_is_pending():
    ev = evaluate(res((0.5, 3.0), self_correlation=0.5))
    assert ev.grade == "PASS" and any("still pending" in n for n in ev.notes)


def test_brains_own_result_and_the_users_report_settle_it():
    checks = lambda r: [Check(name="SELF_CORRELATION", result=r)]
    assert evaluate(res((0.7512, 1.25), checks=checks("PASS"))).grade == "PASS"
    assert row(res((0.5, 1.0), self_correlation=0.5, checks=checks("FAIL"))).status == "fail"
    assert evaluate(res(verdict=BrainVerdict(outcome="passed"))).grade == "PASS"
    said = BrainVerdict(outcome="failed", test="self_correlation", reason="0.7512 is above 0.7")
    ev = evaluate(res(verdict=said))
    assert ev.grade == "NEAR_MISS" and any("0.7512 is above" in n for n in ev.notes)
    other = evaluate(res(self_correlation=0.2, verdict=BrainVerdict(outcome="failed")))
    assert other.grade == "FAIL"


# ---- the log ----------------------------------------------------------------------------------
def test_an_old_pass_is_shown_as_unsettled_without_changing_the_row(tmp_path):
    store = Store(tmp_path / "a.db")
    alpha, _ = store.add_alpha(code_original="x", code_inline="x", ast_hash="x")
    store.add_result(alpha.id, res(), "PASS")
    assert store.history()[0].grade == "CHECK" and store.lineage_outcomes()[0].grades == ["CHECK"]
    assert store.lineage_outcomes()[0].worked
    store.add_submission(alpha.id, "failed", test="self_correlation", reason=" too close ")
    assert store.history()[0].grade == "NEAR_MISS"
    assert store.latest_result(alpha.id).verdict.reason == "too close"
    saved = store.results()[0]
    assert saved.grade == "PASS" and '"verdict":null' in saved.parsed  # the row is as it was
    store.add_result(alpha.id, res(self_correlation=0.5), "PASS")  # simulated again
    assert store.latest_result(alpha.id).verdict is None and store.history()[0].grade == "PASS"


# ---- the panel --------------------------------------------------------------------------------
def test_panel_shows_the_matches_and_records_the_verdict(panel):  # noqa: F811
    alpha = _save(panel, GOOD).json()["id"]
    url = f"/api/alphas/{alpha}/submission"
    assert panel.post(url, json={"outcome": "passed"}).status_code == 422  # no result yet
    panel.store.add_result(alpha, res((0.7512, 1.25), (0.3, 1.0)), "CHECK")
    d = panel.get(f"/api/alphas/{alpha}/latest").json()
    assert d["evaluation"]["grade"] == "CHECK" and d["next"]["kind"] == "check"
    first, second = d["correlated"]
    assert first["over"] and first["needed"] == pytest.approx(1.375) and not second["over"]
    assert first["url"].endswith("/alpha/A0") and d["verdict"] is None
    assert panel.get("/api/overview").json()["kpis"]["to_check"] == 1

    sent = len(panel.fake.requests)
    body = {"outcome": "failed", "test": "self_correlation", "reason": "above cutoff"}
    d = panel.post(url, json=body).json()
    assert d["verdict"] == body and d["evaluation"]["grade"] == "NEAR_MISS"
    assert d["next"]["kind"] == "fix" and d["plan"]["candidates"][0]["rung"] == "blend"
    assert panel.get("/api/history").json()["rows"][0]["grade"] == "NEAR_MISS"
    d = panel.post(url, json={"outcome": "passed"}).json()
    assert d["evaluation"]["grade"] == "PASS" and d["next"]["kind"] == "pass"
    assert len(panel.fake.requests) == sent  # nothing goes to BRAIN
    assert panel.post(url, json={"outcome": "maybe"}).status_code == 422
    assert panel.post("/api/alphas/99/submission", json={"outcome": "passed"}).status_code == 404


# ---- blending instead of smoothing ------------------------------------------------------------
CODE = "group_neutralize(rank(0.5 * rank(ts_rank(anl_eps, 120)) + 0.5 * rank({})), subindustry)"


def _tested(store, code, sharpe, corr):
    alpha, _ = store.add_alpha(code_original=code, code_inline=code, ast_hash=code)
    numbers = {"sharpe": sharpe, "self_correlation": corr, "fitness": 1.2, "turnover": 0.2}
    result = SimResult(**numbers, sub_universe_sharpe=1.5)
    store.add_result(alpha.id, result, evaluate(result).grade)
    return result


def test_too_similar_is_fixed_with_unrelated_data_from_the_log(tmp_path, families_kb):  # noqa: F811
    kb, store = families_kb, Store(tmp_path / "a.db")
    kb.fields["opt_iv"] = FieldRecord("opt_iv", dataset="option_a")
    kb.fields["scl_x"] = FieldRecord("scl_x", dataset="socialmedia_a")
    kb.fields["news_x"] = FieldRecord("news_x", dataset="news_a")
    simple = "group_neutralize(rank(ts_mean({}, 20)), sector)"
    _tested(store, simple.format("opt_iv"), 1.8, 0.2)  # same data as the blend
    _tested(store, simple.format("scl_x"), 0.48, 0.2)
    _tested(store, simple.format("news_x"), 0.9, 0.6)  # itself too close to other alphas
    code = CODE.format("ts_mean(opt_iv, 20)")
    result = _tested(store, code, 2.4, 0.7111)
    assert unrelated_signal(store, kb, code) == "ts_mean(scl_x, 20)"
    _, plan = diagnose(store, kb, lint(code, kb), evaluate(result), Hurdles())
    best = plan.candidates[0]
    assert best.rung == "blend" and "0.3 * rank(ts_mean(scl_x, 20))" in best.code
    assert code.split("rank(", 1)[1][:-14] in best.code  # both old signals are still in it
    assert all(c.rung != "smooth" for c in plan.candidates)

    memory = Memory.load(store, kb, Hurdles())
    assert memory.outcomes[-1].failed_hurdles == ["self_correlation"]
    assert any("passes all but self-correlation" in b for b in building_blocks(store, memory, kb))
