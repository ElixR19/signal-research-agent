"""Local control panel: helpers and the shared workflow (API tests: test_ui_api.py)."""

from datetime import datetime

import pytest

from research_agent.config import AppConfig
from research_agent.evaluate import evaluate
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint
from research_agent.llm.quota import PACIFIC
from research_agent.results import SimResult
from research_agent.store import Store
from research_agent.ui import helpers as h
from research_agent.workflow import diagnose, record_result

V1 = "group_neutralize(rank(ts_delta(close, 5)), sector)"
V2 = "group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 5)), sector)"


@pytest.fixture
def store(tmp_path) -> Store:
    return Store.in_dir(tmp_path / "results")


@pytest.fixture(scope="module")
def kbx() -> KnowledgeBase:
    kb = KnowledgeBase.empty()
    for name in ("close", "volume", "vwap", "adv20"):
        kb.fields[name] = FieldRecord(name, dataset="pv_base")
    return kb


def add(store, code, kb, parent=None):
    lr = lint(code, kb)
    return store.add_alpha(
        code_original=code, code_inline=lr.inlined, ast_hash=lr.ast_hash, parent_id=parent
    )[0]


# ---- helpers -------------------------------------------------------------------------------
def test_model_choices_and_key_status_never_expose_keys(tmp_path):
    cfg = AppConfig(
        root=tmp_path, llm_model="lite-m", llm_model_strong="strong-m", gemini_api_key="sekret"
    )
    choices = h.model_choices(cfg)
    assert [(m.tier, m.model) for m in choices] == [
        ("lite", "lite-m"),
        ("strong", "strong-m"),
        ("second", "gemini-3.6-flash"),
    ]
    assert choices[1].daily_budget == cfg.llm_strong_daily_budget
    status = h.key_status(cfg)
    assert status == {"gemini_api_key": "set"}
    assert h.key_status(AppConfig(root=tmp_path)) == {"gemini_api_key": "not set"}
    assert "sekret" not in repr(choices) + repr(status)


def test_validate_hurdles_text():
    good, problems = h.validate_hurdles_text("[sharpe]\nsharpe_min = 1.3\n")
    assert problems == [] and good.sharpe_min == 1.3
    _, problems = h.validate_hurdles_text("sharpe_min = = 1")
    assert problems[0].startswith("TOML syntax")
    _, problems = h.validate_hurdles_text("sharp_min = 1.3\n")
    assert problems == ["unknown key 'sharp_min'"]
    _, problems = h.validate_hurdles_text("turnover_min = 0.8\nturnover_max = 0.7\n")
    assert any("turnover_min < turnover_max" in p for p in problems)
    _, problems = h.validate_hurdles_text('sharpe_min = "high"\n')
    assert problems


def test_save_hurdles_text_validates_and_keeps_backup(tmp_path):
    (tmp_path / "hurdles.example.toml").write_text("sharpe_min = 1.25\n")
    assert h.read_hurdles_text(tmp_path) == "sharpe_min = 1.25\n"  # created from the example
    saved, problems = h.save_hurdles_text(tmp_path, "sharpe_min = 1.5\n")
    assert problems == [] and saved.sharpe_min == 1.5
    private = tmp_path / "private" / "hurdles.toml"
    assert private.read_text() == "sharpe_min = 1.5\n"
    assert private.with_suffix(".toml.bak").read_text() == "sharpe_min = 1.25\n"
    _, problems = h.save_hurdles_text(tmp_path, "bogus = 1\n")
    assert problems and private.read_text() == "sharpe_min = 1.5\n"  # untouched


def test_history_rows_filters_and_lineage(store, kbx):
    v1 = add(store, V1, kbx)
    store.add_idea(
        v1.id,
        round_id="r1",
        family="momentum",
        dataset="pv_base",
        horizon="short",
        fields=[],
        model=None,
    )
    v2 = add(store, V2, kbx, parent=v1.id)
    other = add(store, "group_neutralize(rank(ts_delta(vwap, 5)), sector)", kbx)
    store.add_result(v2.id, SimResult(sharpe=1.4, fitness=1.1, turnover=0.2), "PASS")
    rows = h.history_rows(store)
    by_id = {r["id"]: r for r in rows}
    assert by_id[v2.id]["family"] == "momentum"  # inherited from the lineage's v1
    assert by_id[v2.id]["grade"] == "PASS" and by_id[v2.id]["sharpe"] == 1.4
    assert by_id[other.id]["family"] is None
    assert [r["version"] for r in h.lineage_rows(rows, v1.lineage_id)] == ["v1", "v2"]


def test_reset_times_in_uk_and_pacific():
    uk, pacific = h.reset_times(datetime(2026, 12, 21, tzinfo=PACIFIC))
    assert uk == "Mon 21 Dec 08:00 GMT" and pacific == "Mon 21 Dec 00:00 PST"


# ---- shared workflow -----------------------------------------------------------------------
def test_record_result_and_diagnose(store, kbx):
    v1 = add(store, V1, kbx)
    result = SimResult(sharpe=1.5, fitness=1.2, turnover=0.85, sub_universe_sharpe=0.8)
    preview = record_result(store, v1.id, result, h.Hurdles(), save=False)
    assert preview.evaluation.grade != "PASS" and store.results_for(v1.id) == []
    rec = record_result(store, v1.id, result, h.Hurdles(), raw_text="raw")
    assert rec.saved and len(store.results_for(v1.id)) == 1
    version, plan = diagnose(store, kbx, lint(V1, kbx), rec.evaluation, h.Hurdles())
    assert version == 1 and plan.candidates[0].code == V2
    with pytest.raises(ValueError):
        record_result(store, 999, result, h.Hurdles())


def test_diagnose_unknown_code_is_v1(store, kbx):
    ev = evaluate(SimResult(sharpe=1.0, fitness=1.2, turnover=0.2, sub_universe_sharpe=0.8))
    version, plan = diagnose(store, kbx, lint(V1, kbx), ev, h.Hurdles())
    assert version == 1 and plan.candidates


# ---- hurdles form --------------------------------------------------------------------------
TOML = """[hurdles]
sharpe_min = 1.25            # keep me
turnover_preferred = [0.15, 0.35]

[repair]
max_version = 5
"""


def test_update_hurdles_text_keeps_comments_and_appends_new_keys():
    out = h.update_hurdles_text(
        TOML, {"sharpe_min": 1.4, "turnover_preferred": [0.1, 0.3], "fitness_min": 1.1}
    )
    assert "sharpe_min = 1.4             # keep me" in out
    assert "turnover_preferred = [0.1, 0.3]" in out
    assert out.rstrip().endswith("fitness_min = 1.1")
    good, problems = h.validate_hurdles_text(out)
    assert problems == [] and good.sharpe_min == 1.4 and good.turnover_preferred == (0.1, 0.3)
    with pytest.raises(ValueError):
        h.update_hurdles_text(TOML, {"bogus": 1})


def test_hurdles_values_cover_every_form_field():
    values = h.hurdles_values(h.Hurdles())
    assert set(values) == {k for k, *_ in h.HURDLE_FIELDS}
    assert all(k in h.Hurdles.model_fields for k in values)


# ---- views ---------------------------------------------------------------------------------
def test_turnover_band():
    band = h.turnover_band(SimResult(turnover=0.8), h.Hurdles())
    assert band["status"] == "near" and band["value_text"] == "80.0%"
    assert (band["min"], band["max"], band["preferred"]) == (0.01, 0.7, [0.15, 0.35])
    assert h.turnover_band(SimResult(), h.Hurdles())["status"] == "unknown"


def test_overview_kpis_and_families(store, kbx):
    v1 = add(store, V1, kbx)
    store.add_idea(
        v1.id,
        round_id="r",
        family="momentum",
        dataset="pv_base",
        horizon="short",
        fields=[],
        model=None,
    )
    v2 = add(store, V2, kbx, parent=v1.id)
    store.add_result(v1.id, SimResult(sharpe=0.9, fitness=0.5, turnover=0.3), "FAIL")
    store.add_result(v2.id, SimResult(sharpe=1.4, fitness=1.1, turnover=0.2), "PASS")
    d = h.overview(store, h.Hurdles(), ("momentum", "value"), 3)
    k = d["kpis"]
    assert (k["alphas"], k["tested"], k["passing"]) == (2, 2, 1)
    fams = {f["family"]: f for f in d["families"]}
    assert fams["momentum"]["ideas"] == 1 and fams["momentum"]["best_sharpe"] == 1.4
    assert fams["value"]["ideas"] == 0 and not fams["value"]["exhausted"]


def test_overview_of_an_empty_log(store):
    d = h.overview(store, h.Hurdles(), ("momentum",), 3)
    assert d["kpis"] == {"alphas": 0, "tested": 0, "passing": 0, "to_check": 0}
