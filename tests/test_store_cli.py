import pytest
from typer.testing import CliRunner

from research_agent.cli import app
from research_agent.results import SimResult
from research_agent.store import Store


def test_store_dedupe_lineage_and_history(tmp_path):
    store = Store(tmp_path / "a.db")
    a1, existed = store.add_alpha(code_original="x", code_inline="rank(x)", ast_hash="h1")
    assert not existed and a1.lineage_id == a1.id and a1.version == 1
    again, existed = store.add_alpha(code_original="x ", code_inline="rank(x)", ast_hash="h1")
    assert existed and again.id == a1.id
    a2, _ = store.add_alpha(
        code_original="y", code_inline="rank(y)", ast_hash="h2", parent_id=a1.id, change_note="c"
    )
    assert a2.version == 2 and a2.lineage_id == a1.id and a2.parent_id == a1.id
    store.add_result(a1.id, SimResult(sharpe=1.1, fitness=0.9, turnover=0.3), "NEAR_MISS", "raw")
    store.add_result(a1.id, SimResult(sharpe=1.4, fitness=1.1, turnover=0.3), "PASS")
    rows = store.history()
    assert [r.alpha.id for r in rows] == [a1.id, a2.id]
    assert rows[0].grade == "PASS" and rows[0].sharpe == 1.4  # latest result
    assert rows[1].grade is None
    assert len(store.history(lineage_id=a1.id)) == 2
    assert len(store.results_for(a1.id)) == 2


def test_store_unknown_parent(tmp_path):
    with pytest.raises(ValueError):
        Store(tmp_path / "a.db").add_alpha(
            code_original="x", code_inline="x", ast_hash="h", parent_id=99
        )


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    monkeypatch.chdir(tmp_path)
    for var in ("DATA_DIR", "KNOWLEDGE_DIR"):
        monkeypatch.delenv(var, raising=False)
    code = tmp_path / "a.fe"
    code.write_text("# demo\nm = ts_delta(close, 5);\ngroup_neutralize(rank(m), sector)\n")
    return tmp_path, code


def test_cli_record_then_history(project):
    root, code = project
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "record",
            "-f",
            str(code),
            "-i",
            "short-term reversal",
            "--sharpe",
            "1.4",
            "--fitness",
            "1.1",
            "--turnover",
            "25",
            "--sub-sharpe",
            "0.8",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "recorded alpha #1" in res.output and "PASS" in res.output
    assert (root / "private" / "results" / "alphas.db").is_file()
    dup = runner.invoke(app, ["record", "group_neutralize(rank(ts_delta(close, 5)), sector)"])
    assert "already tested" in dup.output  # same code once inlined
    hist = runner.invoke(app, ["history"])
    assert hist.exit_code == 0 and "PASS" in hist.output and "v1" in hist.output


def test_cli_record_results_from_file_and_stdin(project):
    root, code = project
    results = root / "r.txt"
    results.write_text("Sharpe\n1.05\nFitness\n0.82\nTurnover\n74%\nSub-universe Sharpe 0.48\n")
    runner = CliRunner()
    res = runner.invoke(app, ["record", "-f", str(code), "-r", str(results)])
    assert res.exit_code == 0 and "FAIL" in res.output
    piped = runner.invoke(
        app,
        ["record", "group_neutralize(rank(ts_delta(vwap, 5)), sector)"],
        input="Sharpe: 1.3\nFitness: 1.05\nTurnover: 20%\nSub-universe Sharpe: 0.7\n",
    )
    assert piped.exit_code == 0 and "PASS" in piped.output


def test_cli_diagnose(project):
    _root, code = project
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "diagnose",
            "-f",
            str(code),
            "--sharpe",
            "1.05",
            "--fitness",
            "0.82",
            "--turnover",
            "74",
            "--sub-sharpe",
            "0.30",
        ],
    )
    assert res.exit_code == 0, res.output
    out = res.output
    assert "grade: FAIL" in out
    assert "v2a" in out and "ts_decay_linear(" in out
    assert "fix order: turnover_max" in out
    assert "change:" in out and "correlation:" in out
    assert "Settings" in out and "TOP3000" in out


def test_cli_diagnose_needs_results_and_valid_code(project):
    _root, code = project
    runner = CliRunner()
    assert runner.invoke(app, ["diagnose", "-f", str(code)]).exit_code == 2
    bad = runner.invoke(app, ["diagnose", "ts_max(close, 5)", "--sharpe", "1"])
    assert bad.exit_code == 1


def test_cli_diagnose_lineage_cap(project):
    _root, code = project
    runner = CliRunner()
    res = runner.invoke(app, ["diagnose", "-f", str(code), "--fitness", "0.5", "--version", "5"])
    assert res.exit_code == 0 and "scrap this lineage" in res.output


def test_cli_diagnose_escalates_and_gives_up_along_lineage(project):
    runner = CliRunner()
    weak = ["--sharpe", "1.0", "--fitness", "1.1", "--turnover", "25", "--sub-sharpe", "0.7"]
    v1 = "group_neutralize(rank(ts_delta(close, 5)), sector)"
    v2 = "group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 5)), sector)"
    v3 = (
        "group_neutralize(rank(rank(ts_decay_linear(ts_delta(close, 5), 5)) * rank(adv20)), sector)"
    )
    assert runner.invoke(app, ["record", v1, *weak]).exit_code == 0
    assert runner.invoke(app, ["record", v2, "--parent", "1", *weak]).exit_code == 0
    res = runner.invoke(app, ["diagnose", v2, *weak])
    assert res.exit_code == 0, res.output
    assert "code (v2)" in res.output and "rung tilt" in res.output
    assert runner.invoke(app, ["record", v3, "--parent", "2", *weak]).exit_code == 0
    res = runner.invoke(app, ["diagnose", v3, *weak])
    assert "3 times in a row" in res.output


def test_cli_diagnose_accepts_weight_and_corr_sharpe(project):
    _root, code = project
    res = CliRunner().invoke(
        app,
        [
            "diagnose",
            "-f",
            str(code),
            "--sharpe",
            "1.5",
            "--fitness",
            "1.2",
            "--turnover",
            "25",
            "--sub-sharpe",
            "0.8",
            "--self-corr",
            "0.8",
            "--corr-sharpe",
            "1.3",
            "--max-weight",
            "4",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "submission check" in res.output and "grade: CHECK" in res.output
