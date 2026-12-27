from typer.testing import CliRunner

from research_agent.cli import app
from research_agent.config import load_config
from research_agent.settings import SimulationSettings

FAKE_KEY = "fake-test-key-123456"  # synthetic value, not a real key


def test_settings_defaults_and_payload():
    payload = SimulationSettings().to_payload("rank(close)")
    assert payload["type"] == "REGULAR"
    assert payload["regular"] == "rank(close)"
    s = payload["settings"]
    assert s == {
        "instrumentType": "EQUITY",
        "region": "USA",
        "universe": "TOP3000",
        "delay": 1,
        "decay": 0,
        "neutralization": "NONE",
        "truncation": 0.08,
        "pasteurization": "ON",
        "unitHandling": "VERIFY",
        "nanHandling": "ON",
        "language": "FASTEXPR",
        "visualization": False,
        "testPeriod": "P0Y0M",
    }


def test_config_reads_files_and_hides_secrets(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / ".env").write_text("LLM_MODEL_STRONG=a\nGROQ_API_KEY=from-dotenv\n")
    (tmp_path / "credentials.env").write_text(
        f"LLM_MODEL_STRONG=b\nLLM_MODEL=\nGEMINI_API_KEY={FAKE_KEY}\n"
    )
    cfg = load_config(tmp_path, use_environ=False)
    assert cfg.llm_model_strong == "b"  # credentials.env wins over .env
    assert cfg.llm_model is None  # blank -> None
    assert cfg.gemini_api_key.get_secret_value() == FAKE_KEY
    assert "from-dotenv" not in str(cfg.model_dump())  # unknown names are ignored
    for text in (repr(cfg), str(cfg), str(cfg.model_dump())):
        assert FAKE_KEY not in text
    assert cfg.knowledge_dir == (tmp_path / "private" / "knowledge").resolve()


def test_config_model_and_budget_fields(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "credentials.env").write_text(
        "LLM_MODEL=model-a\nLLM_MODEL_STRONG=model-b\nLLM_MODEL_FALLBACK=model-c\n"
        "LLM_DAILY_BUDGET=100\nLLM_STRONG_DAILY_BUDGET=10\nLLM_RPM=7\n"
    )
    cfg = load_config(tmp_path, use_environ=False)
    assert (cfg.llm_model, cfg.llm_model_strong, cfg.llm_model_fallback) == (
        "model-a",
        "model-b",
        "model-c",
    )
    assert (cfg.llm_daily_budget, cfg.llm_strong_daily_budget, cfg.llm_rpm) == (100, 10, 7)
    # blank budgets fall back to the defaults
    (tmp_path / "credentials.env").write_text("LLM_DAILY_BUDGET=\n")
    cfg = load_config(tmp_path, use_environ=False)
    assert (cfg.llm_daily_budget, cfg.llm_strong_daily_budget, cfg.llm_rpm) == (450, 18, 14)


def test_config_without_files(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    cfg = load_config(tmp_path, use_environ=False)
    assert cfg.gemini_api_key is None


def test_cli_lint_exit_codes(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    good = runner.invoke(app, ["lint", "group_neutralize(rank(ts_mean(close, 20)), sector)"])
    assert good.exit_code == 0, good.output
    assert "OK" in good.output
    bad = runner.invoke(app, ["lint", "ts_max(close, 10) > close ? 1 : -1"])
    assert bad.exit_code == 1
    assert "E001" in bad.output and "E002" in bad.output


def test_cli_file_strict_and_inline(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    code = tmp_path / "a.fe"
    code.write_text("# test\nm = ts_mean(close, 20);\ngroup_neutralize(rank(m), sector)\n")
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    res = runner.invoke(app, ["lint", "--file", str(code)])
    assert res.exit_code == 0, res.output
    assert "W108" in res.output
    assert "inlined: group_neutralize(rank(ts_mean(close, 20)), sector)" in res.output
    strict = runner.invoke(app, ["lint", "--strict", "-f", str(code)])
    assert strict.exit_code == 1 and "E003" in strict.output
    inl = runner.invoke(app, ["inline", "--file", str(code)])
    assert inl.exit_code == 0
    assert inl.output.strip() == "group_neutralize(rank(ts_mean(close, 20)), sector)"
    bad = runner.invoke(app, ["inline", "a = rank(close);"])
    assert bad.exit_code == 1
    neither = runner.invoke(app, ["lint"])
    assert neither.exit_code == 2


def test_cli_kb_stats(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    kdir = tmp_path / "private" / "knowledge"
    kdir.mkdir(parents=True)
    (kdir / "k.md").write_text(
        "## DATASET 1: X (pvx)\n\n| Field ID | Description |\n|---|---|\n| close | c |\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    stats = runner.invoke(app, ["kb", "stats"])
    assert stats.exit_code == 0 and "fields: 1" in stats.output and "pvx" in stats.output
