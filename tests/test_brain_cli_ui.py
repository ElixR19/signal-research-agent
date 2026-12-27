"""research-agent brain login/logout/status and simulate; the panel's BRAIN endpoints."""

import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from research_agent import cli
from research_agent.brain import CredentialStore
from research_agent.cli import app
from research_agent.store import Store
from tests.brain_fakes import Clock, FakeBrain, make_client

FIXTURES = Path(__file__).parent / "fixtures"
GOOD = "group_neutralize(rank(ts_delta(anl_example_value, 63)), subindustry)"


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    knowledge = tmp_path / "private" / "knowledge"
    knowledge.mkdir(parents=True)
    shutil.copy(FIXTURES / "sample_kb.md", knowledge / "sample_kb.md")
    monkeypatch.chdir(tmp_path)
    for var in ("DATA_DIR", "KNOWLEDGE_DIR"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


@pytest.fixture
def fake(monkeypatch, project):
    """The CLI's BRAIN client talks to the fake API; it records whether one was made."""
    fake = FakeBrain()
    fake.made = 0
    clock = Clock()

    def factory(cfg, *, interactive):
        fake.made += 1
        return make_client(
            fake,
            clock,
            credentials=CredentialStore(),
            session_path=project / "private" / "brain_session.json",
            prompt=(lambda url: None) if interactive else None,
        )

    monkeypatch.setattr(cli, "make_brain_client", factory)
    return fake


def test_login_saves_to_keyring_and_logout_removes(project, fake, monkeypatch, memory_keyring):
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "pw-123")
    res = CliRunner().invoke(app, ["brain", "login"], input="me@example.com\n")
    assert res.exit_code == 0, res.output
    assert "signed in" in res.output and "pw-123" not in res.output
    assert CredentialStore().load().password == "pw-123"
    assert fake.paths() == ["POST /authentication"]
    assert (project / "private" / "brain_session.json").is_file()
    assert not list(project.glob("*.env"))  # nothing written next to the code

    status = CliRunner().invoke(app, ["brain", "status"])
    assert status.exit_code == 0
    assert "me@example.com" in status.output and "0 / 50" in status.output
    assert "active until" in status.output

    out = CliRunner().invoke(app, ["brain", "logout"])
    assert out.exit_code == 0 and "removed" in out.output
    assert CredentialStore().load() is None
    assert not (project / "private" / "brain_session.json").exists()
    assert memory_keyring.items == {}


def test_login_with_wrong_password_reports_it(project, fake, monkeypatch):
    fake.auth = "bad"
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "nope")
    res = CliRunner().invoke(app, ["brain", "login"], input="me@example.com\n")
    assert res.exit_code == 1 and "email or password" in res.output


def test_status_without_login_makes_no_request(project, fake):
    res = CliRunner().invoke(app, ["brain", "status"])
    assert res.exit_code == 0, res.output
    assert "not saved" in res.output and "0 / 50" in res.output
    assert fake.requests == []


def test_simulate_refuses_lint_errors_before_any_connection(project, fake):
    res = CliRunner().invoke(app, ["simulate", "--expr", "rank(ts_min(close, 5))"])
    assert res.exit_code == 1 and "E001" in res.output
    assert fake.made == 0 and fake.requests == []


def test_simulate_expression_end_to_end(project, fake):
    CredentialStore().save("me@example.com", "pw-123")
    res = CliRunner().invoke(app, ["simulate", "--expr", GOOD])
    assert res.exit_code == 0, res.output
    assert "stored as alpha #1" in res.output and "BRAIN alpha AbC123" in res.output
    assert "FAIL" in res.output and "fix order" in res.output
    store = Store.in_dir(project / "private" / "results")
    assert store.latest_result(1).sharpe == 0.92
    status = CliRunner().invoke(app, ["brain", "status"])
    assert "1 / 50" in status.output and "AbC123" in status.output


def test_simulate_round_runs_one_by_one_and_skips_done(project, fake):
    CredentialStore().save("me@example.com", "pw-123")
    store = Store.in_dir(project / "private" / "results")
    from research_agent.knowledge import KnowledgeBase
    from research_agent.lint import lint

    kb = KnowledgeBase(project / "private" / "knowledge").load()
    for code in (GOOD, "group_neutralize(rank(ts_rank(anl_example_value, 21)), sector)"):
        lr = lint(code, kb)
        alpha, _ = store.add_alpha(code_original=code, code_inline=lr.inlined, ast_hash=lr.ast_hash)
        store.add_idea(
            alpha.id,
            round_id="r1",
            family="momentum",
            dataset="anx",
            horizon="medium",
            fields=[],
            model="m",
        )
    fake.poll_retry_after = []
    res = CliRunner().invoke(app, ["simulate", "--round", "r1"])
    assert res.exit_code == 0, res.output
    assert "2 alpha(s), one at a time" in res.output
    assert fake.paths().count("POST /simulations") == 2
    again = CliRunner().invoke(app, ["simulate", "--round", "r1"])
    assert again.exit_code == 1 and "nothing to simulate" in again.output


def test_simulate_needs_exactly_one_target(project, fake):
    assert CliRunner().invoke(app, ["simulate"]).exit_code == 2
    assert CliRunner().invoke(app, ["simulate", "1", "--round", "r"]).exit_code == 2


LINKED = (
    "Invalid data field anl_example_value [/red] [bold]x. "
    "<linkToCommonErrorMessages>Learn more</linkToCommonErrorMessages>"
)


def test_simulate_error_is_clean_and_its_brackets_are_not_markup(project, fake):
    CredentialStore().save("me@example.com", "pw-123")
    fake.poll_retry_after = []
    fake.final = {"status": "ERROR", "message": LINKED}
    res = CliRunner().invoke(app, ["simulate", "--expr", GOOD])
    assert res.exit_code == 1, res.output
    assert "BRAIN error: Invalid data field anl_example_value [/red] [bold]x." in res.output
    assert "[red]" not in res.output and "linkTo" not in res.output
    status = CliRunner().invoke(app, ["brain", "status"])
    assert status.exit_code == 0 and "linkTo" not in status.output


def _block_analyst(project):
    (project / "private" / "brain.toml").write_text('[data]\nunavailable_prefixes = ["anl_"]\n')


def test_simulate_refuses_unavailable_data_without_using_a_simulation(project, fake):
    CredentialStore().save("me@example.com", "pw-123")
    aid = _alpha(project)  # stored before the prefix was blocked, like an old idea
    _block_analyst(project)
    for args in ([str(aid)], ["--expr", GOOD]):
        res = CliRunner().invoke(app, ["simulate", *args])
        assert res.exit_code == 1 and "E015" in res.output, res.output
    assert fake.requests == []
    assert "0 / 50" in CliRunner().invoke(app, ["brain", "status"]).output


# ---- control panel ---------------------------------------------------------------------------
fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from research_agent.ui.server import create_app


@pytest.fixture
def panel(project):
    fake = FakeBrain()
    fake.poll_retry_after = []
    clock = Clock()
    creds = CredentialStore()
    app_ = create_app(
        project,
        credentials=creds,
        brain_factory=lambda cfg: make_client(fake, clock, credentials=creds),
        autostart=False,
    )
    client = TestClient(app_, base_url="http://127.0.0.1")
    client.fake, client.creds, client.queue = fake, creds, app_.state.brain_queue
    return client


def _alpha(project, code=GOOD) -> int:
    from research_agent.knowledge import KnowledgeBase
    from research_agent.lint import lint

    kb = KnowledgeBase(project / "private" / "knowledge").load()
    lr = lint(code, kb)
    store = Store.in_dir(project / "private" / "results")
    alpha, _ = store.add_alpha(
        code_original=code, code_inline=lr.inlined or code, ast_hash=lr.ast_hash or code
    )
    return alpha.id


def test_panel_status_and_login_gate(panel, project):
    d = panel.get("/api/brain").json()
    assert d["logged_in"] is False and d["used_today"] == 0 and d["cap"] == 50
    assert d["limits"]["in_flight"] == 1 and d["jobs"] == []
    aid = _alpha(project)
    r = panel.post("/api/brain/simulate", json={"alpha_id": aid})
    assert r.status_code == 409 and "sign in" in r.json()["detail"]
    assert panel.fake.requests == []


def test_panel_queue_runs_and_results_flow_into_the_log(panel, project):
    panel.creds.save("me@example.com", "pw-123")
    st = panel.get("/api/brain").json()
    assert st["logged_in"] and st["email"] == "m***@example.com"
    aid = _alpha(project)
    r = panel.post("/api/brain/simulate", json={"alpha_id": aid})
    assert r.status_code == 200 and r.json()["created"] and r.json()["job"]["status"] == "queued"
    again = panel.post("/api/brain/simulate", json={"alpha_id": aid}).json()
    assert not again["created"]  # not queued twice
    panel.queue.run_pending()
    jobs = panel.get("/api/brain").json()["jobs"]
    assert jobs[0]["status"] == "done" and jobs[0]["grade"] == "FAIL"
    assert jobs[0]["brain_alpha_id"] == "AbC123" and jobs[0]["elapsed"] is not None
    latest = panel.get(f"/api/alphas/{aid}/latest").json()
    assert latest["source"] == "brain" and latest["evaluation"]["grade"] == "FAIL"
    assert latest["plan"]["candidates"]
    hist = panel.get("/api/history").json()["rows"]
    assert hist[0]["grade"] == "FAIL"
    now = panel.get("/api/brain").json()
    assert now["used_today"] == 1 and now["cap"] == 50


def test_panel_refuses_lint_errors_and_unknown_alphas(panel, project):
    panel.creds.save("me@example.com", "pw-123")
    bad_id = _alpha(project, "rank(ts_min(close, 5))")
    r = panel.post("/api/brain/simulate", json={"alpha_id": bad_id})
    assert r.status_code == 422 and "E001" in r.json()["detail"]
    assert panel.post("/api/brain/simulate", json={"alpha_id": 999}).status_code == 404
    assert panel.get("/api/alphas/999/latest").status_code == 404
    assert panel.get(f"/api/alphas/{bad_id}/latest").json()["evaluation"] is None


def test_panel_cancel_waiting_job_and_errors_surface(panel, project):
    panel.creds.save("me@example.com", "pw-123")
    a1, a2 = _alpha(project), _alpha(project, "group_neutralize(rank(ts_rank(close, 21)), sector)")
    j1 = panel.post("/api/brain/simulate", json={"alpha_id": a1}).json()["job"]
    j2 = panel.post("/api/brain/simulate", json={"alpha_id": a2}).json()["job"]
    assert panel.post(f"/api/brain/jobs/{j2['id']}/cancel", json={}).json()["ok"]
    assert panel.post(f"/api/brain/jobs/{j2['id']}/cancel", json={}).status_code == 409
    panel.fake.final = {
        "status": "ERROR",
        "message": "Invalid data field anl_example_value"
        " <linkToCommonErrorMessages>Learn more</linkToCommonErrorMessages>",
    }
    panel.queue.run_pending()
    jobs = {j["id"]: j for j in panel.get("/api/brain").json()["jobs"]}
    assert jobs[j1["id"]]["status"] == "error"
    assert jobs[j1["id"]]["error"] == "Invalid data field anl_example_value"
    assert jobs[j1["id"]]["rejected_fields"] == ["anl_example_value"]
    assert jobs[j2["id"]]["status"] == "cancelled"
    assert panel.fake.paths().count("POST /simulations") == 1


def test_panel_daily_cap(panel, project):
    (project / "private" / "brain.toml").write_text("[brain]\ndaily_cap = 1\n")
    panel.creds.save("me@example.com", "pw-123")
    a1, a2 = _alpha(project), _alpha(project, "group_neutralize(rank(ts_rank(close, 21)), sector)")
    assert panel.post("/api/brain/simulate", json={"alpha_id": a1}).status_code == 200
    r = panel.post("/api/brain/simulate", json={"alpha_id": a2})
    assert r.status_code == 429 and "Daily cap" in r.json()["detail"]


def test_panel_picks_up_a_new_block_without_a_restart(panel, project):
    panel.creds.save("me@example.com", "pw-123")
    aid = _alpha(project)
    assert panel.post("/api/brain/simulate", json={"alpha_id": aid}).status_code == 200
    _block_analyst(project)
    panel.queue.run_pending()  # queued before the block: still refused before sending
    job = panel.get("/api/brain").json()["jobs"][0]
    assert job["status"] == "error" and "E015" in job["error"]
    r = panel.post("/api/brain/simulate", json={"alpha_id": aid})
    assert r.status_code == 422 and "E015" in r.json()["detail"]
    assert panel.fake.requests == []
