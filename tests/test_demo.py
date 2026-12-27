"""Demo mode: invented data only, and no way to reach the real log, the login or the network."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from research_agent.demo import app as demo
from research_agent.demo import guard
from research_agent.demo.guard import refused
from research_agent.demo.world import BY_NAME, GHOST, KNOWLEDGE
from research_agent.generate import DATASET_QUOTA

SRC = Path(__file__).parents[1] / "src"


@pytest.fixture
def decoy(tmp_path, monkeypatch):
    """A 'real' project next to the demo, with a key and folders in the environment too."""
    real = tmp_path / "real"
    (real / "private" / "results").mkdir(parents=True)
    (real / "private" / "knowledge").mkdir()
    (real / "pyproject.toml").write_text("[project]\nname='x'\n")
    (real / "credentials.env").write_text("GEMINI_API_KEY=real-key\n")
    (real / "private" / "results" / "alphas.db").write_bytes(b"do not touch")
    monkeypatch.chdir(real)
    monkeypatch.setenv("DATA_DIR", str(real / "private" / "results"))
    monkeypatch.setenv("KNOWLEDGE_DIR", str(real / "private" / "knowledge"))
    monkeypatch.setenv("GEMINI_API_KEY", "real-key")
    return real


def files(folder):
    return {p: p.stat().st_mtime_ns for p in folder.rglob("*")}


@pytest.fixture
def panel(tmp_path, decoy):
    before = files(decoy)
    home = tmp_path / "home"
    home.mkdir()
    app = demo.demo_app(home, sleep=lambda _s: None, autostart=False)
    client = TestClient(app, base_url="http://127.0.0.1")
    client.brain = app.state.demo_brain
    yield client
    assert files(decoy) == before  # not read into, not written, nothing new


def test_the_demo_ignores_the_real_project_and_the_environment(panel, tmp_path):
    cfg = demo.demo_config(tmp_path / "home")
    assert cfg.gemini_api_key is None and cfg.data_dir.is_relative_to(tmp_path / "home")
    meta = panel.get("/api/meta").json()
    assert meta["demo"] and meta["keys"]["gemini_api_key"] != "set"
    brain = panel.get("/api/brain").json()
    assert brain["logged_in"] and "example.com" in brain["email"]


def test_every_page_works_and_a_round_runs_to_the_end(panel):
    for path in ("overview", "history", "alphas", "blends", "track-record", "quota", "hurdles"):
        assert panel.get(f"/api/{path}").status_code == 200, path
    r = panel.post("/api/research/start", json={"max_runs": 10}).json()["round"]
    assert r["status"] == "done" and r["results"] and r["runs_used"] <= 10
    out = panel.get("/api/history").json()["rows"]
    assert len(out) > 13 and any(x["submitted"] for x in out)
    assert panel.brain.requests and "submit" not in " ".join(panel.brain.requests)


def test_a_round_takes_the_prepared_ideas_and_the_plan_asks_for_several_kinds_of_data(panel):
    slots = panel.get("/api/plan").json()["mix"]["slots"]
    assert len({s["dataset"] for s in slots}) >= 4
    ideas = panel.post("/api/stock/prepare", json={}).json()["ideas"]
    assert len(ideas) >= 5
    r = panel.post("/api/research/start", json={"max_runs": 10}).json()["round"]
    left = panel.get("/api/stock").json()["ideas"]
    assert r["status"] == "done" and len(ideas) - len(left) >= 5


def test_the_submission_plan_has_alphas_that_wait_and_a_score(panel):
    d = panel.get("/api/submissions").json()
    assert len(d["rows"]) == 3
    assert any("Close to the limit" in w for r in d["rows"] for w in r["warnings"])
    assert d["scores"]["days"] == 1 and d["scores"]["per_day"] > 0


def test_nobody_can_type_a_password_and_nothing_links_to_brain(panel):
    login = {"email": "me@example.com", "password": "pw-123"}
    for path in ("login", "login/confirm", "logout"):
        assert panel.post(f"/api/brain/{path}", json=login).status_code == 403
    for row in panel.get("/api/history").json()["rows"]:
        r = panel.get(f"/api/alphas/{row['id']}/latest")
        assert r.status_code == 200 and "worldquantbrain" not in r.text


def test_all_of_its_data_is_invented():
    names = set(re.findall(r"^\| (\w+) \|", KNOWLEDGE, re.MULTILINE))
    assert names == {*BY_NAME, GHOST, "close", "volume"}
    assert all(n.startswith("demo_") for n in names - {"close", "volume"})
    assert not {f.dataset for f in BY_NAME.values()} & set(DATASET_QUOTA)


# ---- the guard ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("event", "args", "why"),
    [
        ("open", ("{real}/private/results/alphas.db", "r", 0), "private"),
        ("open", ("{real}/credentials.env", "r", 0), "keys"),
        ("open", (b"{real}/.env", "r", 0), "keys"),
        ("sqlite3.connect", ("file:{real}/private/results/alphas.db?mode=ro",), "private"),
        ("os.scandir", ("{real}/private",), "private"),
        ("socket.connect", (None, ("203.0.113.9", 443)), "network"),
        ("socket.getaddrinfo", ("api.example.com", 443, 0, 0, 0), "network"),
        ("import", ("keyring.backends", None, None, None, None), "login"),
        ("open", ("{home}/private/results/alphas.db", "w", 0), None),
        ("open", ("{real}/src/app.css", "r", 0), None),
        ("open", (3, "r", 0), None),
        ("socket.connect", (None, ("127.0.0.1", 8502)), None),
    ],
)
def test_the_guard(tmp_path, event, args, why):
    def fill(x):
        for key in ("real", "home"):
            if isinstance(x, str):
                x = x.replace(f"{{{key}}}", str(tmp_path / key))
            elif isinstance(x, bytes):
                x = x.replace(f"{{{key}}}".encode(), os.fsencode(tmp_path / key))
        return x

    said = refused(event, tuple(fill(a) for a in args), tmp_path / "home")
    assert (said is None) if why is None else why in said


@pytest.mark.parametrize(
    ("mac", "path", "allowed"),
    [
        (True, "/private/tmp/copy/src/app.css", True),
        (True, "/private/var/demo/private/results/alphas.db", True),  # the demo's own folder
        (True, "/private/tmp/copy/private/results/alphas.db", False),
        (True, "/private/results/alphas.db", False),
        (False, "/private/tmp/copy/src/app.css", False),
    ],
)
def test_the_guard_knows_the_system_folders_of_macos(monkeypatch, mac, path, allowed):
    monkeypatch.setattr(guard, "MAC", mac)
    said = refused("open", (path, "r", 0), Path(os.path.abspath("/var/demo")))
    assert (said is None) if allowed else "private" in said


SCRIPT = """
import socket, sqlite3, sys
from pathlib import Path
from fastapi.testclient import TestClient
from research_agent.demo import app as demo
real, tried = Path(sys.argv[1]), []

def attempt(name, act):
    try: act()
    except PermissionError as exc: tried.append(name if "demo" in str(exc) else f"{name}?")
    except Exception as exc: tried.append(f"{name}: {type(exc).__name__}")
    else: tried.append(f"{name}: worked")

def serve(app):
    with TestClient(app, base_url="http://127.0.0.1") as panel:
        assert panel.get("/api/overview").status_code == 200
    attempt("log", lambda: sqlite3.connect(real / "private/results/alphas.db"))
    attempt("notes", lambda: list((real / "private/knowledge").iterdir()))
    attempt("key", lambda: (real / "credentials.env").read_text())
    attempt("net", lambda: socket.create_connection(("203.0.113.9", 443), 0.2))
    attempt("login", lambda: __import__("keyring"))
    print(app.state.demo_store.path.parents[2])

demo.run(serve)
print(",".join(tried))
"""


def test_a_running_demo_cannot_leave_its_folder(decoy):
    before = files(decoy)
    out = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(decoy)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
        cwd=decoy,
        env={**os.environ, "PYTHONPATH": str(SRC)},
    )
    assert out.returncode == 0, out.stderr[-2000:]
    home, tried = out.stdout.split("\n")[:2]
    assert tried == "log,notes,key,net,login"
    assert files(decoy) == before and not Path(home).exists()  # the folder is gone afterwards
