"""Control panel API: every endpoint through FastAPI's TestClient (no live Gemini calls)."""

import shutil
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from research_agent.cli import UI_HOST
from research_agent.config import load_config
from research_agent.llm import LLMError, LLMResponse, quota_from_config
from research_agent.store import Store
from research_agent.ui.server import STATIC, create_app

FIXTURES = Path(__file__).parent / "fixtures"
V1 = "group_neutralize(rank(ts_delta(close, 5)), sector)"
PASTE = "Sharpe 1.50\nFitness 1.20\nTurnover 85%\nSub-universe Sharpe 0.80\n"
IDEA = {
    "family": "momentum",
    "dataset": "anx",
    "horizon": "medium",
    "fields": ["anl_example_value"],
    "expression": "group_neutralize(rank(ts_delta(anl_example_value, 63)), subindustry)",
    "economic_intuition": "Upward estimate revisions are followed by drift.",
}


class FakeClient:
    def __init__(self, ideas=None, fail: Exception | None = None):
        self.ideas = [IDEA] if ideas is None else ideas
        self.fail = fail
        self.calls = []

    def generate_json(self, prompt, *, system=None, model=None, purpose=None):
        self.calls.append(model)
        if self.fail:
            raise self.fail
        return LLMResponse({"ideas": self.ideas}, "", model or "lite-m", attempts=["lite-m: ok"])


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "hurdles.example.toml").write_text("[hurdles]\nsharpe_min = 1.25\n")
    knowledge = tmp_path / "private" / "knowledge"
    knowledge.mkdir(parents=True)
    shutil.copy(FIXTURES / "sample_kb.md", knowledge / "sample_kb.md")
    for var in (
        "DATA_DIR",
        "KNOWLEDGE_DIR",
        "LLM_MODEL",
        "LLM_MODEL_STRONG",
        "LLM_MODEL_FALLBACK",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_MODEL", "lite-m")
    monkeypatch.setenv("LLM_MODEL_STRONG", "strong-m")
    monkeypatch.setenv("GEMINI_API_KEY", "sekret-value")
    return tmp_path


@pytest.fixture
def fake() -> FakeClient:
    return FakeClient()


@pytest.fixture
def client(project, fake) -> TestClient:
    return TestClient(create_app(project, client_factory=lambda cfg: fake))


@pytest.fixture
def store(project) -> Store:
    return Store.in_dir(project / "private" / "results")


def seed(store: Store, code: str = V1) -> int:
    alpha, _ = store.add_alpha(code_original=code, code_inline=code, ast_hash=f"h-{code}")
    return alpha.id


# ---- shell & security ----------------------------------------------------------------------
def test_ui_binds_to_localhost_only():
    assert UI_HOST == "127.0.0.1"


def test_index_and_static_files_are_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/static/app.js" in r.text and "/static/app.css" in r.text
    for name in ("app.js", "app.css"):
        r = client.get(f"/static/{name}")
        assert r.status_code == 200 and r.content == (STATIC / name).read_bytes()


def test_static_frontend_loads_nothing_from_the_internet():
    for name in ("index.html", "app.js", "app.css"):
        text = (STATIC / name).read_text(encoding="utf-8")
        assert "https://" not in text and "http://" not in text.replace(
            "http://www.w3.org/2000/svg", ""
        ), name


def test_foreign_host_header_is_rejected(project):
    c = TestClient(create_app(project), base_url="http://evil.example")
    assert c.get("/api/meta").status_code == 400


def test_writes_need_a_json_body(client):
    r = client.post("/api/hurdles/validate", data={"text": "x"})
    assert r.status_code == 415
    r = client.put("/api/hurdles", content="sharpe_min = 2", headers={"content-type": "text/plain"})
    assert r.status_code == 415


def test_no_api_docs_exposed(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


# ---- meta ----------------------------------------------------------------------------------
def test_meta_lists_models_and_key_status_without_values(client):
    r = client.get("/api/meta")
    assert r.status_code == 200
    d = r.json()
    assert [(m["tier"], m["model"]) for m in d["models"]] == [
        ("lite", "lite-m"),
        ("strong", "strong-m"),
        ("second", "gemini-3.6-flash"),
    ]
    assert d["keys"] == {"gemini_api_key": "set"}
    assert "sekret" not in r.text
    assert d["kb_fields"] >= 4 and "momentum" in d["families"]
    assert [s["name"] for s in d["settings"]][:2] == ["Region", "Universe"]


# ---- overview ------------------------------------------------------------------------------
def test_overview_empty_then_populated(client, store):
    d = client.get("/api/overview").json()
    assert d["kpis"]["tested"] == 0 and d["next"]
    aid = seed(store)
    client.post("/api/results", json={"alpha_id": aid, "text": PASTE})
    d = client.get("/api/overview").json()
    assert d["kpis"]["tested"] == 1 and max(f["best_sharpe"] or 0 for f in d["families"]) == 1.5
    assert len(d["families"]) == 5


# ---- generate ------------------------------------------------------------------------------
def test_generate_dry_run_returns_the_prompt_and_calls_nothing(client, fake):
    r = client.post("/api/generate", json={"n": 3, "dry_run": True})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["dry_run"] and d["ideas"] == [] and len(d["plan"]["slots"]) == 12
    assert d["system"] and d["prompt"].startswith("Write 12 ideas")
    assert fake.calls == []


def test_generate_saves_kept_ideas_with_the_chosen_model(client, fake, store):
    r = client.post(
        "/api/generate", json={"tier": "strong", "n": 1, "family": "momentum", "dry_run": False}
    )
    assert r.status_code == 200, r.text
    d = r.json()
    assert fake.calls == ["strong-m"]
    (idea,) = d["ideas"]
    assert idea["kept"] and idea["version"] == 1 and idea["alpha_id"]
    assert idea["expression"] == IDEA["expression"] and idea["intuition"]
    assert idea["lint"]["ok"] and isinstance(idea["lint"]["issues"], list)
    assert d["system"] is None and d["prompt"] is None
    assert d["answered"] == "Strong (strong-m) wrote these ideas."
    assert len(d["settings"]) == 10
    assert store.get(idea["alpha_id"]) is not None


def test_generate_reports_dropped_ideas(project):
    bad = {**IDEA, "expression": "rank(made_up_field)"}
    c = TestClient(create_app(project, client_factory=lambda cfg: FakeClient([bad])))
    (idea,) = c.post("/api/generate", json={"n": 1, "dry_run": False}).json()["ideas"]
    assert not idea["kept"] and idea["problems"]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"family": "astrology"}, 422),
        ({"tier": "fallback"}, 422),  # not configured
        ({"n": 0}, 422),
        ({"n": 99}, 422),
    ],
)
def test_generate_rejects_bad_input(client, body, status):
    assert client.post("/api/generate", json={"dry_run": True, **body}).status_code == status


def test_generate_maps_llm_errors(project):
    c = TestClient(
        create_app(project, client_factory=lambda cfg: FakeClient(fail=LLMError("down")))
    )
    r = c.post("/api/generate", json={"n": 1, "dry_run": False})
    assert r.status_code == 502 and r.json() == {"detail": "down", "technical": None}
    fail = LLMError("strong-m: HTTP 503", "Google is busy")
    c = TestClient(create_app(project, client_factory=lambda cfg: FakeClient(fail=fail)))
    r = c.post("/api/generate", json={"n": 1, "dry_run": False})
    assert r.status_code == 502
    assert r.json() == {"detail": "Google is busy", "technical": "strong-m: HTTP 503"}


def test_generate_needs_a_knowledge_base(project):
    shutil.rmtree(project / "private" / "knowledge")
    c = TestClient(create_app(project))
    r = c.post("/api/generate", json={"n": 1, "dry_run": True})
    assert r.status_code == 409 and "knowledge base" in r.json()["detail"]


# ---- alphas & results ----------------------------------------------------------------------
def test_alphas_newest_first(client, store):
    a, b = seed(store), seed(store, "group_neutralize(rank(ts_delta(vwap, 5)), sector)")
    d = client.get("/api/alphas").json()
    assert [x["id"] for x in d] == [b, a] and d[0]["version"] == 1 and d[0]["grade"] is None


def test_record_pasted_results_grades_and_suggests_v2(client, store):
    aid = seed(store)
    r = client.post("/api/results", json={"alpha_id": aid, "text": PASTE})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["saved"] and d["evaluation"]["grade"] in {"NEAR_MISS", "FAIL"}
    by = {x["name"]: x for x in d["evaluation"]["hurdles"]}
    assert by["turnover_max"]["status"] in {"fail", "near"} and by["sharpe"]["status"] == "pass"
    assert by["turnover_max"]["target_text"] == "< 70.0%"
    assert d["plan"]["candidates"][0]["label"].startswith("v2")
    assert "ts_decay_linear(ts_delta(close, 5), 5)" in d["plan"]["candidates"][0]["code"]
    assert d["gauges"]["turnover"]["value"] == 0.85
    assert len(store.results_for(aid)) == 1


def test_record_metrics_preview_does_not_save(client, store):
    aid = seed(store)
    r = client.post(
        "/api/results",
        json={
            "alpha_id": aid,
            "metrics": {"sharpe": 1.6, "fitness": 1.3, "turnover": 25, "sub_universe_sharpe": 0.9},
            "save": False,
        },
    )
    d = r.json()
    assert r.status_code == 200 and not d["saved"] and d["evaluation"]["grade"] == "PASS"
    assert store.results_for(aid) == []


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"alpha_id": 999, "text": PASTE}, 404),
        ({"alpha_id": "ALPHA"}, 422),
        ({"text": ""}, 422),
        ({"text": "nothing useful here"}, 422),
    ],
)
def test_record_rejects_bad_input(client, store, body, status):
    aid = seed(store)
    assert client.post("/api/results", json={"alpha_id": aid, **body}).status_code == status


def test_save_candidate_as_child(client, store):
    aid = seed(store)
    code = "group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 5)), sector)"
    r = client.post(f"/api/alphas/{aid}/children", json={"code": code, "change_note": "smooth"})
    assert r.status_code == 200 and r.json()["version"] == 2 and not r.json()["existed"]
    again = client.post(f"/api/alphas/{aid}/children", json={"code": code}).json()
    assert again["existed"] and again["id"] == r.json()["id"]
    assert client.post("/api/alphas/999/children", json={"code": code}).status_code == 404
    assert client.post(f"/api/alphas/{aid}/children", json={"code": "rank("}).status_code == 422


# ---- history -------------------------------------------------------------------------------
def test_history_and_lineage(client, store):
    aid = seed(store)
    code = "group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 5)), sector)"
    child = client.post(f"/api/alphas/{aid}/children", json={"code": code, "change_note": "smooth"})
    client.post("/api/results", json={"alpha_id": aid, "text": PASTE})
    d = client.get("/api/history").json()
    assert {r["id"] for r in d["rows"]} == {aid, child.json()["id"]}
    assert "untested" in d["grades"] and d["families"] == ["liquidity"]  # inferred
    assert all(isinstance(r["created"], str) for r in d["rows"])
    lin = client.get(f"/api/lineage/{d['rows'][0]['lineage']}").json()
    assert [v["version"] for v in lin["versions"]] == ["v1", "v2"]
    assert lin["versions"][0]["results"] == 1 and lin["versions"][1]["change"] == "smooth"
    assert client.get("/api/lineage/999").status_code == 404


# ---- hurdles -------------------------------------------------------------------------------
def test_hurdles_read_validate_and_save(client, project):
    d = client.get("/api/hurdles").json()
    assert d["path"].replace("\\", "/") == "private/hurdles.toml"
    assert d["values"]["sharpe_min"] == 1.25 and d["problems"] == []
    assert {f["key"] for f in d["fields"]} == set(d["values"])
    v = client.post("/api/hurdles/validate", json={"text": "sharp_min = 1"}).json()
    assert not v["ok"] and v["problems"] == ["unknown key 'sharp_min'"]
    ok = client.post("/api/hurdles/validate", json={"text": "sharpe_min = 1.3"}).json()
    assert ok["ok"] and "Sharpe > 1.3" in ok["summary"]
    r = client.put("/api/hurdles", json={"text": "[hurdles]\nsharpe_min = 1.4\n"})
    assert r.status_code == 200 and r.json()["values"]["sharpe_min"] == 1.4
    bad = client.put("/api/hurdles", json={"text": "turnover_min = 0.9\nturnover_max = 0.5\n"})
    assert bad.status_code == 422 and bad.json()["problems"]
    private = project / "private" / "hurdles.toml"
    assert "sharpe_min = 1.4" in private.read_text()


def test_hurdles_form_values_save_in_place(client, project):
    r = client.put("/api/hurdles/values", json={"values": {"sharpe_min": 1.5, "max_version": 4}})
    assert r.status_code == 200, r.text
    assert r.json()["values"]["sharpe_min"] == 1.5 and r.json()["values"]["max_version"] == 4
    text = (project / "private" / "hurdles.toml").read_text()
    assert text.startswith("[hurdles]\nsharpe_min = 1.5\n")
    assert client.put("/api/hurdles/values", json={"values": {"nope": 1}}).status_code == 422
    r = client.put("/api/hurdles/values", json={"values": {"turnover_min": 0.9}})
    assert r.status_code == 422


# ---- quota ---------------------------------------------------------------------------------
def test_quota_rows_and_reset_time(client):
    d = client.get("/api/quota").json()
    assert [(m["model"], m["tier"], m["budget"]) for m in d["models"]] == [
        ("lite-m", "lite", 450),
        ("strong-m", "strong", 18),
        ("gemini-3.6-flash", "second", 18),
    ]
    assert d["models"][0]["used"] == 0 and d["models"][0]["remaining"] == 450
    assert d["reset_iso"] and d["reset_uk"] and d["reset_pacific"] and d["calls"] == []


def test_the_quota_page_shows_the_calls_and_a_model_left_out(client, project):
    quota = quota_from_config(load_config(project))
    quota.finish(quota.claim("strong-m"), status=404, ok=False, error="not offered")
    quota.claim("lite-m")  # still running
    d = client.get("/api/quota").json()
    assert [bool(m["skipped"]) for m in d["models"]] == [False, True, False]
    running, gone = d["calls"]
    assert running["seconds"] is None and running["status"] is None and running["ok"]
    assert gone["seconds"] == 0 and gone["error"] == "not offered" and not gone["ok"]
