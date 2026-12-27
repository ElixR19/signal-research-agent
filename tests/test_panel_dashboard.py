"""Dashboard endpoints: check and save any code, whole rounds, BRAIN sign-in, next step."""

import pytest
from fastapi.testclient import TestClient

from research_agent.brain import CredentialStore
from research_agent.generate import annotate, describe_code, similar_alpha
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint
from research_agent.results import SimResult
from research_agent.store import Alpha, Store
from research_agent.ui.server import create_app
from research_agent.workflow import save_pasted
from tests.brain_fakes import Clock, FakeBrain, make_client
from tests.test_brain_cli_ui import GOOD, project  # noqa: F401  (fixture)

OTHER = "group_neutralize(rank(ts_rank(close, 20)), sector)"
LOGIN = {"email": "me@example.com", "password": "pw-123"}


@pytest.fixture
def panel(project):  # noqa: F811
    fake, clock, creds = FakeBrain(), Clock(), CredentialStore()
    fake.poll_retry_after = []
    session = project / "private" / "brain_session.json"
    app = create_app(
        project,
        credentials=creds,
        brain_factory=lambda cfg: make_client(fake, clock, credentials=creds, session_path=session),
        autostart=False,
    )
    client = TestClient(app, base_url="http://127.0.0.1")
    client.fake, client.creds, client.queue = fake, creds, app.state.brain_queue
    client.clock, client.profits = clock, app.state.profits
    client.store = Store.in_dir(project / "private" / "results")
    client.session = session
    return client


def _save(panel, code, **kw):
    return panel.post("/api/alphas", json={"code": code, **kw})


# ---- check & save any code ----------------------------------------------------------------
def test_check_reports_lint_and_datasets_without_saving(panel):
    d = panel.post("/api/check", json={"code": GOOD}).json()
    assert d["lint"]["ok"] and d["info"]["datasets"] and d["existing"] is None
    d = panel.post("/api/check", json={"code": "rank(ts_min(close, 5)"}).json()
    assert not d["lint"]["ok"] and d["lint"]["issues"]
    assert panel.post("/api/check", json={"code": ""}).status_code == 200
    assert panel.store.alphas() == []


def test_save_links_to_a_parent_and_stops_at_the_version_cap(panel):
    first = _save(panel, GOOD, family="value").json()
    assert first == {"id": 1, "version": 1, "existed": False}
    assert panel.store.ideas()[0].family == "value"
    assert _save(panel, GOOD).json()["existed"]
    assert panel.post("/api/check", json={"code": GOOD}).json()["existing"]["id"] == 1
    parent = 1
    for days, version in ((5, 2), (10, 3), (20, 4), (60, 5)):
        code = OTHER.replace("20", str(days))
        saved = _save(panel, code, parent_id=parent).json()
        assert saved["version"] == version
        parent = saved["id"]
    r = _save(panel, OTHER.replace("20", "120"), parent_id=parent)
    assert r.status_code == 422 and "last version" in r.json()["detail"]
    assert _save(panel, "rank(ts_min(close, 5))").status_code == 422
    assert _save(panel, OTHER, parent_id=99).status_code == 404
    assert _save(panel, OTHER, family="nonsense").status_code == 422


# ---- whole rounds -------------------------------------------------------------------------
def _round(panel, codes, round_id="r1"):
    ids = []
    for i, code in enumerate(codes):
        alpha, _ = panel.store.add_alpha(code_original=code, code_inline=code, ast_hash=f"h{i}")
        panel.store.add_idea(
            alpha.id,
            round_id=round_id,
            family="value",
            dataset=None,
            horizon=None,
            fields=[],
            model=None,
        )
        ids.append(alpha.id)
    return ids


def test_whole_round_queues_only_ready_ideas(panel):
    a, tested, blocked, b = _round(panel, [GOOD, OTHER, "rank(ts_min(close, 5))", OTHER + " "])
    panel.store.add_result(tested, SimResult(sharpe=0.1), "FAIL")
    _save(panel, OTHER.replace("20", "60"))  # a pasted alpha is not a round
    (r,) = panel.get("/api/rounds").json()["rounds"]
    assert (r["ready"], r["tested"], r["blocked"]) == ([a, b], [tested], [blocked])
    assert panel.post("/api/rounds/r1/simulate", json={}).status_code == 409  # not signed in
    panel.creds.save("me@example.com", "pw-123")
    assert panel.post("/api/rounds/r1/simulate", json={}).json() == {
        "queued": [a, b],
        "left_out": [],
    }
    assert panel.post("/api/rounds/r1/simulate", json={}).status_code == 409  # already queued
    assert panel.post("/api/brain/cancel-waiting", json={}).json() == {"cancelled": 2}
    assert panel.post("/api/rounds/nope/simulate", json={}).status_code == 404
    assert panel.fake.requests == []


def test_whole_round_stays_within_the_daily_cap(panel, project):  # noqa: F811
    (project / "private" / "brain.toml").write_text("[brain]\ndaily_cap = 1\n")
    panel.creds.save("me@example.com", "pw-123")
    a, b = _round(panel, [GOOD, OTHER])
    out = panel.post("/api/rounds/r1/simulate", json={}).json()
    assert out == {"queued": [a], "left_out": [b]}
    assert panel.post("/api/rounds/r1/simulate", json={}).status_code == 429
    panel.queue.run_pending()
    assert panel.fake.paths().count("POST /simulations") == 1


# ---- sign-in ------------------------------------------------------------------------------
def test_sign_in_saves_only_an_accepted_login(panel):
    panel.fake.auth = "bad"
    r = panel.post("/api/brain/login", json=LOGIN)
    assert r.status_code == 422 and "Nothing was saved" in r.json()["detail"]
    assert not panel.creds.has_credentials() and "pw-123" not in r.text
    panel.fake.auth = "ok"
    r = panel.post("/api/brain/login", json=LOGIN)
    assert r.json() == {"status": "ok"} and panel.creds.load().password == "pw-123"
    assert panel.session.is_file() and "pw-123" not in panel.session.read_text()
    status = panel.get("/api/brain")
    assert status.json()["logged_in"] and "pw-123" not in status.text
    assert panel.post("/api/brain/login", json={}).json() == {"status": "ok"}  # saved login
    assert panel.post("/api/brain/logout", json={}).json() == {"removed": True}
    assert not panel.session.exists() and not panel.creds.has_credentials()


def test_sign_in_shows_the_link_for_brains_extra_check(panel):
    panel.fake.auth, panel.fake.persona_done = "persona", False
    d = panel.post("/api/brain/login", json=LOGIN).json()
    assert d["status"] == "verify"
    assert d["url"].startswith("https://api.worldquantbrain.com/authentication/persona")
    assert panel.post("/api/brain/login/confirm", json={}).json()["status"] == "verify"
    panel.fake.persona_done = True
    assert panel.post("/api/brain/login/confirm", json={}).json() == {"status": "ok"}
    assert panel.session.is_file()
    assert panel.post("/api/brain/login/confirm", json={}).status_code == 409


def test_a_bad_request_never_repeats_the_password(panel):
    for body in ({"email": ["x"], "password": "pw-123"}, {"email": "a", "password": ["pw-123"]}):
        r = panel.post("/api/brain/login", json=body)
        assert r.status_code == 422 and "pw-123" not in r.text
    assert panel.post("/api/brain/login", json={"email": "a@b.c"}).status_code == 422
    assert panel.fake.requests == []


@pytest.mark.parametrize(
    "path", ["/api/brain/login", "/api/brain/logout", "/api/alphas", "/api/rounds/r1/simulate"]
)
def test_other_sites_cannot_change_anything(panel, path):
    for origin in ("https://evil.example", "http://127.0.0.1:9999", "null", "https://127.0.0.1"):
        r = panel.post(path, json=LOGIN, headers={"Origin": origin})
        assert r.status_code == 403, origin
    assert panel.post(path, json=LOGIN, headers={"Host": "evil.example"}).status_code == 400
    assert panel.post(path, content="{}", headers={"Content-Type": "text/plain"}).status_code == 415
    assert panel.fake.requests == []


def test_own_origin_is_accepted(panel):
    r = panel.post("/api/check", json={"code": GOOD}, headers={"Origin": "http://127.0.0.1"})
    assert r.status_code == 200 and r.headers["x-frame-options"] == "DENY"


# ---- after a run --------------------------------------------------------------------------
def _latest(panel, code=GOOD, **metrics):
    aid = _save(panel, code).json()["id"]
    panel.post("/api/results", json={"alpha_id": aid, "metrics": metrics})
    return panel.get(f"/api/alphas/{aid}/latest").json()


def test_the_next_step_follows_the_result(panel):
    base = {"turnover": 0.25, "sub_universe_sharpe": 0.9, "self_correlation": 0.2}
    good = {**base, "sharpe": 1.6, "fitness": 1.2, "max_weight": 0.02}
    assert _latest(panel, **good)["next"]["kind"] == "pass"
    codes = [OTHER.replace("20", d) for d in ("5", "10", "60")]
    assert _latest(panel, codes[0], **base, sharpe=0.1, fitness=0.1)["next"]["kind"] == "drop"
    d = _latest(panel, codes[1], **base, sharpe=-0.8, fitness=-0.2)
    assert d["next"]["kind"] == "reverse"
    assert d["plan"]["candidates"][0]["saved_note"].startswith("reverse for sharpe: ")
    child = _save(panel, OTHER, parent_id=d["alpha"]["id"]).json()["id"]
    panel.post("/api/results", json={"alpha_id": child, "metrics": {"sharpe": 0.48}})
    again = panel.get(f"/api/alphas/{d['alpha']['id']}/latest").json()
    assert again["tried"] == [{"id": child, "version": "v2", "sharpe": 0.48}]
    assert _latest(panel, codes[2], **base, sharpe=1.0, fitness=0.7)["next"]["kind"] == "fix"


def test_yearly_results_reach_the_results_page(panel):
    panel.creds.save("me@example.com", "pw-123")
    aid = _save(panel, GOOD).json()["id"]
    panel.post("/api/brain/simulate", json={"alpha_id": aid})
    panel.queue.run_pending()
    years = panel.get(f"/api/alphas/{aid}/latest").json()["yearly"]
    assert [y["year"] for y in years] == [2019, 2020, 2021, 2022, 2023]
    assert years[3] == {"year": 2022, "sharpe": -0.5, "returns": -0.25, "turnover": 0.26}


def _family(panel, alpha_id):
    rows = panel.get("/api/history").json()["rows"]
    return next(r["family"] for r in rows if r["id"] == alpha_id)


PRICE = "group_neutralize(rank(ts_delta(close, 5)), sector)"
ANALYST = "group_neutralize(rank(ts_delta(anl_eps, 63)), sector)"


@pytest.fixture
def families_kb():
    kb = KnowledgeBase.empty()
    kb.fields["close"] = FieldRecord("close", dataset="pv_base")
    kb.fields["anl_eps"] = FieldRecord("anl_eps", dataset="analyst_a")
    return kb


def _families(store, kb):
    return [o.idea.family for o in annotate(store, kb, store.lineage_outcomes())]


@pytest.mark.parametrize("family_saved", [True, False])
def test_a_next_version_keeps_the_family_of_its_idea(tmp_path, families_kb, family_saved):
    store, kb = Store(tmp_path / "a.db"), families_kb
    assert describe_code(ANALYST, kb)["family"] == "momentum"  # the code alone says otherwise
    if family_saved:
        first, _ = save_pasted(store, kb, PRICE, lint(PRICE, kb))
    else:  # an alpha from before families were saved
        first = store.add_alpha(code_original=PRICE, code_inline=PRICE, ast_hash="old")[0]
    store.add_result(first.id, SimResult(sharpe=0.4), "FAIL")
    rows = len(store.ideas())
    child, _ = save_pasted(store, kb, ANALYST, lint(ANALYST, kb), parent_id=first.id)
    assert (child.version, _families(store, kb)) == (2, ["liquidity"])
    store.add_result(child.id, SimResult(sharpe=1.3), "PASS")  # also when it does better
    assert _families(store, kb) == ["liquidity"] and len(store.ideas()) == rows


def test_a_next_version_can_be_given_another_family(panel):
    first = _save(panel, OTHER, family="sentiment").json()["id"]
    child = _save(panel, GOOD, parent_id=first, family="value").json()["id"]
    assert _family(panel, first) == _family(panel, child) == "value"
    assert [i.family for i in panel.store.ideas()] == ["sentiment", "value"]  # nothing rewritten


# ---- which alpha is this a new version of? --------------------------------------------------
def test_check_offers_the_alpha_with_nearly_the_same_data(panel):
    first = _save(panel, GOOD).json()["id"]
    check = lambda code: panel.post("/api/check", json={"code": code}).json()["similar"]
    longer = GOOD.replace("63", "120")
    assert check(longer) == {"id": first, "version": 1}
    assert check(GOOD) is None  # that one is reported as "existing"
    assert check(OTHER) is None  # price data only
    child = _save(panel, longer, parent_id=first).json()["id"]
    assert check(GOOD.replace("63", "20")) == {"id": child, "version": 2}  # the newest version
    assert len(panel.store.alphas()) == 2  # checking saves nothing


def test_similar_alpha_ignores_blends_and_scalers(families_kb):
    kb = families_kb
    for name in ("s_a", "s_b", "s_c"):
        kb.fields[name] = FieldRecord(name, dataset="socialmedia_a")
    code = lambda *f: f"group_neutralize(rank({' + '.join(f'rank({x})' for x in f)}), sector)"
    old = [
        Alpha(id=1, code_original="", code_inline=code("s_a"), ast_hash="1"),
        Alpha(id=2, code_original="", code_inline=code("s_a", "s_b"), ast_hash="2"),
    ]
    near = lambda *f: getattr(similar_alpha(code(*f), old, kb), "id", None)
    assert near("s_a", "s_b", "close") == 2  # price data does not count
    assert near("s_a", "s_b", "s_c") == 2
    assert near("s_a", "s_c") is None  # one signal in common: a new blend
    assert near("anl_eps") is None and near("close") is None


def test_dropped_ideas_are_listed(panel):
    assert panel.get("/api/dropped").json() == []
    panel.store.add_dropped(
        round_id="r1", expression="rank(x)", reasons=["E004: no"], family="value"
    )
    (row,) = panel.get("/api/dropped").json()
    assert row["reasons"] == ["E004: no"] and row["round_id"] == "r1" and row["created"]
