"""One research round from one click, against a fake BRAIN and a fake Gemini on invented data."""

import itertools
import json
import re
import shutil
import threading
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from research_agent.brain import Busy, CredentialStore, Ledger, RoundOver
from research_agent.brain.client import ALLOWED
from research_agent.brain.limits import MAX_ROUND_SIMULATIONS
from research_agent.demo.history import write_knowledge, write_log
from research_agent.demo.world import GHOST, DemoBrain, DemoGemini, blend, expression
from research_agent.llm import QuotaExceeded
from research_agent.profit import ProfitCache, brain_ids
from research_agent.research import Budget, summary
from research_agent.store import Store
from research_agent.ui.server import create_app
from tests.brain_fakes import Clock, make_client

SRC = Path(__file__).parents[1] / "src" / "research_agent"


@pytest.fixture(scope="module")
def past(tmp_path_factory):
    """The invented past, written once and copied for every test."""
    root = tmp_path_factory.mktemp("past")
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")
    brain, results = DemoBrain(), root / "private" / "results"
    store = Store.in_dir(results)
    write_log(store, ProfitCache(results), write_knowledge(root), brain)
    store.engine.dispose()
    return root, brain


@pytest.fixture
def lab(tmp_path, monkeypatch, past):
    """The dashboard on the invented past, with nothing sent anywhere."""
    shutil.copytree(past[0], tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    for var in ("DATA_DIR", "KNOWLEDGE_DIR", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM_MODEL", "demo-model")
    brain, clock, creds = DemoBrain(past[1].market), Clock(), CredentialStore()
    brain.codes, brain.submitted = dict(past[1].codes), list(past[1].submitted)
    creds.save("me@example.com", "pw-123")
    store = Store.in_dir(tmp_path / "private" / "results")
    cache = ProfitCache(tmp_path / "private" / "results")

    def seen():
        return {a.code_inline for a in store.alphas()} | {d.expression for d in store.dropped()}

    gemini = DemoGemini(seen)

    def app(autostart=False):
        made = create_app(
            tmp_path,
            client_factory=lambda c: gemini,
            credentials=creds,
            brain_factory=lambda c: make_client(
                brain, clock, credentials=creds, session_path=tmp_path / "private" / "s.json"
            ),
            autostart=autostart,
        )
        client = TestClient(made, base_url="http://127.0.0.1")
        client.app_, client.research = made, made.state.research
        return client

    panel = app()
    panel.brain, panel.gemini, panel.clock, panel.store = brain, gemini, clock, store
    panel.cache, panel.again, panel.creds = cache, app, creds
    panel.ledger = Ledger.in_dir(tmp_path / "private" / "results")
    return panel


def click(lab, runs=10):
    r = lab.post("/api/research/start", json={"max_runs": runs})
    assert r.status_code == 200, r.text
    return r.json()["round"]


def runs(lab):
    return sum(1 for p in lab.brain.requests if p == "POST /simulations")


def step(round_, key):
    return next(s for s in round_["steps"] if s["key"] == key)


def notes(round_, key):
    return " ".join(x["text"] + " " + " ".join(x["why"]) for x in step(round_, key)["lines"])


# ---- the model of a round -----------------------------------------------------------------
@pytest.mark.parametrize("answers", [True, False])
def test_a_round_asks_the_strong_model_and_shows_who_wrote_the_ideas(lab, monkeypatch, answers):
    monkeypatch.setenv("LLM_MODEL_STRONG", "strong-model")
    asked, real = [], lab.gemini.generate_json

    def ask(prompt, *, model=None, **kw):
        asked.append(model)
        return real(prompt, model=model if answers else "demo-model", **kw)

    monkeypatch.setattr(lab.gemini, "generate_json", ask)
    r = click(lab)
    wrote = "strong-model" if answers else "demo-model"
    assert asked == ["strong-model"] and r["model"] == wrote
    assert f"written by {wrote}" in step(r, "ideas")["note"]
    said = notes(r, "ideas")
    assert ("Strong could not answer" in said) is not answers
    rows = {m["model"]: m for m in lab.get("/api/track-record").json()["models"]}
    new = rows[wrote]
    assert new["written"] >= 12 and new["tested"] >= 4 and new["usable"] <= new["tested"]


# ---- a whole round ------------------------------------------------------------------------
def test_before_the_click_the_page_says_what_it_will_do_and_nothing_is_sent(lab):
    d = lab.get("/api/research").json()
    assert d["plan"]["max_runs"] == 10 and d["plan"]["remaining"] == 50 and not d["why_not"]
    assert len(d["plan"]["steps"]) == 6 and d["round"] is None
    assert [d["plan"][k] for k in ("ideas", "follow_ups", "blends")] == [5, 2, 3]
    assert lab.brain.requests == [] and lab.gemini.calls == 0


def test_a_full_round(lab):
    before = {a.id for a in lab.store.alphas()}
    r = click(lab)
    assert r["status"] == "done" and r["stop"] is None
    assert [s["status"] for s in r["steps"]] == ["done"] * 6
    ideas = [x for x in r["results"] if x["what"] == "idea"]
    blends = [x for x in r["results"] if x["what"] == "blend"]
    better = [x for x in r["results"] if x["what"] == "follow-up"]
    assert 4 <= len(ideas) <= 5 and len(better) <= 2 and len(blends) >= 2
    assert r["runs_used"] == 10 or "No other blend had room" in notes(r, "blends")
    assert lab.gemini.calls == 1
    assert runs(lab) == r["runs_used"] <= 10 == r["max_runs"]
    assert lab.ledger.used_today() == r["runs_used"]
    # every idea is explained, kept or not
    kinds = {x["tone"] for x in step(r, "ideas")["lines"]}
    assert kinds == {"info", "kept", "dropped"} and "demo_secret_sauce" in notes(r, "ideas")
    assert "Lite (demo-model) wrote these ideas." in notes(r, "ideas")
    # the new alphas have their histories, one request each
    new = {x["id"] for x in ideas + better}
    assert not new & before
    assert all(lab.cache.has(a, b) for a, b in brain_ids(lab.store).items() if a in new)
    asked = [p for p in lab.brain.requests if p.endswith("/pnl")]
    assert len(asked) == len(set(asked)) == len(new)
    # what was learned, and what to do next
    said = " ".join(n["text"] for n in r["summary"]["next"])
    if any(x["grade"] in ("PASS", "CHECK") for x in r["results"]):
        assert "Open it on BRAIN and click Check Submission." in said
    assert len(r["summary"]["learned"]) >= len(r["results"])
    # nothing goes on by itself, and nothing was marked as submitted
    assert lab.get("/api/research").json()["round"]["runs_used"] == r["runs_used"] == runs(lab)
    assert not new & set(lab.store.submitted())


@pytest.mark.parametrize(
    ("runs", "ideas", "follow_ups", "blends"),
    [
        (10, 5, 2, 3),
        (8, 4, 2, 2),
        (6, 3, 1, 2),
        (3, 1, 1, 1),
        (2, 1, 0, 1),
        (1, 1, 0, 0),
        (0, 0, 0, 0),
    ],
)
def test_how_a_round_shares_its_runs(runs, ideas, follow_ups, blends):
    b = Budget.of(runs)
    assert (b.ideas, b.follow_ups, b.blends) == (ideas, follow_ups, blends)


def test_follow_ups_are_new_versions_with_the_reason_written_first(lab):
    r = click(lab)
    rows = [x for x in r["results"] if x["what"] == "follow-up"]
    kept = {x["id"]: x for x in step(r, "follow_ups")["lines"] if x["tone"] == "kept"}
    assert rows and {x["id"] for x in rows} == set(kept)
    saved = {f.alpha_id: f for f in lab.store.follow_ups()}
    for row in rows:
        alpha, note = lab.store.get(row["id"]), saved[row["id"]]
        assert alpha.version == 2 and alpha.parent_id == note.parent_id
        assert alpha.change_note.startswith(f"follow-up of #{note.parent_id}: ")
        assert note.trigger and note.change and "One change: " in kept[row["id"]]["why"][0]
        assert row["learned"].startswith(f"Sharpe {row['sharpe']:.2f}, after ")
    # a blend never holds two versions of one signal
    line = {a.id: a.lineage_id for a in lab.store.alphas()}
    for row in r["results"]:
        parts = [line[int(p)] for p in row["parts"] or ()]
        assert len(parts) == len(set(parts))


def test_follow_ups_leave_the_runs_for_blends_alone(lab):
    r = click(lab, 6)
    what = [x["what"] for x in r["results"]]
    assert what[:4] == ["idea"] * 3 + ["follow-up"] and r["runs_used"] <= 6
    assert set(what[4:]) <= {"blend"}


def test_without_a_follow_up_the_runs_go_to_blends(lab):
    lab.research.tools.follow_ups = lambda _n: []
    r = click(lab)
    assert "go to blends" in notes(r, "follow_ups")
    assert not [x for x in r["results"] if x["what"] == "follow-up"]


def test_the_next_plan_and_the_switch_back_to_equal_shares(lab):
    asked = len(lab.brain.requests)
    plan = lab.get("/api/plan").json()
    mix = plan["mix"]
    assert plan["closing"] and all(
        x["label"] and x["why"].startswith(("Open: ", "Closed: ")) for x in plan["closing"]
    )
    assert sum(s["kind"] == "exploring" for s in mix["slots"]) == 4 and len(mix["slots"]) == 12
    assert all(r["why"] for r in mix["datasets"] + mix["forms"])
    assert len(lab.brain.requests) == asked and lab.gemini.calls == 0 and not lab.store.mixes()
    click(lab)
    assert len(lab.store.mixes()) == 1
    path = lab.store.path.parents[1] / "hurdles.toml"
    path.write_text("[rounds]\nadjust_plan = false\n", encoding="utf-8")
    assert lab.get("/api/plan").json()["mix"] is None


def test_simulations_run_one_at_a_time_and_five_seconds_apart(lab):
    seen, original = [], lab.brain.__class__.__call__

    def watch(brain, request):
        seen.append((lab.clock.now, request.method, request.url.path, lab.ledger.running()))
        return original(brain, request)

    lab.brain.transport = lambda: httpx.MockTransport(lambda req: watch(lab.brain, req))
    lab.brain.polls = 1
    click(lab)
    for i, (now, method, path, running) in enumerate(seen):
        if path == "/simulations" or path.endswith("/pnl"):
            if i and seen[i - 1][2] != "/authentication":
                assert now - seen[i - 1][0] >= 5
            assert (running is not None) == (method == "POST")
    posts = [i for i, s in enumerate(seen) if s[2] == "/simulations"]
    for a, b in itertools.pairwise(posts):  # the one before was read to the end
        assert any(s[2].endswith("/correlations/self") for s in seen[a:b])


def test_a_round_without_a_good_blend_leaves_the_runs_unused(lab):
    for name in list(brain_ids(lab.store)):
        lab.store.use_in_blends(name, False)
    lab.gemini.bank = [i for i in lab.gemini.bank if "partner_count" in i["expression"]] + [
        i for i in lab.gemini.bank if "forecast_count" in i["expression"]
    ]
    r = click(lab)
    assert r["status"] == "done" and all(x["what"] == "idea" for x in r["results"])
    assert r["runs_used"] == len(r["results"]) < 10 == r["max_runs"]
    assert "left unused" in r["no_blend"] and r["no_blend"] in r["summary"]["learned"]


def test_a_rejected_field_is_blocked_and_counts_as_a_run(lab):
    ghost = [i for i in lab.gemini.bank if GHOST in i["expression"]]
    others = [i for i in lab.gemini.bank if "partner_return" in i["expression"]]
    lab.gemini.bank = [*ghost, *others[:1]]
    r = click(lab)
    assert GHOST in r["blocked"] and "blocked list" in notes(r, "test")
    assert r["runs_used"] == runs(lab) >= 2 and r["status"] == "done"
    assert any(GHOST in x for x in r["summary"]["learned"])


# ---- ready to submit ----------------------------------------------------------------------
def test_an_alpha_that_passed_the_check_counts_as_submitted(lab):
    code = blend((0.5, "demo_lending_fee"), (0.5, "demo_review_score"))
    alpha = next(a for a in lab.store.alphas() if a.code_inline == code)
    assert lab.store.reserved() == set(lab.store.submitted())
    lab.store.add_submission(alpha.id, "passed")
    assert lab.store.ready() == {alpha.id} and alpha.id in lab.store.reserved()
    assert lab.get("/api/blends").json()["submitted"] == sorted(lab.store.reserved())
    d = lab.post("/api/generate", json={"dry_run": True}).json()
    assert any(f"#{alpha.id} passed BRAIN's check" in n for n in d["plan"]["notes"])
    row = next(r for r in lab.get("/api/history").json()["rows"] if r["id"] == alpha.id)
    assert row["ready"] and not row["submitted"]
    lab.gemini.bank = [
        {**lab.gemini.bank[0], "expression": expression("demo_review_score", "ts_mean({}, 20)")}
    ]
    d = lab.post("/api/generate", json={"dry_run": False}).json()
    assert f"#{alpha.id}, which is ready to submit," in " ".join(d["ideas"][0]["problems"])
    lab.store.mark_submitted(alpha.id)
    assert lab.store.ready() == set() and alpha.id in lab.store.reserved()


def test_missing_histories_of_submitted_and_ready_alphas_are_fetched_first(lab):
    done = next(iter(lab.store.submitted()))
    for f in lab.cache.folder.glob(f"{done}-*.json"):
        f.unlink()
    r = click(lab)
    brain_id = brain_ids(lab.store)[done]
    assert lab.brain.requests.count(f"GET /alphas/{brain_id}/recordsets/pnl") == 1
    assert lab.cache.has(done, brain_id) and "no runs used" in step(r, "histories")["note"]
    assert r["runs_used"] == runs(lab)


# ---- limits -------------------------------------------------------------------------------
def test_never_more_runs_than_are_left_today_or_than_the_page_showed(lab):
    for n in range(47):
        lab.ledger.finish(lab.ledger.start(50, alpha_id=n, ast_hash=str(n)), ok=True)
    assert lab.get("/api/research").json()["plan"]["max_runs"] == 3
    r = click(lab)
    assert r["max_runs"] == 3 and runs(lab) == 3 and lab.ledger.used_today() == 50
    assert lab.get("/api/research").json()["why_not"].startswith("No simulations left")
    assert lab.post("/api/research/start", json={"max_runs": 10}).status_code == 409
    assert lab.post("/api/research/start", json={"max_runs": 11}).status_code == 422
    assert runs(lab) == 3


def test_the_ledger_itself_refuses_an_eleventh_run_and_a_second_round(lab):
    ledger = lab.ledger
    ledger.begin_round("a", 99)
    with pytest.raises(Busy):
        ledger.begin_round("b", 10)
    for n in range(MAX_ROUND_SIMULATIONS):
        ledger.finish(ledger.start(50, alpha_id=n, ast_hash="x", round_id="a"), ok=True)
    with pytest.raises(RoundOver, match="all of its 10 runs"):
        ledger.start(50, alpha_id=1, ast_hash="x", round_id="a")
    assert ledger.used_today() == ledger.round_used("a") == 10
    ledger.save_round("a", "{}", "done")
    ledger.begin_round("b", 10)
    with pytest.raises(RoundOver, match="not active"):
        ledger.start(50, alpha_id=1, ast_hash="x", round_id="a")
    assert not ledger.save_round("a", "{}")  # an ended round never comes back


def test_two_starts_at_once_give_one_round(lab):
    held, go = threading.Event(), threading.Event()

    def slow():
        held.set()
        go.wait(10)

    lab.gemini.sleep = slow
    first, second = lab.again(autostart=True), lab.again(autostart=True)
    assert first.post("/api/research/start", json={"max_runs": 10}).status_code == 200
    assert held.wait(5)
    again = first.post("/api/research/start", json={"max_runs": 10})
    assert again.status_code == 409 and "already running" in again.json()["detail"]
    other = second.post("/api/research/start", json={"max_runs": 10})  # another dashboard
    assert other.status_code == 409 and second.get("/api/research").json()["why_not"]
    assert first.post("/api/research/stop", json={}).json()["round"]["stopping"]
    go.set()
    first.research._thread.join(10)
    r = first.get("/api/research").json()["round"]
    assert r["status"] == "stopped" and runs(lab) == 0 and lab.gemini.calls == 1
    assert r["untested"] and "Saved but not tested" in r["summary"]["next"][-1]["text"]


# ---- ending early -------------------------------------------------------------------------
def on_run(lab, n, act):
    """Do something when BRAIN gets the n-th simulation."""
    original = lab.brain._simulate

    def simulate(code):
        if runs(lab) == n:
            act()
        return original(code)

    lab.brain._simulate = simulate


def test_stop_finishes_the_current_run_and_keeps_every_result(lab):
    on_run(lab, 2, lambda: lab.research.stop())
    r = click(lab)
    assert r["status"] == "stopped" and r["stop"]["kind"] == "user"
    assert runs(lab) == 2 == len(r["results"]) and len(r["untested"]) == 3
    assert all(lab.store.latest_result(x["id"]) for x in r["results"])
    assert step(r, "test")["status"] == "stopped" and step(r, "blends")["status"] == "waiting"
    assert lab.post("/api/research/stop", json={}).status_code == 409


def test_it_stops_when_the_sign_in_has_expired(lab):
    def expire():
        lab.brain.signed_in = False

    on_run(lab, 3, lambda: None)
    done = lab.brain._simulate

    def simulate(code):
        out = done(code)
        if runs(lab) == 2:
            lab.clock.now += 5 * 3600  # the session ends, and BRAIN wants more than a password
            expire()
        return out

    lab.brain._simulate = simulate
    r = click(lab)
    assert r["status"] == "stopped" and r["stop"]["kind"] == "auth"
    assert runs(lab) == 2 and len(r["untested"]) >= 3
    assert "Sign in again" in r["summary"]["next"][0]["text"]


@pytest.mark.parametrize(
    ("answers", "kind", "used"),
    [
        ([httpx.Response(400, json={"detail": "server trouble"})] * 2, "brain", 2),
        ([httpx.Response(429, headers={"Retry-After": "1"})] * 4, "rate", 1),
    ],
)
def test_it_stops_after_two_errors_or_a_rate_limit(lab, answers, kind, used):
    lab.brain.answers = list(answers)
    r = click(lab)
    assert r["status"] == "stopped" and r["stop"]["kind"] == kind and r["runs_used"] == used
    assert not r["results"] and len(r["untested"]) == 5 - used


def test_one_error_is_not_the_end(lab):
    lab.brain.answers = [httpx.Response(400, json={"detail": "server trouble"})]
    r = click(lab)
    assert r["status"] == "done" and "server trouble" in notes(r, "test")


def test_it_stops_when_the_gemini_budget_is_used_up(lab):
    lab.gemini.fail = QuotaExceeded("450 of 450 used")
    r = click(lab)
    assert r["stop"]["kind"] == "gemini" and lab.brain.requests == [] and not r["results"]


def test_after_a_restart_it_shows_where_it_stopped_and_does_not_go_on(lab):
    class Killed(BaseException):
        pass

    def die():
        raise Killed

    on_run(lab, 3, die)
    with pytest.raises(Killed):
        lab.research.start(10)
    lab.brain._simulate = DemoBrain._simulate.__get__(lab.brain)
    fresh = lab.again()
    with lab.ledger._db() as db:  # the dashboard has been closed for a while
        db.execute("UPDATE rounds SET beat = beat - 60")
        db.execute("UPDATE runs SET status = 'error'")
    r = fresh.get("/api/research").json()["round"]
    assert r["status"] == "interrupted" and r["stop"]["kind"] == "closed"
    assert len(r["results"]) == 2 and step(r, "test")["status"] == "stopped"
    assert runs(lab) == 3 == r["runs_used"]  # looking at it starts nothing
    new = fresh.post("/api/research/start", json={"max_runs": 10}).json()["round"]
    assert new["round_id"] != r["round_id"] and new["runs_used"] <= 10


def test_closing_the_dashboard_ends_the_round_at_once(lab):
    on_run(lab, 2, lambda: lab.research.close())
    r = click(lab)
    assert r["status"] == "interrupted" and runs(lab) == 2


def test_it_needs_a_login(lab):
    lab.creds.delete()
    assert "Not signed in" in lab.get("/api/research").json()["why_not"]
    assert lab.post("/api/research/start", json={"max_runs": 10}).status_code == 409


# ---- never submits ------------------------------------------------------------------------
def test_there_is_no_way_to_submit(lab):
    click(lab)
    assert not [p for p in lab.brain.requests if "submi" in p.lower()]
    allowed = json.dumps([[m, rx.pattern] for m, rx in ALLOWED])
    assert "submi" not in allowed.lower()
    for path in SRC.rglob("*.py"):  # no code builds such an address either
        assert not re.search(r"alphas/[^\"'\s]*/submit\b", path.read_text(encoding="utf-8")), path


def test_a_good_idea_with_few_stocks_is_explained():
    row = {"id": 5, "what": "idea", "grade": "NEAR_MISS", "near": True, "missed": ["Sharpe"]}
    row |= {"learned": "Not used in blends: few stocks.", "filled": "rank(ts_backfill(x, 120))"}
    state = {"results": [row], "stop": None, "blocked": [], "no_blend": None, "untested": []}
    first = summary(state, "done")["next"][0]
    assert "covers too few stocks" in first["text"] and first["code"] == row["filled"]


def test_the_round_says_why_a_good_idea_is_not_blended(lab):
    r = lab.research
    r._state = {"results": [{"id": 5, "what": "idea", "learned": "Good enough to use in a blend."}]}
    thin = {"id": 5, "thin": True, "why": "it holds few stocks", "filled": "code"}
    r._not_for_blends([thin])
    assert r._state["results"][0]["learned"].startswith("Good enough")  # a weak one: no fuss
    r._not_for_blends([thin | {"scores_well": True}])
    assert r._state["results"][0]["learned"] == "Not used in blends: it holds few stocks."
    r._state = None
