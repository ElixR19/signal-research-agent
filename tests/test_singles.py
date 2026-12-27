"""The page's button for the user's own single tests, with invented reasons and data."""

import json

import httpx
import pytest

from research_agent.brain.limits import MAX_ROUND_SIMULATIONS
from research_agent.demo.world import FIELDS, GHOST, expression
from research_agent.hurdles import load_hurdles
from research_agent.knowledge import KnowledgeBase
from research_agent.lint import lint
from research_agent.singles import single_tests
from research_agent.themes import load_themes
from tests.test_research import click, lab, past, runs  # noqa: F401

CORES = ("ts_mean({}, 70)", "ts_delta({}, 90)")


@pytest.fixture
def listed(lab):  # noqa: F811
    """A list of twelve tests on fields and forms that the log does not have."""
    seen = {a.code_inline for a in lab.store.alphas()}
    codes = [expression(f.name, core) for f in FIELDS for core in CORES]
    lab.tests = [(f"Reason {i}", c) for i, c in enumerate([c for c in codes if c not in seen][:12])]

    def write(tests, ticked=()):
        folder = lab.store.path.parents[1]
        rows = "".join(f"  {json.dumps(list(t))},\n" for t in tests)
        (folder / "hurdles.toml").write_text(f"[rounds]\none_tests = [\n{rows}]\n", "utf-8")
        lines = [f"- [{'x' if n in ticked else ' '}] {n}: it is known to work." for n, _ in tests]
        (folder / "idea_themes.md").write_text("\n".join(lines), encoding="utf-8")

    lab.write = write
    write(lab.tests)
    return lab


def look(lab):  # noqa: F811
    return lab.get("/api/single-tests").json()


def run(lab, n=MAX_ROUND_SIMULATIONS):  # noqa: F811
    """One click; the jobs run here, as there is no background thread in these tests."""
    r = lab.post("/api/single-tests/run", json={"max_runs": n})
    lab.app_.state.brain_queue.run_pending()
    return r


def test_looking_starts_nothing(listed):
    d = look(listed)
    can = [t for t in d["tests"] if t["state"] == "waits"]
    assert [t["name"] for t in d["tests"]] == [n for n, _ in listed.tests]
    assert d["waiting"] == len(can) and d["next"] == min(10, len(can)) and d["why_not"] is None
    assert runs(listed) == 0 and listed.brain.requests == []


def test_one_click_runs_ten_at_most_and_each_test_only_once(listed):
    d, before = look(listed), len(listed.store.alphas())
    assert d["waiting"] > 10
    r = run(listed)
    assert r.status_code == 200 and r.json()["busy"] and runs(listed) == 10
    assert listed.post("/api/single-tests/run", json={"max_runs": 11}).status_code == 422
    d = look(listed)
    done = [t for t in d["tests"] if t["state"] == "tested"]
    assert len(done) == 10 and all(t["sharpe"] is not None and t["grade"] for t in done)
    assert all(t["useful"] is None for t in done)  # not known without the daily profits
    assert "one test of a new reason: Reason 0" in listed.store.get(done[0]["alpha_id"]).change_note
    rest = d["next"]
    run(listed)
    assert runs(listed) == 10 + rest == len(listed.store.alphas()) - before
    assert run(listed).status_code == 409 and runs(listed) == 10 + rest
    listed.post("/api/profits/fetch", json={})
    assert all(t["useful"] in (True, False) for t in look(listed)["tests"] if t["grade"])


def test_never_more_than_the_page_showed_or_than_are_left_today(listed):
    run(listed, 2)
    assert runs(listed) == 2
    for n in range(45):
        listed.ledger.finish(listed.ledger.start(50, alpha_id=n, ast_hash=str(n)), ok=True)
    assert look(listed)["next"] == 3
    run(listed)
    assert runs(listed) == 5 and listed.ledger.used_today() == 50
    assert look(listed)["why_not"].startswith("No simulations left")
    assert run(listed).status_code == 409 and runs(listed) == 5


def test_it_waits_for_a_round_for_a_login_and_for_another_run(listed, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(listed.research, "snapshot", lambda: {"status": "running"})
        assert run(listed).status_code == 409 and "round is running" in look(listed)["why_not"]
    call = listed.ledger.start(50, alpha_id=1, ast_hash="x")
    assert run(listed).status_code == 409 and "still running" in look(listed)["why_not"]
    listed.ledger.finish(call, ok=True)
    listed.creds.delete()
    assert run(listed).status_code == 409 and "sign in" in look(listed)["why_not"]
    assert runs(listed) == 0


def test_one_that_cannot_run_does_not_hold_up_the_others(listed):
    good = listed.tests[0]
    listed.write(
        [
            ("Broken", "group_neutralize(rank("),
            ("Unknown", "group_neutralize(rank(ts_mean(no_such_field, 60)), sector)"),
            ("Used", listed.tests[1][1]),
            good,
            ("Again", good[1]),
        ],
        ticked=["Used"],
    )
    d = look(listed)
    assert [t["state"] for t in d["tests"]] == ["blocked"] * 3 + ["waits", "blocked"]
    assert all(t["why"] for t in d["tests"] if t["state"] == "blocked") and d["next"] == 1
    run(listed)
    assert runs(listed) == 1 and look(listed)["waiting"] == 0


def test_only_the_same_code_counts_as_the_test(listed):
    _, code = listed.tests[0]
    for other in (code.replace("70", "80"), code.replace("rank(", "rank(-", 1), code):
        assert look(listed)["tests"][0]["state"] != "tested"
        a, _ = listed.store.add_alpha(
            code_original=other, code_inline=other, ast_hash=lint(other).ast_hash
        )
        listed.post("/api/brain/simulate", json={"alpha_id": a.id})
        listed.app_.state.brain_queue.run_pending()
    first = look(listed)["tests"][0]
    assert first["state"] == "tested" and first["alpha_id"] == a.id


def test_one_that_never_reached_brain_still_waits(listed):
    listed.brain.answers = [httpx.Response(503)] * 100
    run(listed, 1)
    d = look(listed)
    assert d["tests"][0]["state"] == "waits" and d["tests"][0]["alpha_id"]
    before = len(listed.store.alphas())
    listed.brain.answers = []
    run(listed, 1)
    assert look(listed)["tests"][0]["state"] == "tested"
    assert len(listed.store.alphas()) == before


def test_a_rejected_field_cannot_run_again(listed):
    listed.write([("Ghost", expression(GHOST)), listed.tests[0]])
    run(listed, 1)
    assert [t["state"] for t in look(listed)["tests"]] == ["blocked", "waits"]


def test_a_round_still_takes_one_and_the_page_shows_its_result(listed):
    r = click(listed)
    mine = [t for t in look(listed)["tests"] if t["alpha_id"]]
    assert len(mine) == 1 and mine[0]["state"] == "tested"
    assert mine[0]["alpha_id"] in {x["id"] for x in r["results"]}


def test_a_result_that_arrives_while_the_page_is_read_does_no_harm(listed, monkeypatch):
    run(listed)
    root = listed.store.path.parents[2]
    kb = KnowledgeBase(root / "private" / "knowledge").load()
    hurdles, themes = load_hurdles(root), load_themes(root, listed.store, kb)
    monkeypatch.setattr(listed.store, "results", list)  # read a moment before it was saved
    first = single_tests(kb, listed.store, hurdles, themes=themes)[0]
    assert first.state == "tested" and first.grade
