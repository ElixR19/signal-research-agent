"""simulate_alpha end to end against the fake BRAIN: lint gate, cap, recording, rejected fields."""

import shutil
from collections import Counter
from pathlib import Path

import pytest

from research_agent.brain import CapReached, CredentialStore, Ledger, NotLoggedIn
from research_agent.brain.runner import LintRefused, simulate_alpha
from research_agent.generate import select_fields
from research_agent.hurdles import Hurdles
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.rejected import fields_in_error, load_rejected
from research_agent.lint import lint
from research_agent.store import Store
from tests.brain_fakes import Clock, FakeBrain, make_client

FIXTURES = Path(__file__).parent / "fixtures"
GOOD = "group_neutralize(rank(ts_delta(anl_example_value, 63)), subindustry)"


@pytest.fixture
def env(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    shutil.copy(FIXTURES / "sample_kb.md", knowledge / "sample_kb.md")
    kb = KnowledgeBase(knowledge).load()
    store = Store(tmp_path / "alphas.db")
    clock = Clock()
    fake = FakeBrain()
    return {
        "kb": kb,
        "knowledge": knowledge,
        "store": store,
        "clock": clock,
        "fake": fake,
        "ledger": Ledger(tmp_path / "brain.db", clock=clock),
        "client": make_client(fake, clock),
    }


def add(store, kb, code):
    lr = lint(code, kb)
    alpha, _ = store.add_alpha(
        code_original=code, code_inline=lr.inlined or code, ast_hash=lr.ast_hash or code
    )
    return alpha.id


def run(env, alpha_id, **kw):
    phases = []
    out = simulate_alpha(
        client=kw.pop("client", env["client"]),
        ledger=env["ledger"],
        store=env["store"],
        kb=env["kb"],
        hurdles=Hurdles(),
        alpha_id=alpha_id,
        cap=kw.pop("cap", 50),
        knowledge_dir=env["knowledge"],
        on_progress=lambda p, e: phases.append(p),
        clock=env["clock"],
    )
    return out, phases


def test_simulation_is_recorded_graded_and_diagnosed(env):
    aid = add(env["store"], env["kb"], GOOD)
    out, phases = run(env, aid)
    assert out.ok and out.brain_alpha_id == "AbC123"
    assert out.evaluation.grade == "FAIL"
    assert out.plan is not None and out.plan.candidates  # fixer proposes the next version
    latest = env["store"].latest_result(aid)
    assert latest.sharpe == 0.92 and latest.sub_universe_sharpe == -0.3
    row = env["store"].results_for(aid)[-1]
    assert row.grade == "FAIL" and row.raw_text.startswith('{"source":"BRAIN API"')
    runs = env["ledger"].recent()
    assert [(r.status, r.brain_alpha_id) for r in runs] == [("done", "AbC123")]
    assert env["ledger"].used_today() == 1 and env["ledger"].running() is None
    assert phases[0] == "signing in" and phases[-1] == "done"
    sent = next(r for r in env["fake"].requests if r.url.path == "/simulations")
    assert b"anl_example_value" in sent.content


def test_a_tiny_number_is_sent_as_a_plain_decimal(env):
    """Whatever wrote the formula, and also when an older log still holds the exponent."""
    code = "group_neutralize(rank(ts_delta(anl_example_value / (close + 1e-09), 63)), sector)"
    alpha, _ = env["store"].add_alpha(code_original=code, code_inline=code, ast_hash="old")
    out, _ = run(env, alpha.id)
    sent = next(r for r in env["fake"].requests if r.url.path == "/simulations")
    assert out.ok and b"0.000000001" in sent.content and b"1e-09" not in sent.content


def test_lint_errors_are_never_sent(env):
    aid = add(env["store"], env["kb"], "group_neutralize(rank(ts_min(close, 5)), sector)")
    with pytest.raises(LintRefused, match="E001"):
        run(env, aid)
    assert env["fake"].requests == [] and env["ledger"].used_today() == 0


def test_not_logged_in_stops_before_counting(env):
    aid = add(env["store"], env["kb"], GOOD)
    client = make_client(env["fake"], env["clock"], credentials=CredentialStore(service="empty"))
    with pytest.raises(NotLoggedIn):
        run(env, aid, client=client)
    assert env["ledger"].used_today() == 0


def test_cap_reached_sends_no_simulation(env):
    aid = add(env["store"], env["kb"], GOOD)
    run(env, aid)
    with pytest.raises(CapReached):
        run(env, aid, cap=1)
    assert [p for p in env["fake"].paths() if p == "POST /simulations"] == ["POST /simulations"]


def test_invalid_field_is_surfaced_and_never_suggested_again(env):
    code = "group_neutralize(rank(ts_delta(anl_example_value, 63)), subindustry)"
    aid = add(env["store"], env["kb"], code)
    env["fake"].poll_retry_after = []
    env["fake"].final = {"status": "ERROR", "message": "Invalid data field anl_example_value"}
    out, _ = run(env, aid)
    assert not out.ok and not out.transient
    assert out.error == "Invalid data field anl_example_value"
    assert out.rejected_fields == ["anl_example_value"]
    assert env["store"].results_for(aid) == []
    runs = env["ledger"].recent()
    assert runs[0].status == "error" and "Invalid data field" in runs[0].error

    assert "anl_example_value" in load_rejected(env["knowledge"])
    kb = KnowledgeBase(env["knowledge"]).load()  # reload picks up the rejected list
    lr = lint(code, kb)
    assert not lr.ok and any(e.code == "E014" for e in lr.errors)
    offered = [f for names in select_fields(kb, Counter()).values() for f in names]
    assert "anl_example_value" not in offered


def test_server_trouble_is_a_transient_failure(env):
    import httpx

    env["fake"].sim_responses = [httpx.Response(503) for _ in range(5)]
    aid = add(env["store"], env["kb"], GOOD)
    out, _ = run(env, aid)
    assert not out.ok and out.transient and "503" in out.error
    assert env["ledger"].running() is None and env["ledger"].used_today() == 1


@pytest.mark.parametrize(
    ("message", "fields"),
    [
        (
            "Invalid data field mdl_example_capeff",
            ["mdl_example_capeff"],
        ),
        ("invalid field: 'foo_bar'", ["foo_bar"]),
        ('Unknown data field "nws_x" in expression', ["nws_x"]),
        ("Data field abc_def does not exist", ["abc_def"]),
        ('Found unused variables "part_base"', []),
        (None, []),
    ],
)
def test_fields_in_error(message, fields):
    assert fields_in_error(message) == fields
