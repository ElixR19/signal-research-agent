"""Downloading and reading profit histories (fake BRAIN only)."""

import json
import random
from datetime import date, timedelta

import httpx
import pytest

from research_agent.brain import Ledger
from research_agent.brain.client import ALLOWED
from research_agent.profit import (
    HistoryError,
    ProfitCache,
    brain_ids,
    daily_profits,
    parse_pnl,
    sharpe_of,
    to_daily,
)
from research_agent.results import SimResult
from tests.test_brain_cli_ui import project  # noqa: F401  (fixture)
from tests.test_panel_dashboard import LOGIN, panel  # noqa: F401  (fixtures)


def table(values, names=("date", "pnl"), cumulative=True):
    rows, total, day = [], 0.0, date(2019, 1, 2)
    for v in values:
        total += v
        rows.append([day.isoformat(), total if cumulative else v])
        day += timedelta(days=3 if day.weekday() == 4 else 1)
    return {"schema": {"properties": [{"name": n} for n in names]}, "records": rows}


def noise(seed, n=600, mean=0.05):
    rnd = random.Random(seed)
    return [rnd.gauss(mean, 1) for _ in range(n)]


def add(store, n, brain_id, sharpe=1.0):
    alpha, _ = store.add_alpha(code_original=f"x{n}", code_inline=f"x{n}", ast_hash=f"x{n}")
    raw = json.dumps({"source": "BRAIN API", "brain_alpha_id": brain_id}, separators=(",", ":"))
    store.add_result(alpha.id, SimResult(sharpe=sharpe), "FAIL", raw_text=raw)
    return alpha.id


# ---- reading ----------------------------------------------------------------------------------
@pytest.mark.parametrize("cumulative", [True, False])
def test_running_totals_and_daily_numbers_are_told_apart_by_the_sharpe(cumulative):
    values = noise(1)
    points = parse_pnl(table(values, cumulative=cumulative))
    daily = to_daily(points, sharpe_of(values))
    assert daily.kind == ("cumulative" if cumulative else "daily")
    assert daily.sharpe == pytest.approx(sharpe_of(values), abs=0.05)
    with pytest.raises(HistoryError, match="but BRAIN says 9.00"):
        to_daily(points, 9.0)
    with pytest.raises(HistoryError, match="cannot be checked"):
        to_daily(points, None)


@pytest.mark.parametrize(
    ("data", "why"),
    [
        ({"detail": "x"}, "no table we can read .*detail"),
        ([1, 2], "no table"),
        (table(noise(1), names=("day", "profit")), "it has: day, profit"),
        (table(noise(1)[:20]), "too short: 20 days"),
        ({**table(noise(1)), "records": [["soon", 1.0]]}, "cannot read"),
    ],
)
def test_an_unexpected_reply_is_refused_with_a_reason(data, why):
    with pytest.raises(HistoryError, match=why):
        parse_pnl(data)


# ---- downloading ------------------------------------------------------------------------------
@pytest.fixture
def ready(panel):  # noqa: F811
    panel.creds.save(LOGIN["email"], LOGIN["password"])
    s, f = panel.store, panel.fake
    for n, brain_id in enumerate(("Own1", "Own2", "Own3")):
        values = noise(n)
        add(s, n, brain_id, sharpe_of(values))
        f.pnl[brain_id] = table(values)
    s.add_result(1, SimResult(sharpe=1.0), "FAIL")  # typed in by hand: no BRAIN id, no change
    panel.cache = ProfitCache(s.path.parent)
    return panel


def asked(panel):  # noqa: F811
    return [p.split("/")[2] for p in panel.fake.paths() if p.endswith("/pnl")]


def test_only_own_alphas_are_read_once_and_five_seconds_apart(ready):
    d = ready.get("/api/profits").json()
    assert (d["status"], d["have"], d["own"], d["missing"], d["seconds"]) == ("idle", 0, 3, 3, 10)
    assert asked(ready) == []  # nothing without a click
    d = ready.post("/api/profits/fetch", json={}).json()
    assert (d["status"], d["done"], d["missing"]) == ("done", 3, 0)
    assert asked(ready) == ["Own1", "Own2", "Own3"]
    assert ready.clock.sleeps == [5.0, 5.0]
    assert len(daily_profits(ready.store, ready.cache)[0]) == 3
    assert ready.post("/api/profits/fetch", json={}).status_code == 409  # never asked twice
    assert len(asked(ready)) == 3
    assert all(p.parent.parent == ready.store.path.parent for p in ready.cache.folder.iterdir())


def test_retry_after_is_obeyed(ready):
    ready.fake.pnl["Own1"] = [
        httpx.Response(429, headers={"Retry-After": "40"}),
        httpx.Response(200, headers={"Retry-After": "7"}),
        table(noise(0)),
    ]
    assert ready.post("/api/profits/fetch", json={}).json()["status"] == "done"
    assert ready.clock.sleeps[:2] == [40.0, 7.0]


def test_the_first_problem_stops_it_and_keeps_what_was_saved(ready):
    ready.fake.pnl["Own2"] = {"detail": "new shape"}
    d = ready.post("/api/profits/fetch", json={}).json()
    assert d["status"] == "error" and "alpha #2" in d["message"] and "1 of 3 saved" in d["message"]
    assert asked(ready) == ["Own1", "Own2"]
    ready.post("/api/profits/fetch", json={})  # the one that failed is now tried last
    assert asked(ready)[2:] == ["Own3", "Own2"]
    ready.fake.pnl["Own2"] = httpx.Response(404, json={"detail": "Not found."})
    d = ready.post("/api/profits/fetch", json={}).json()
    assert "HTTP 404 (Not found.)" in d["message"]


def test_it_never_runs_next_to_a_simulation(ready):
    ledger = Ledger.in_dir(ready.store.path.parent)
    run = ledger.start(50, alpha_id=1, ast_hash="x")
    assert ready.post("/api/profits/fetch", json={}).status_code == 409
    ledger.finish(run, ok=True)
    with ready.profits.lock:  # the panel's own simulation holds it for as long as it runs
        assert ready.post("/api/profits/fetch", json={}).status_code == 409
    assert asked(ready) == []


def test_stop_and_sign_in(ready):
    ready.fake.auth = "persona"
    d = ready.post("/api/profits/fetch", json={}).json()
    assert d["status"] == "error" and "biometric" in d["message"] and asked(ready) == []
    ready.fake.auth = "ok"
    sleep = ready.clock.sleep
    ready.clock.sleep = lambda s: (sleep(s), ready.profits.stop())
    d = ready.post("/api/profits/fetch", json={}).json()
    assert (d["status"], d["done"]) == ("stopped", 1)
    ready.creds.delete()
    assert ready.post("/api/profits/fetch", json={}).status_code == 409


def test_ids_come_from_the_log_only(ready):
    assert brain_ids(ready.store) == {1: "Own1", 2: "Own2", 3: "Own3"}
    add(ready.store, 9, "../authentication")
    assert 4 not in brain_ids(ready.store)
    assert not any(rx.match("/alphas/A/submit") for _, rx in ALLOWED)
