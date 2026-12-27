"""The track record: everything counted from the log, and nothing private in it."""

import json

from research_agent.brain import CredentialStore
from research_agent.demo.history import BETTER, BLENDS, DROPPED, ROUNDS
from research_agent.track_record import UNCLEAR, kind_of_reason
from tests.test_research import lab, past  # noqa: F401  (fixtures)


def test_the_counts_add_up(lab):  # noqa: F811
    aside = sum(reason.startswith(BETTER) for *_, reason in DROPPED)
    d = lab.get("/api/track-record").json()
    ideas, blends = d["sources"][0], d["sources"][1]
    tested = sum(len(names) for names in ROUNDS.values())
    assert ideas["written"] == tested + len(DROPPED) and ideas["tested"] == tested
    assert ideas["set_aside"] == aside and ideas["dropped"] == len(DROPPED) - aside
    assert blends["written"] == blends["tested"] == len(BLENDS)
    assert blends["submitted"] == blends["passed_check"] == 1
    totals = {s["key"]: s["total"] for s in d["stages"]}
    for key, total in totals.items():
        assert total == sum(s[key] for s in d["sources"])
    assert totals["written"] >= totals["tested"] >= totals["passed_here"] >= totals["submitted"]
    assert sum(c["count"] for c in d["caught"]) == len(DROPPED) - aside


def test_estimates_stand_next_to_the_real_sharpe(lab):  # noqa: F811
    d = lab.get("/api/track-record").json()
    assert len(d["blends"]) == len(BLENDS)
    for b in d["blends"]:
        assert b["real"] == lab.store.latest_result(b["id"]).sharpe
        assert abs(b["real"] - b["estimate"] - b["gap"]) < 0.011
    assert abs(d["average_gap"] - sum(b["gap"] for b in d["blends"]) / len(BLENDS)) < 0.011


def test_no_expression_or_field_name_leaves_the_log(lab):  # noqa: F811
    text = json.dumps(lab.get("/api/track-record").json())
    assert "demo_" not in text and "rank(" not in text and "ts_" not in text


def test_an_empty_log_has_an_empty_record(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from research_agent.ui.server import create_app

    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    monkeypatch.delenv("DATA_DIR", raising=False)
    app = create_app(tmp_path, credentials=CredentialStore(), autostart=False)
    d = TestClient(app, base_url="http://127.0.0.1").get("/api/track-record").json()
    assert d["since"] is None and d["blends"] == [] and d["caught"] == []


def test_every_reason_has_a_plain_name():
    for reason, words in (
        ("a submitted alpha already uses x", "submitted alpha"),
        ("#4, which is ready to submit, already uses x", "submitted alpha"),
        ("made-up over price or market value is used up (you can allow it)", "submitted alpha"),
        ("the same signal as alpha #3, which failed: only the lookback differs", "tested before"),
        ("a blend: each signal is tested alone first, then blended", "not tested alone"),
        ("the idea says it buys high x, but the code shorts it", "opposite"),
        ("the text is about tone, but the data is only a share price", "something it is not"),
        ("W114: adds a price to a ratio", "different units"),
        ("fields not in the knowledge base: x", "does not exist"),
        ("E001: forbidden operator 'x'", "rule of the language"),
    ):
        assert words in kind_of_reason(reason)
    assert kind_of_reason("idea 3: invalid") == UNCLEAR
