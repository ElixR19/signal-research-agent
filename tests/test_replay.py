"""The rules asked again about the past, on an invented log."""

from typer.testing import CliRunner

from research_agent.cli import app
from research_agent.hurdles import Hurdles
from research_agent.replay import (
    CLOSING,
    Idea,
    Past,
    Replay,
    as_it_was,
    closed_ideas,
    report,
    tally,
)
from tests.test_blends import SIGNALS, full, log  # noqa: F401
from tests.test_research import lab, past  # noqa: F401


def idea(i, dataset="a", reason="x", dead=False, usable=False):
    return Idea(i, dataset, reason, dead, usable, 1.0)


def test_three_ways_to_close():
    ideas = [
        idea(1, dead=True),
        idea(2, dead=True, reason="y"),
        idea(3, usable=True, reason="z"),
        idea(4, dead=True),
        idea(5, usable=True),
        idea(6, dataset="b", dead=True),
        idea(7, dead=True),
    ]
    stopped = {n: closed_ideas(ideas, *how) for n, how in CLOSING.items()}
    now, in_a_row, by_reason = stopped.values()
    assert [i.id for i in now[0]] == [5, 7] and now[1] == {"a": 4}
    assert in_a_row == ([], {})
    both = [idea(i, dead=True, usable=i == 3) for i in range(1, 7)]  # failed, but one is usable
    assert closed_ideas(both, *CLOSING[list(CLOSING)[1]]) == ([], {"a": 6})
    assert [i.id for i in by_reason[0]] == [7] and by_reason[1] == {"x": 6}


def test_the_log_as_it_was_before_a_moment(full):  # noqa: F811
    third = sorted(full.store.alphas(), key=lambda a: a.id)[2]
    size = full.store.path.stat().st_size
    with as_it_was(full.store.path, third.created_at) as then:
        assert [a.id for a in then.alphas()] == [1, 2]
        assert {r.alpha_id for r in then.results()} <= {1, 2}
        folder = then.path.parent
    assert not folder.exists()
    assert len(full.store.alphas()) == 6 and full.store.path.stat().st_size == size


def test_a_blend_is_judged_with_what_was_known_before_it(full):  # noqa: F811
    replay = Replay(full.store, full.kb, Hurdles(), full.cache)
    first, second = replay.blends()
    # nothing had been learned before the first one: the starting discounts
    assert first.expected < first.real and not first.good
    # the second has a turned part, which no blend of the log had shown to be a problem yet
    rules = [r for r, allowed in second.verdicts.items() if allowed != second.allowed]
    assert set(rules) <= {"discount for any blend", "extra discount for a turned part"}


def test_ideas_know_what_came_of_them(full):  # noqa: F811
    found = {i.id: i for i in Replay(full.store, full.kb, Hurdles(), full.cache).ideas()}
    ids = full.ids
    assert set(found) == {ids[k] for k in SIGNALS}
    assert found[ids["value"]].usable and found[ids["options"]].usable
    assert not found[ids["buzz"]].usable  # it lost money as written
    assert "level" in found[ids["options"]].reason


def test_a_rule_is_right_when_it_stops_a_failure():
    rows = [Past(i, i % 2 == 0, 1.0, 1.0, {"r": True}, False) for i in range(1, 6)]
    t = tally(rows, lambda b: not b.allowed, lambda b: b.good)
    assert (t.right, t.wrong, t.verdict) == ([1, 3, 5], [2, 4], "helped")
    assert any("r: helped. Rightly stopped #1, #3, #5" in line for line in report(rows, []))
    assert tally(rows, lambda b: False, lambda b: b.good).verdict == "made no difference"


def test_the_command_changes_nothing(lab):  # noqa: F811
    lab.store.engine.dispose()
    before = lab.store.path.read_bytes()
    out = CliRunner().invoke(app, ["replay"])
    assert out.exit_code == 0, out.output
    assert "blends" in out.output and "Closed after 3 in a row that no blend can use" in out.output
    assert lab.store.path.read_bytes() == before and lab.brain.requests == []
