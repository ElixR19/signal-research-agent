"""How many stocks a field covers, learned from what the tested signals held."""

import pytest
from typer.testing import CliRunner

from research_agent.cli import _load_kb, app
from research_agent.coverage import add_learned, learned_coverage
from research_agent.knowledge.parser import FieldRecord
from tests.test_blends import ONE, Log, profit
from tests.test_research import lab, past  # noqa: F401  (fixtures)


@pytest.fixture
def log(tmp_path):
    log = Log(tmp_path)
    for name, dataset, coverage in (
        ("cap", "pv_base", 1.0),
        ("wide", "analyst_a", 0.5),
        ("other", "analyst_a", 0.9),
        ("narrow", "analyst_a", 0.9),
        ("unnoted", "analyst_a", None),
        ("news_tone", "news_a", 0.9),
    ):
        log.kb.fields[name] = FieldRecord(name, dataset=dataset, coverage=coverage)
    return log


def run(log, core, stocks):
    return log.add(ONE.format(core), profit(1, 0.5), stocks=stocks, save=False)


def shares(log):
    return {f: x.share for f, x in learned_coverage(log.kb, log.store, 3000).items()}


def test_every_field_covers_at_least_what_the_signal_held(log):
    assert shares(log) == {}
    i = run(log, "ts_rank(wide / other, 250)", 2400)
    assert shares(log) == {"wide": 0.8}  # 90% for the other one may still be right
    add_learned(log.kb, log.store, 3000)
    assert log.kb.fields["wide"].coverage == 0.8 and log.kb.fields["other"].coverage == 0.9
    assert (log.kb.learned["wide"].noted, log.kb.learned["wide"].alpha) == (0.5, i)
    run(log, "ts_mean(wide / cap, 20)", 3140)  # the largest of all counts, and never over 100%
    assert shares(log)["wide"] == 1.0


def test_it_comes_down_only_when_two_forms_blame_the_same_field(log):
    run(log, "ts_rank(narrow / other, 250)", 900)
    assert shares(log) == {}  # either of the two may be to blame
    run(log, "ts_mean(other / cap, 20)", 2700)
    assert shares(log) == {}  # now it is clear, but one form of formula may be the reason
    run(log, "ts_rank(narrow / cap, 120)", 870)
    assert shares(log) == {}  # the same form again
    run(log, "ts_mean(narrow / cap, 20)", 960)
    assert shares(log) == {"narrow": 0.32}


def test_one_good_run_is_enough_to_keep_it_up(log):
    run(log, "ts_rank(narrow / cap, 250)", 900)
    run(log, "-ts_std_dev(narrow / cap, 120)", 900)
    assert shares(log) == {"narrow": 0.3}
    run(log, "ts_mean(narrow / cap, 20)", 2650)
    assert shares(log) == {}


def test_without_a_note_one_clear_run_is_enough(log):
    run(log, "ts_mean(unnoted / narrow, 20)", 1200)
    assert shares(log) == {}
    run(log, "ts_mean(unnoted / cap, 20)", 1260)
    assert shares(log) == {"unnoted": 0.42}


@pytest.mark.parametrize(
    "core",
    [
        "ts_mean(if_else(is_nan(wide), other, wide), 20)",
        "ts_mean(max(wide, other), 20)",
        "ts_mean(group_mean(wide, sector), 20)",
    ],
)
def test_a_formula_that_fills_gaps_says_nothing(log, core):
    run(log, core, 2700)
    assert "wide" not in shares(log)


def test_news_that_comes_and_goes_is_no_proof_of_few_stocks(log):
    run(log, "ts_mean(news_tone, 5)", 900)
    run(log, "ts_rank(news_tone, 5)", 900)
    assert shares(log) == {}
    run(log, "ts_mean(news_tone, 60)", 2990)
    assert shares(log) == {"news_tone": 1.0}


def test_the_page_and_the_command_line_show_it_and_the_replay_does_not_use_it(
    lab,  # noqa: F811
):
    first = next(a for a in lab.store.alphas() if "demo_cash_yield" in a.code_inline)
    notes = next((lab.store.path.parents[1] / "knowledge").glob("*.md"))
    text = notes.read_text(encoding="utf-8")
    row = next(x for x in text.splitlines() if x.startswith("| demo_cash_yield"))
    cells = row.split("|")
    noted = next(i for i, c in enumerate(cells) if c.strip().endswith("%"))
    cells[noted] = " 20% "
    notes.write_text(text.replace(row, "|".join(cells)), encoding="utf-8")
    (shown,) = [
        x for x in lab.get("/api/plan").json()["coverage"] if x["field"] == "demo_cash_yield"
    ]
    assert shown["noted"] == 0.2 and shown["share"] > 0.5 and shown["alpha"] >= first.id
    out = CliRunner().invoke(app, ["kb", "stats"]).output
    assert f"demo_cash_yield: {shown['share']:.0%} (#{shown['alpha']}), the notes say 20%" in out
    assert _load_kb().fields["demo_cash_yield"].coverage == shown["share"]
    assert _load_kb(learn=False).fields["demo_cash_yield"].coverage == 0.2


def test_blends_and_runs_without_a_count_are_left_out(log):
    run(log, "0.5 * rank(wide) + 0.5 * rank(other)", 2700)
    run(log, "ts_mean(wide / cap, 20)", 0)
    assert shares(log) == {}
