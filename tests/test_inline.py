"""Multi-line code, comments, variables and the inliner (synthetic examples only)."""

import pytest

from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import inline, lint

MULTI = """# momentum example
# second comment line
mom = ts_delta(close, 5);   # trailing comment
smooth = ts_decay_linear(mom, 10);

group_neutralize(rank(smooth), sector)
"""


@pytest.fixture(scope="module")
def kbx() -> KnowledgeBase:
    kb = KnowledgeBase.empty()
    for name in ("close", "volume", "vwap", "anl_example_value"):
        kb.fields[name] = FieldRecord(name)
    return kb


def test_inline_strips_comments_and_substitutes():
    assert (
        inline(MULTI) == "group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 10)), sector)"
    )


def test_inline_keeps_precedence_with_parentheses():
    code = "a = close - vwap; b = volume + 1; rank(a / b)"
    assert inline(code) == "rank((close - vwap) / (volume + 1))"
    assert inline("a = close * 2; rank(a - 1)") == "rank(close * 2 - 1)"
    assert inline("a = close - 1; rank(-a)") == "rank(-(close - 1))"
    assert inline("a = close - vwap; rank(volume - a)") == "rank(volume - (close - vwap))"


def test_inline_weighted_blend():
    code = "x = ts_rank(close, 20); y = ts_rank(volume, 20); z = 0.6 * x + 0.4 * y; rank(z)"
    assert inline(code) == "rank(0.6 * ts_rank(close, 20) + 0.4 * ts_rank(volume, 20))"


def test_inline_kwargs_and_trailing_semicolon():
    assert inline("h = hump(rank(close), hump=0.01); h;") == "hump(rank(close), hump=0.01)"


def test_inline_without_output_raises():
    with pytest.raises(ValueError):
        inline("a = rank(close);")


def test_inline_output_reparses_to_same_hash(kbx):
    r1 = lint(MULTI, kbx)
    r2 = lint(inline(MULTI), kbx)
    assert r1.ast_hash == r2.ast_hash


def test_multiline_lint_is_clean_except_w108(kbx):
    r = lint(MULTI, kbx)
    assert r.ok
    assert r.codes() == ["W108"]
    assert r.inlined.startswith("group_neutralize(rank(")
    assert r.had_variables


def test_e010_last_statement_is_assignment(kbx):
    r = lint("a = rank(close);\nb = rank(vwap);", kbx)
    assert "E010" in r.codes() and not r.ok


def test_e010_still_checks_fields_and_operators(kbx):
    c = lint("a = ts_max(close, 10);", kbx).codes()
    assert "E010" in c and "E001" in c


def test_e011_used_before_assigned(kbx):
    r = lint("b = a + 1; a = rank(close); group_neutralize(rank(b), sector)", kbx)
    assert "E011" in r.codes()
    assert "W004" not in r.codes() and "E004" not in r.codes()


def test_e011_self_reference(kbx):
    assert "E011" in lint("a = a + 1; rank(a)", kbx).codes()


def test_e006_shadowing_names(kbx):
    assert "E006" in lint("close = vwap; rank(close)", kbx).codes()  # field
    assert "E006" in lint("rank = vwap; zscore(rank)", kbx).codes()  # operator
    assert "E006" in lint("sector = vwap; rank(sector)", kbx).codes()  # group
    assert "E006" in lint("alpha = vwap; rank(alpha)", kbx).codes()  # reserved


def test_rules_see_through_variables(kbx):
    # W107: double decay hidden behind a variable
    r = lint(
        "s = ts_decay_linear(close, 5); group_neutralize(rank(ts_decay_linear(s, 10)), sector)", kbx
    )
    assert "W107" in r.codes()
    # W101: output is a variable that is not wrapped in rank
    assert "W101" in lint("x = group_neutralize(close, sector); x", kbx).codes()
    assert "W101" not in lint("x = rank(group_neutralize(close, sector)); x", kbx).codes()
    # W102: neutralization inside a variable counts
    assert "W102" not in lint("n = group_neutralize(close, sector); rank(n)", kbx).codes()
    # W103: raw anl field in arithmetic via a variable
    r = lint("e = anl_example_value; group_neutralize(rank(e / close), sector)", kbx)
    assert "W103" in r.codes()
    # E001 / E007 inside a variable
    assert "E001" in lint("m = ts_min(close, 5); rank(m)", kbx).codes()
    assert "E007" in lint("m = ts_mean(close, 2.5); rank(m)", kbx).codes()


def test_lookback_grid_accepts_trading_periods(kbx):
    for d in (63, 126, 252):
        expr = f"group_neutralize(rank(ts_mean(close, {d})), sector)"
        assert "W105" not in lint(expr, kbx).codes()


def test_syntax_error_in_multiline_code(kbx):
    r = lint("a = rank(close;\nrank(a)", kbx)
    assert r.codes() == ["E008"]


def test_tiny_numbers_are_written_out_because_brain_cannot_read_an_exponent():
    for tiny in ("1e-9", "1E-09", "0.000000001"):
        assert inline(f"rank(close / (open + {tiny}))") == "rank(close / (open + 0.000000001))"
    assert inline("rank(2.5e-5 * close)") == "rank(0.000025 * close)"
    assert inline("rank(1e3 * close + 0.001 + 0.35)") == "rank(1000 * close + 0.001 + 0.35)"
