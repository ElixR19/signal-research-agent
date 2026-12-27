"""Fixer rewrites, on generic synthetic expressions."""

import pytest

from research_agent.evaluate import Hurdles, evaluate
from research_agent.fixer import fail_streaks, fix_note, propose_fixes, written_by_fixer
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint
from research_agent.results import SimResult

BASE = "rank(group_neutralize(ts_delta(close, 5), sector))"
DECAYED = "rank(group_neutralize(ts_decay_linear(ts_delta(close, 5), 10), sector))"
CENTERED = "group_neutralize(rank(ts_delta(close, 5)), sector)"


@pytest.fixture(scope="module")
def kb() -> KnowledgeBase:
    kb = KnowledgeBase.empty()
    for name in ("close", "volume", "vwap", "returns", "adv20"):
        kb.fields[name] = FieldRecord(name, dataset="pv_base")
    kb.fields["fnd_example"] = FieldRecord("fnd_example", dataset="fundamental_b")
    kb.fields["anl_example_value"] = FieldRecord(
        "anl_example_value", dataset="analyst_a", priority=True
    )
    return kb


def ok(**kw) -> SimResult:
    base = {"sharpe": 1.5, "fitness": 1.2, "turnover": 0.25, "sub_universe_sharpe": 0.8}
    base.update(kw)
    return SimResult(**base)


def fixes(expr, result, kb, **kw):
    return propose_fixes(expr, evaluate(result), kb, **kw)


def first(expr, result, kb, **kw):
    return fixes(expr, result, kb, **kw).candidates[0]


def test_high_turnover_adds_decay(kb):
    c = first(BASE, ok(turnover=0.85), kb)
    assert c.code == "group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 5)), sector)"
    assert c.label.startswith("v2") and c.target == "turnover_max" and c.rung == "smooth"
    assert c.change_note and c.correlation_note


def test_single_candidate_has_plain_label(kb):
    plan = fixes(BASE, ok(turnover=0.85), kb, max_candidates=1)
    assert [c.label for c in plan.candidates] == ["v2"]


def test_high_turnover_when_decayed_raises_lookbacks_no_double_decay(kb):
    c = first(DECAYED, ok(turnover=0.85), kb)
    assert c.code == "group_neutralize(rank(ts_decay_linear(ts_delta(close, 10), 20)), sector)"
    assert c.code.count("ts_decay_linear") == 1


def test_low_turnover_lowers_lookbacks(kb):
    expr = "rank(group_neutralize(ts_mean(close, 60), sector))"
    c = first(expr, ok(turnover=0.005), kb)
    assert c.code == "group_neutralize(rank(ts_mean(close, 20)), sector)"


def test_low_turnover_fundamental_note(kb):
    expr = "rank(group_neutralize(ts_rank(fnd_example, 60), sector))"
    plan = fixes(expr, ok(turnover=0.005), kb)
    assert any("price-volume" in n for n in plan.notes)
    assert "close" not in plan.candidates[0].code  # never swapped automatically


def test_sub_universe_uses_liquidity_tilt(kb):
    c = first(BASE, ok(sub_universe_sharpe=0.3), kb)
    assert c.code == "group_neutralize(rank(rank(ts_delta(close, 5)) * rank(adv20)), sector)"
    assert c.rung == "tilt" and "group_rank" not in c.code


def test_fitness_adds_hump(kb):
    c = first(BASE, ok(fitness=0.7), kb)
    assert c.code == "group_neutralize(rank(hump(ts_delta(close, 5), 0.01)), sector)"


def test_low_sharpe_starts_with_smoothing_but_self_corr_with_a_blend(kb):
    c = first(BASE, ok(sharpe=0.9), kb)
    assert c.code == "group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 5)), sector)"
    assert c.rung == "smooth"
    plan = fixes(BASE, ok(self_correlation=0.9), kb)
    assert plan.candidates[0].rung == "blend" and "anl_example_value" in plan.candidates[0].code
    assert all(c.rung != "smooth" for c in plan.candidates)


def test_always_adds_neutralization_and_final_rank(kb):
    plan = fixes("ts_delta(close, 5)", ok(fitness=0.7), kb)
    assert plan.candidates[0].code.startswith("group_neutralize(rank(")
    assert any("group_neutralize" in n for n in plan.notes)
    # nothing failed but structure missing -> one structural candidate
    plan2 = fixes("ts_delta(close, 5)", ok(), kb)
    assert plan2.candidates[0].code == "group_neutralize(rank(ts_delta(close, 5)), sector)"


def test_nothing_to_fix(kb):
    assert fixes(CENTERED, ok(), kb).candidates == []


def test_long_only_parent_gets_centered_structure_fix(kb):
    # BASE (rank last, Neutralization None) is long-only: offered the centered form
    plan = fixes(BASE, ok(), kb)
    assert [c.code for c in plan.candidates] == [CENTERED]
    assert any("one-sided" in n for n in plan.notes)
    assert not any("one-sided" in n for n in fixes(CENTERED, ok(fitness=0.7), kb).notes)


def test_centered_parent_is_read_like_the_old_form(kb):
    assert first(CENTERED, ok(turnover=0.85), kb).code == first(BASE, ok(turnover=0.85), kb).code


def test_ordering_biggest_miss_first_and_cap(kb):
    plan = fixes(BASE, ok(sharpe=1.0, fitness=0.5, sub_universe_sharpe=0.3), kb)
    # fitness 50% short > sub-universe 31% > sharpe 20%
    assert plan.order == ["fitness", "sub_universe_sharpe", "sharpe"]
    assert len(plan.candidates) == 3
    # the first target escalates through its ladder as alternatives
    assert [(c.target, c.rung) for c in plan.candidates] == [
        ("fitness", "smooth"),
        ("fitness", "tilt"),
        ("fitness", "blend"),
    ]
    assert [c.label for c in plan.candidates] == ["v2a", "v2b", "v2c"]


def test_hard_limits_fixed_first(kb):
    result = ok(sharpe=0.5, fitness=0.3, turnover=0.75, self_correlation=0.8)
    plan = fixes(BASE, result, kb, max_candidates=8)
    assert plan.order[:2] == ["turnover_max", "self_correlation"]
    assert plan.candidates[0].target == "turnover_max"


def test_all_candidates_pass_lint(kb):
    result = ok(sharpe=1.0, fitness=0.5, turnover=0.75, sub_universe_sharpe=0.3)
    for c in fixes(DECAYED, result, kb, max_candidates=8).candidates:
        r = lint(c.code, kb)
        assert r.ok and "W107" not in r.codes()
        for banned in ("ts_min(", "ts_max(", " delta(", "decay_linear(ts", "?"):
            assert banned not in c.code.replace("ts_decay_linear(", "")


def test_works_on_multiline_code_via_inlining(kb):
    code = "# demo\nm = ts_delta(close, 5);\nrank(group_neutralize(m, sector))"
    from research_agent.lint import inline

    c = first(inline(code), ok(fitness=0.7), kb)
    assert "hump(ts_delta(close, 5), 0.01)" in c.code


def test_lineage_cap(kb):
    plan = fixes(BASE, ok(fitness=0.7), kb, version=5)
    assert plan.candidates == [] and "scrap this lineage" in plan.refused
    plan = fixes(BASE, ok(fitness=0.7), kb, version=3, hurdles=Hurdles(max_version=3))
    assert plan.refused
    assert first(BASE, ok(fitness=0.7), kb, version=4).label.startswith("v5")


def test_transform_already_present_moves_on(kb):
    expr = "rank(group_neutralize(hump(ts_delta(close, 5), 0.01), sector))"
    c = first(expr, ok(fitness=0.7), kb)
    assert c.code.count("hump(") == 1 and c.rung == "smooth" and "ts_decay_linear" in c.code


def test_streak_escalates_rung(kb):
    plan = fixes(BASE, ok(sharpe=1.0), kb, streaks={"sharpe": 2})
    assert [c.rung for c in plan.candidates] == ["tilt", "blend"]  # simplify: nothing to strip


def test_default_secondary_for_fundamental_core(kb):
    expr = "rank(group_neutralize(ts_rank(fnd_example, 60), sector))"
    plan = fixes(expr, ok(sharpe=1.0), kb, streaks={"sharpe": 2})
    blend = next(c for c in plan.candidates if c.rung == "blend")
    assert "rank(ts_rank(volume / adv20, 20))" in blend.code


def test_secondary_picked_from_kb_for_price_core(kb):
    plan = fixes(BASE, ok(sharpe=1.0), kb, streaks={"sharpe": 2})
    blend = next(c for c in plan.candidates if c.rung == "blend")
    assert "anl_example_value" in blend.code


def test_simplify_strips_repairs(kb):
    expr = (
        "rank(group_neutralize(rank(ts_decay_linear(ts_delta(close, 5), 5)) * rank(adv20), sector))"
    )
    plan = fixes(expr, ok(sharpe=1.0), kb, streaks={"sharpe": 2}, origin=BASE)
    simp = next(c for c in plan.candidates if c.rung == "simplify")
    assert simp.code == CENTERED


MIX = "0.5 * rank(ts_decay_linear(ts_delta(close, 5), 10)) + 0.5 * rank(ts_rank(volume, 20))"


def _simplified(kb, core, origin):
    code = "group_neutralize(rank({}), sector)"
    plan = fixes(
        code.format(core),
        ok(sharpe=1.0),
        kb,
        streaks={"sharpe": 2},
        origin=code.format(origin) if origin else None,
    )
    return [c.code for c in plan.candidates if c.rung == "simplify"]


def test_simplify_keeps_signals_combined_on_purpose(kb):
    assert _simplified(kb, MIX, MIX) == []  # nothing was added since the idea was written
    assert _simplified(kb, MIX, None) == []  # origin unknown: do not guess
    assert _simplified(kb, f"hump({MIX}, 0.01)", MIX) == [f"group_neutralize(rank({MIX}), sector)"]


def test_simplify_keeps_the_ideas_own_decay_and_later_changes_inside_it(kb):
    own = "ts_decay_linear(ts_delta(close, 5), 5)"
    longer = "ts_decay_linear(ts_delta(close, 10), 10)"
    tilted = f"rank(-{longer}) * rank(adv20)"
    assert _simplified(kb, tilted, own) == [f"group_neutralize(rank(-{longer}), sector)"]


def test_fix_notes_mark_versions_written_by_the_fixer():
    assert written_by_fixer(fix_note("blend", "sharpe", "blended ..."))
    assert not written_by_fixer("blend of two signals") and not written_by_fixer(None)


def test_give_up_after_same_hurdle_fails_three_times(kb):
    plan = fixes(BASE, ok(sharpe=1.0), kb, streaks={"sharpe": 3})
    assert plan.candidates == [] and "3 times in a row" in plan.refused


def test_fail_streaks_counts_consecutive():
    evs = [evaluate(ok(sharpe=1.0)), evaluate(ok(fitness=0.5)), evaluate(ok(sharpe=1.0))]
    assert fail_streaks(evs) == {"sharpe": 1}
    evs = [evaluate(ok(sharpe=1.0, fitness=0.5)), evaluate(ok(sharpe=1.1))]
    assert fail_streaks(evs) == {"sharpe": 2}
    assert fail_streaks([]) == {}


# ---- negative and near-zero Sharpe --------------------------------------------------------
GAP = "group_neutralize(rank(ts_decay_linear(close - vwap, 5)), subindustry)"


def test_clearly_negative_sharpe_suggests_the_reversed_alpha_first(kb):
    plan = fixes(GAP, ok(sharpe=-0.75, fitness=-0.15, turnover=0.6), kb)
    c = plan.candidates[0]
    assert c.code == "group_neutralize(rank(-ts_decay_linear(close - vwap, 5)), subindustry)"
    assert (c.target, c.rung, c.label) == ("sharpe", "reverse", "v2a")
    assert "+0.75" in c.change_note and any("+0.75" in n for n in plan.notes)
    assert len(plan.candidates) == 3  # the alternatives keep the reversed direction
    for other in plan.candidates[1:]:
        assert "-ts_decay_linear(" in other.code and other.change_note.startswith("reversed")
        assert lint(other.code, kb).ok


def test_reversing_a_negated_signal_removes_its_minus(kb):
    expr = "group_neutralize(rank(-ts_delta(close, 5)), sector)"
    assert first(expr, ok(sharpe=-0.9, fitness=-0.5), kb).code == CENTERED
    binop = "group_neutralize(rank(close - vwap), sector)"
    c = first(binop, ok(sharpe=-0.9, fitness=-0.5), kb)
    assert c.code == "group_neutralize(rank(-(close - vwap)), sector)"


def test_mildly_negative_sharpe_is_not_reversed_and_threshold_is_configurable(kb):
    result = ok(sharpe=-0.4, fitness=-0.2)
    assert all(c.rung != "reverse" for c in fixes(GAP, result, kb).candidates)
    plan = fixes(GAP, result, kb, hurdles=Hurdles(reverse_sharpe=-0.4))
    assert plan.candidates[0].rung == "reverse"


@pytest.mark.parametrize("sharpe", [0.16, 0.0, -0.29])
def test_near_zero_sharpe_says_drop_the_idea(kb, sharpe):
    plan = fixes(CENTERED, ok(sharpe=sharpe, fitness=0.06), kb)
    assert plan.candidates == [] and "drop this idea" in plan.refused
    assert fixes(CENTERED, ok(sharpe=0.3, fitness=0.2), kb).candidates
    low = Hurdles(drop_sharpe=0.0)
    assert fixes(CENTERED, ok(sharpe=sharpe, fitness=0.06), kb, hurdles=low).candidates


def test_one_sided_parent_is_centered_not_reversed_or_dropped(kb):
    for sharpe in (-0.9, 0.1):  # a long-only book measures the market, not the signal
        plan = fixes(BASE, ok(sharpe=sharpe, fitness=-0.2), kb)
        assert plan.refused is None and plan.candidates
        assert all(c.rung != "reverse" for c in plan.candidates)


def test_fitness_is_not_smoothed_when_turnover_is_already_low(kb):
    plan = fixes(CENTERED, ok(fitness=0.42, turnover=0.05), kb)
    assert [c.rung for c in plan.candidates] == ["tilt", "blend"]
    assert not any("hump(" in c.code for c in plan.candidates)
    assert any("returns or Sharpe must rise" in n for n in plan.notes)
    fast = fixes(CENTERED, ok(fitness=0.42, turnover=0.2), kb)
    assert fast.candidates[0].rung == "smooth" and "hump(" in fast.candidates[0].code
    assert not any("must rise" in n for n in fast.notes)
