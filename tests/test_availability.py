"""Data the account lacks (private/brain.toml [data]): never offered, never sent to BRAIN."""

from collections import Counter

import pytest

from research_agent.brain import load_limits
from research_agent.evaluate import evaluate
from research_agent.fixer import propose_fixes
from research_agent.generate import (
    FAMILIES,
    IdeaOut,
    Memory,
    build_prompt,
    check_idea,
    plan_round,
    select_fields,
)
from research_agent.hurdles import Hurdles
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.availability import Unavailable, load_unavailable
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint
from research_agent.results import SimResult
from research_agent.store import Store

BLOCK = Unavailable(("mdl_x_", "mdl_b_"), frozenset({"model_x", "model_b"}))
BLOCKED = "group_neutralize(rank(mdl_x_example), sector)"


@pytest.fixture
def kb() -> KnowledgeBase:
    kb = KnowledgeBase(unavailable=BLOCK)
    for name, dataset in {
        "close": "pv_base",
        "volume": "pv_base",
        "adv20": "pv_base",
        "mdl_x_example": "model_x",
        "mdl_b_example": None,
        "noprefix_example": "model_x",
        "fnd_example": "fundamental_b",
    }.items():
        kb.fields[name] = FieldRecord(name, dataset=dataset, priority=name.startswith("mdl"))
    return kb


def _config(root, text):
    (root / "private").mkdir(exist_ok=True)
    (root / "private" / "brain.toml").write_text(text)


def test_config_is_read_from_private_brain_toml(tmp_path):
    assert load_unavailable(tmp_path) == Unavailable()
    _config(
        tmp_path,
        '[data]\nunavailable_prefixes = ["MDL_X_", " ", 3]\nunavailable_datasets = ["model_x"]\n',
    )
    assert load_unavailable(tmp_path) == Unavailable(("mdl_x_",), frozenset({"model_x"}))
    assert load_limits(tmp_path).daily_cap == 50  # a file with only [data] keeps the limits
    for bad in ("not toml [", 'data = "x"', '[data]\nunavailable_prefixes = "mdl_x_"\n'):
        _config(tmp_path, bad)
        assert load_unavailable(tmp_path) == Unavailable()


def test_linter_refuses_blocked_prefixes_even_when_not_in_the_notes(kb):
    for name in ("mdl_x_example", "mdl_b_example", "mdl_b_not_in_notes"):
        lr = lint(f"group_neutralize(rank({name}), sector)", kb)
        assert [e.code for e in lr.errors] == ["E015"]
        assert "not available on your BRAIN account" in lr.errors[0].message
    assert lint("group_neutralize(rank(fnd_example), sector)", kb).ok
    kb.unavailable = Unavailable()  # undone by deleting the entry
    assert lint(BLOCKED, kb).ok


def test_generator_never_offers_or_mentions_blocked_data(kb, tmp_path):
    store = Store(tmp_path / "a.db")
    for i in range(3):  # three dead ideas: exhausted dataset, pair and history lines
        alpha, _ = store.add_alpha(code_original=f"x{i}", code_inline=f"x{i}", ast_hash=f"h{i}")
        store.add_idea(
            alpha.id,
            round_id="r",
            family="value",
            dataset="model_x",
            horizon="long",
            fields=["mdl_x_example"],
            model=None,
        )
        store.add_result(alpha.id, SimResult(sharpe=0.1, fitness=0.1, turnover=0.3), "FAIL")
    memory = Memory(store.lineage_outcomes(lambda r: evaluate(r)))
    offered = select_fields(kb, Counter())
    assert set(offered) == {"pv_base", "fundamental_b"}
    plan = plan_round(memory, 5, datasets=offered.keys())
    assert plan.exhausted_datasets == ["model_x"]
    prompt = "\n".join(build_prompt(kb, Hurdles(), memory, plan, Counter()))
    for text in ("mdl_x", "mdl_b", "model_x", "model_b", "noprefix_example"):
        assert text not in prompt
    raw = IdeaOut(family="value", expression=BLOCKED, economic_intuition="cheap stocks")
    assert not check_idea(raw, kb, Counter()).kept


def test_dataset_switch_plans_only_datasets_with_fields(tmp_path):
    store = Store(tmp_path / "a.db")
    for family in FAMILIES:
        for i in range(3):
            alpha, _ = store.add_alpha(
                code_original=f"{family}{i}", code_inline="x", ast_hash=f"{family}{i}"
            )
            store.add_idea(
                alpha.id,
                round_id="r",
                family=family,
                dataset="other",
                horizon="long",
                fields=[],
                model=None,
            )
            store.add_result(alpha.id, SimResult(sharpe=0.1, fitness=0.1, turnover=0.3), "FAIL")
    memory = Memory(store.lineage_outcomes(lambda r: evaluate(r)))
    plan = plan_round(memory, 4, datasets=["fundamental_b", "news_a"])
    assert plan.switched == "dataset"
    assert {s.dataset for s in plan.slots} == {"fundamental_b", "news_a"}


def test_fixer_does_not_blend_in_blocked_fields(kb):
    ev = evaluate(SimResult(sharpe=1.0, fitness=1.2, turnover=0.25, sub_universe_sharpe=0.8))
    plan = propose_fixes(
        "group_neutralize(rank(ts_delta(close, 5)), sector)", ev, kb, streaks={"sharpe": 2}
    )
    blend = next(c for c in plan.candidates if c.rung == "blend")
    assert "fnd_example" in blend.code
