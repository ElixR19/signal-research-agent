"""Idea generator, with mocked Gemini HTTP (no live calls)."""

import json
import re
from collections import Counter
from dataclasses import replace

import httpx
import pytest
import respx
from pydantic import SecretStr
from typer.testing import CliRunner

from research_agent.cli import app
from research_agent.evaluate import evaluate
from research_agent.generate import (
    ASKED_PER_DATASET,
    CANDIDATES,
    FAMILIES,
    FAMILY_DATA,
    FORMS,
    PREFERRED_DATASETS,
    SYSTEM,
    IdeaOut,
    Memory,
    build_prompt,
    building_blocks,
    check_idea,
    generate_round,
    plan_round,
    select_fields,
    submitted_fields,
    wanted_names,
)
from research_agent.hurdles import Hurdles
from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.labels import (
    LABELS,
    NEWS_PRICE,
    PRICE_AFTER_NEWS,
    PRICE_BEFORE_NEWS,
    label_of,
)
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint
from research_agent.llm import GeminiClient, Limits, QuotaTracker
from research_agent.llm.gemini import BASE_URL
from research_agent.results import SimResult
from research_agent.store import Store
from research_agent.themes import close_themes, load_themes, parse_themes
from research_agent.workflow import save_pasted
from tests.conftest import PRIVATE_KNOWLEDGE
from tests.test_llm import reply

LITE = "gemini-lite-test"
URL = f"{BASE_URL}/models/{LITE}:streamGenerateContent?alt=sse"


@pytest.fixture
def kb() -> KnowledgeBase:
    kb = KnowledgeBase.empty()
    for name in ("close", "volume", "returns", "adv20", "cap"):
        kb.fields[name] = FieldRecord(name, dataset="pv_base")
    kb.fields["anl_eps_mean"] = FieldRecord("anl_eps_mean", dataset="analyst_a", priority=True)
    kb.fields["anl_eps_votes"] = FieldRecord("anl_eps_votes", dataset="analyst_a")
    kb.fields["fnd_assets"] = FieldRecord("fnd_assets", dataset="fundamental_b")
    kb.fields["fnd_income"] = FieldRecord("fnd_income", dataset="fundamental_b")
    kb.fields["mdl_x_value_score"] = FieldRecord("mdl_x_value_score", dataset="model_x")
    kb.fields["scl_mood"] = FieldRecord("scl_mood", dataset="socialmedia_a")
    return kb


@pytest.fixture
def store(tmp_path) -> Store:
    return Store(tmp_path / "a.db")


@pytest.fixture
def client(tmp_path) -> GeminiClient:
    quota = QuotaTracker(tmp_path / "q.db", {LITE: Limits(daily=10, rpm=100)})
    return GeminiClient(SecretStr("test-key"), quota, model=LITE, http=httpx.Client())


IDEAS = [
    {
        "family": "momentum",
        "dataset": "analyst_a",
        "horizon": "medium",
        "fields": ["anl_eps_mean"],
        "expression": "group_neutralize(rank(ts_decay_linear(ts_delta(anl_eps_mean, 20), 5)),"
        " subindustry)",
        "economic_intuition": "Upward EPS revisions are absorbed slowly by the market.",
    },
    {
        "family": "quality",
        "dataset": "fundamental_b",
        "horizon": "long",
        "fields": ["fnd_income", "fnd_assets"],
        "expression": "group_neutralize(rank(ts_rank(fnd_income / fnd_assets, 250)), sector)",
        "economic_intuition": "Profitable firms keep earning above-average returns.",
    },
    {
        "family": "value",
        "dataset": "model_x",
        "horizon": "long",
        "fields": ["made_up_field"],
        "expression": "group_neutralize(rank(made_up_field), sector)",
        "economic_intuition": "Invented field: must be dropped.",
    },
    {
        "family": "sentiment",
        "dataset": "socialmedia_a",
        "horizon": "short",
        "fields": ["scl_mood"],
        "expression": "rank(ts_max(scl_mood, 5))",
        "economic_intuition": "Forbidden operator: must be dropped.",
    },
    {
        "family": "liquidity",
        "dataset": "pv_base",
        "horizon": "short",
        "fields": ["volume", "adv20"],
        "expression": "group_neutralize(rank(ts_mean(volume / adv20, 20)), sector)",
        "economic_intuition": "Rising attention precedes repricing.",
    },
]


def gemini_reply(ideas) -> httpx.Response:
    return reply(json.dumps({"ideas": ideas}), tin=1000, tout=500)


# ---- planning ---------------------------------------------------------------------------
def _dead_lineage(store, family, dataset="analyst_a", horizon="medium", i=0):
    alpha, _ = store.add_alpha(
        code_original=f"x{family}{dataset}{horizon}{i}",
        code_inline=f"rank(close{i})",
        ast_hash=f"h-{family}-{dataset}-{horizon}-{i}",
    )
    store.add_idea(
        alpha.id,
        round_id="r",
        family=family,
        dataset=dataset,
        horizon=horizon,
        fields=["close"],
        model=None,
    )
    store.add_result(alpha.id, SimResult(sharpe=0.3, fitness=0.2, turnover=0.3), "FAIL")


def memory(store) -> Memory:
    return Memory(store.lineage_outcomes(lambda r: evaluate(r)))


def test_plan_rotates_families_and_skips_exhausted(store):
    for i in range(3):
        _dead_lineage(store, "momentum", i=i)
    plan = plan_round(memory(store), 5, datasets=[*PREFERRED_DATASETS, "pv_base"])
    assert plan.exhausted_families == ["momentum"]
    assert [s.family for s in plan.slots] == [
        "quality",
        "value",
        "sentiment",
        "liquidity",
        "quality",
    ]
    assert plan.switched == "family"


def test_every_slot_gets_a_fitting_dataset_that_changes_between_rounds(store):
    offered = ["analyst_a", "fundamental_b", "fundamental_a", "news_a", "socialmedia_a", "option_a"]
    offered += ["option_b", "pv_base", "pv_links"]
    first = plan_round(memory(store), 12, datasets=offered).slots
    assert max(Counter(s.dataset for s in first).values()) <= ASKED_PER_DATASET
    assert len({s.dataset for s in first}) >= 6
    assert all(s.dataset.startswith(FAMILY_DATA[s.family]) for s in first)
    assert len({(i % len(FORMS), s.dataset) for i, s in enumerate(first)}) == 12
    _dead_lineage(store, "momentum")
    after = plan_round(memory(store), 12, datasets=offered).slots
    assert [s.dataset for s in after] != [s.dataset for s in first]
    fixed = plan_round(memory(store), 12, family="sentiment", datasets=offered).slots
    assert max(Counter(s.dataset for s in fixed).values()) <= ASKED_PER_DATASET


def test_a_dead_pair_of_family_and_dataset_comes_last(store):
    for i in range(3):
        _dead_lineage(store, "value", dataset="analyst_a", i=i)
    plan = plan_round(memory(store), 2, family="value", datasets=["analyst_a", "fundamental_b"])
    assert {s.dataset for s in plan.slots} == {"fundamental_b"}


def test_a_slot_with_other_data_is_named_after_that_data(store):
    for i in range(3):
        _dead_lineage(store, "sentiment", dataset="news_a", i=i)
    plan = plan_round(memory(store), 12, datasets=["analyst_a", "option_a"])
    assert "sentiment" in plan.exhausted_families
    assert {s.family for s in plan.slots if s.dataset == "option_a"} <= {"momentum", "sentiment"}


def test_plan_switches_to_dataset_then_horizon(store):
    families = ("momentum", "quality", "value", "sentiment", "liquidity")
    k = 0
    for fam in families:
        for _ in range(3):
            _dead_lineage(store, fam, dataset="analyst_a", i=k)
            k += 1
    plan = plan_round(memory(store), 3)
    assert plan.switched == "dataset"
    assert all(s.dataset and s.dataset != "analyst_a" for s in plan.slots)
    assert ("momentum", "analyst_a") in plan.avoid_pairs


def test_plan_fixed_family_warns_when_exhausted(store):
    for i in range(3):
        _dead_lineage(store, "value", i=i)
    plan = plan_round(memory(store), 2, family="value")
    assert [s.family for s in plan.slots] == ["value", "value"]
    assert any("exhausted" in n for n in plan.notes)


def test_worked_lineage_is_not_dead(store):
    _dead_lineage(store, "quality")
    alpha = store.alphas()[0]
    store.add_result(alpha.id, SimResult(sharpe=1.4, fitness=1.1, turnover=0.3), "PASS")
    mem = memory(store)
    assert not mem.outcomes[0].dead and mem.outcomes[0].worked


# ---- prompt -----------------------------------------------------------------------------
def test_prompt_has_names_rules_and_summaries_but_no_code(kb, store):
    _dead_lineage(store, "momentum")
    usage = Counter({"anl_eps_mean": 5})
    plan = plan_round(memory(store), 5)
    system, prompt = build_prompt(kb, Hurdles(), memory(store), plan, usage)
    assert "ts_decay_linear" in system and "ts_min" in system and "if_else" in system
    assert "group_neutralize" in system and "rank(" in system
    assert "anl_eps_mean (used 5x, avoid)" in prompt
    assert "anl_eps_votes" not in prompt  # blacklisted suffix
    assert "Sharpe > 1.25" in prompt and "sqrt(1000/3000)" in prompt
    assert "momentum/analyst_a/medium fields=close -> DEAD" in prompt
    assert "rank(close0)" not in prompt  # no code from history
    assert "Forbidden:" in prompt and "ts_max" in prompt


def test_select_fields_prefers_less_used(kb):
    kb.fields["anl_other"] = FieldRecord(
        "anl_other", dataset="analyst_a", description="EPS middle of estimations"
    )
    out = select_fields(kb, Counter({"anl_eps_mean": 1}))
    assert out["analyst_a"][0] == "anl_other: analyst estimate per share"


# ---- checking ---------------------------------------------------------------------------
def test_check_idea_derives_dataset_and_horizon(kb):
    idea = check_idea(IdeaOut(**IDEAS[1]), kb, Counter())
    assert idea.kept and idea.dataset == "fundamental_b" and idea.horizon == "long"
    assert idea.fields == ["fnd_assets", "fnd_income"]


def test_check_idea_drops_invented_fields_and_forbidden_ops(kb):
    bad_field = check_idea(IdeaOut(**IDEAS[2]), kb, Counter())
    assert not bad_field.kept and "made_up_field" in bad_field.problems[0]
    bad_op = check_idea(IdeaOut(**IDEAS[3]), kb, Counter())
    assert not bad_op.kept and any("E001" in p for p in bad_op.problems)


def test_check_idea_flags_missing_structure(kb):
    raw = IdeaOut(
        family="value",
        expression="ts_delta(mdl_x_value_score, 60)",
        economic_intuition="cheap stocks",
    )
    idea = check_idea(raw, kb, Counter())
    assert idea.kept
    assert any("does not end in group_neutralize(rank(x), group)" in n for n in idea.notes)
    assert any("no group_neutralize" in n for n in idea.notes)


def test_check_idea_drops_long_only_rank_last(kb):
    raw = IdeaOut(
        family="value",
        expression="rank(group_neutralize(ts_rank(mdl_x_value_score, 60), sector))",
        economic_intuition="cheap stocks",
    )
    idea = check_idea(raw, kb, Counter())
    assert not idea.kept and any("E013" in p for p in idea.problems)


def test_prompt_says_rank_last_is_long_only():
    assert "long-only" in SYSTEM and "group_neutralize(rank(x)" in SYSTEM


def test_prompt_asks_for_centered_final_form_with_a_group_per_idea():
    assert "END every expression with group_neutralize(rank(x), group)" in SYSTEM
    for group in ("subindustry", "industry", "sector"):
        assert group in SYSTEM
    assert "end with rank(...)" not in SYSTEM  # old rank-last instruction is gone


def test_check_idea_accepts_centered_final_form_without_notes(kb):
    raw = IdeaOut(
        family="value",
        expression="group_neutralize(rank(ts_decay_linear(mdl_x_value_score, 10)), industry)",
        economic_intuition="cheap stocks",
    )
    idea = check_idea(raw, kb, Counter())
    assert idea.kept
    assert not any("does not end" in n or "no group_neutralize" in n for n in idea.notes)


# ---- combining signals ---------------------------------------------------------------------
def test_prompt_asks_for_one_simple_signal():
    assert "Write ONE simple signal per idea" in SYSTEM
    assert "Do not add or multiply ranked signals" in SYSTEM


@pytest.mark.parametrize(
    ("core", "kept", "multiplied"),
    [
        ("rank(fnd_income) + rank(-scl_mood)", False, False),
        ("0.6 * rank(fnd_income) + 0.4 * rank(ts_mean(volume, 20))", False, False),
        ("ts_mean(rank(fnd_income) - rank(scl_mood), 20)", False, False),
        ("ts_mean(fnd_income, 60)", True, False),
        ("fnd_income - fnd_assets", True, False),
        ("rank(fnd_income) * rank(scl_mood)", True, True),
    ],
)
def test_blended_ideas_are_dropped_and_single_ones_kept(kb, core, kept, multiplied):
    raw = IdeaOut(
        family="value",
        expression=f"group_neutralize(rank({core}), sector)",
        economic_intuition="why",
    )
    idea = check_idea(raw, kb, Counter())
    assert idea.kept == kept and any("a blend" in p for p in idea.problems) != kept
    assert any("multiplies" in n for n in idea.notes) == multiplied


THEMES = """- [ ] Buzz: attention fades. (fields: scl_)
- [x] Yield: cheap against its own past.
- [ ] Revisions: analysts move slowly. (evidence: mixed)
- a line that is not a theme
"""


def test_themes_file_is_written_once_and_marks_what_was_tried(tmp_path, kb, store):
    first = load_themes(tmp_path, store, kb)
    assert len(first) == 3 and not any(t.tried for t in first)
    path = tmp_path / "private" / "idea_themes.md"
    path.write_text(THEMES, encoding="utf-8")
    code = NEUTRAL.format("ts_mean(scl_mood, 5)")
    alpha, _ = store.add_alpha(code_original=code, code_inline=code, ast_hash="t")
    assert [t.tried for t in load_themes(tmp_path, store, kb)] == [False, True, False]
    store.add_result(alpha.id, SimResult(sharpe=0.2), "FAIL")  # untested ideas do not count
    themes = load_themes(tmp_path, store, kb)
    assert [(t.name, t.tried) for t in themes] == [
        ("Buzz", True),
        ("Yield", True),
        ("Revisions", False),
    ]
    assert path.read_text(encoding="utf-8") == THEMES
    _, _, prompt = generate_round(None, kb, store, Hurdles(), dry_run=True, themes=themes)
    assert "support them:\n  - Revisions (mixed evidence): analysts move slowly." in prompt
    assert "Themes already tried (do not repeat): Buzz; Yield." in prompt
    assert "attention fades" not in prompt and "scl_)" not in prompt


def test_a_theme_on_closed_data_waits(kb):
    text = """- [ ] A: x. (evidence: Strong) (needs: scl_)
- [ ] B: y. (needs: anl_)
- [ ] C: z."""
    a, b, c = themes = parse_themes(text)
    assert (a.evidence, a.text, a.needs, b.evidence) == ("strong", "x.", ["scl_"], "")
    dataset = {r.dataset for f, r in kb.fields.items() if f.startswith("scl_")}
    close_themes(themes, kb, dataset, [])
    assert [t.is_open for t in themes] == [False, True, True] and a.closed
    one = next(f for f in kb.fields if f.startswith("scl_"))
    close_themes(themes, kb, dataset, [one])  # a field nobody tried is still allowed
    assert a.is_open and wanted_names(themes) == ["scl_", "anl_"] and c.is_open


@respx.mock
def test_data_of_submitted_alphas_is_named_by_label_and_avoided(kb, store, client):
    kb.fields["anl_eps_mean"].description = "Mean EPS estimate, secret notes text"
    kb.fields["anl_sales_mean"] = FieldRecord("anl_sales_mean", dataset="analyst_a")
    code = NEUTRAL.format("ts_mean(anl_eps_mean / close, 63)")
    alpha, _ = store.add_alpha(code_original=code, code_inline=code, ast_hash="s")
    store.add_result(alpha.id, SimResult(sharpe=1.5), "PASS")
    assert submitted_fields(store, kb) == set()
    store.mark_submitted(alpha.id)
    assert submitted_fields(store, kb) == {"anl_eps_mean"}  # price is only a scaler
    idea = {"family": "value", "economic_intuition": "x"}
    ideas = [
        {**idea, "expression": NEUTRAL.format("ts_delta(anl_eps_mean, 5)")},
        {**idea, "expression": NEUTRAL.format("ts_delta(anl_sales_mean, 5)")},
    ]
    route = respx.post(URL).mock(return_value=gemini_reply(ideas))
    result, _, prompt = generate_round(client, kb, store, Hurdles(), n=2)
    assert "submitted alphas already use (avoid): analyst estimate per share." in prompt
    assert [x for x in prompt.splitlines() if "anl_eps_mean" in x] == []
    assert "anl_sales_mean" in prompt
    sent = route.calls[0].request.content.decode()
    assert "secret notes" not in sent and "ts_mean(anl" not in sent
    assert [i.kept for i in result.ideas] == [False, True]
    assert "a submitted alpha already uses anl_eps_mean" in result.ideas[0].problems


def _tested(store, code, sharpes, family=None, dataset=None, grade="FAIL"):
    alpha, _ = store.add_alpha(code_original=code, code_inline=code, ast_hash=code)
    if family:
        store.add_idea(
            alpha.id,
            round_id="r",
            family=family,
            dataset=dataset,
            horizon="short",
            fields=["scl_mood"],
            model=None,
        )
    for s in sharpes:
        store.add_result(alpha.id, SimResult(sharpe=s, fitness=0.2, turnover=0.3), grade)


def test_half_working_signals_reach_the_prompt_as_summaries_only(kb, store):
    neutral = "group_neutralize(rank({}), sector)"
    _tested(store, neutral.format("ts_delta(anl_eps_mean, 60)"), [0.84])  # typed in by hand
    _tested(
        store,
        neutral.format("ts_mean(scl_mood, 5)"),
        [-0.71, 0.1],
        "sentiment",
        "socialmedia_a",
    )
    _tested(store, neutral.format("fnd_income"), [0.16])  # no edge
    _tested(store, neutral.format("fnd_assets"), [1.4], grade="PASS")  # already works
    _tested(store, "rank(ts_mean(close, 5))", [0.9])  # long-only: measures the market
    mem = Memory.load(store, kb, Hurdles())
    blocks = building_blocks(store, mem, kb)
    assert blocks == [
        "momentum / analyst_a / medium horizon: Sharpe +0.84, works in the tested direction",
        (
            "sentiment / socialmedia_a / short horizon: Sharpe -0.71,"
            " use the OPPOSITE direction, which was tested too: +0.10"
        ),
    ]
    _, prompt = build_prompt(kb, Hurdles(), mem, plan_round(mem, 5), Counter(), blocks)
    assert "Signals I already have for blending" in prompt and blocks[0] in prompt
    assert "HALF-WORKING" in prompt
    assert "ts_delta(anl_eps_mean" not in prompt and "group_neutralize(rank(ts_" not in prompt


@respx.mock
def test_generate_round_sends_the_half_working_signals(kb, store, client):
    _tested(store, "group_neutralize(rank(ts_delta(anl_eps_mean, 60)), sector)", [0.84])
    respx.post(URL).mock(return_value=gemini_reply(IDEAS[:1]))
    _, _, prompt = generate_round(client, kb, store, Hurdles(), n=1)
    assert "analyst_a / medium horizon: Sharpe +0.84" in prompt


# ---- one round, mocked HTTP --------------------------------------------------------------
@respx.mock
def test_generate_round_saves_good_ideas_as_v1(kb, store, client):
    route = respx.post(URL).mock(return_value=gemini_reply(IDEAS))
    result, _system, prompt = generate_round(client, kb, store, Hurdles(), n=5)
    assert route.call_count == 1  # ONE call per round
    kept = [i for i in result.ideas if i.kept]
    assert len(result.ideas) == 5 and len(kept) == 3
    assert all(i.version == 1 and i.alpha_id for i in kept)
    ideas = store.ideas()
    assert {i.family for i in ideas} == {"momentum", "quality", "liquidity"}
    assert store.get(kept[0].alpha_id).intuition.startswith("Upward EPS")
    # the request carried only the prompt we built
    sent = json.loads(route.calls.last.request.read())
    assert sent["contents"][0]["parts"][0]["text"] == prompt


@respx.mock
def test_second_round_marks_duplicates(kb, store, client):
    respx.post(URL).mock(return_value=gemini_reply(IDEAS[:1]))
    generate_round(client, kb, store, Hurdles(), n=1)
    result, _, _ = generate_round(client, kb, store, Hurdles(), n=1)
    assert result.ideas[0].duplicate_of is not None
    assert len(store.ideas()) == 1


@respx.mock
def test_generate_round_tolerates_bad_items(kb, store, client):
    respx.post(URL).mock(return_value=gemini_reply([{"family": "value"}, IDEAS[0]]))
    result, _, _ = generate_round(client, kb, store, Hurdles(), n=5)
    assert len(result.ideas) == 1 and any("invalid" in a for a in result.attempts)


@respx.mock
def test_at_most_two_ideas_per_dataset_are_kept(kb, store, client):
    def idea(field, days):
        return {
            "family": "value",
            "dataset": "claimed-elsewhere",  # the fields decide, not the claim
            "expression": f"group_neutralize(rank(ts_mean({field}, {days})), sector)",
            "economic_intuition": "cheap stocks",
        }

    ideas = [IDEAS[2], *(idea("mdl_x_value_score", d) for d in (5, 20, 60, 120))]
    ideas.append(idea("fnd_income / cap", 60))
    respx.post(URL).mock(return_value=gemini_reply(ideas))
    result, system, _ = generate_round(client, kb, store, Hurdles(), n=6)
    assert [i.kept for i in result.ideas] == [False, True, True, False, False, True]
    assert result.ideas[3].outranked and not result.ideas[0].outranked
    assert "already 2 ideas on dataset model_x" in result.ideas[3].problems[0]
    assert result.ideas[3].alpha_id is None and len(store.ideas()) == 3
    assert f"at most {ASKED_PER_DATASET} per dataset" in system


@respx.mock
def test_an_idea_counts_towards_every_dataset_it_uses(kb, store, client):
    def idea(*fields):
        terms = " / ".join(fields)
        return {
            "family": "value",
            "expression": f"group_neutralize(rank({terms}), sector)",
            "economic_intuition": "one signal from two datasets",
        }

    ideas = [
        idea("fnd_income", "ts_mean(scl_mood, 40)"),
        idea("fnd_assets", "anl_eps_mean"),
        idea("fnd_income", "mdl_x_value_score"),
        idea("fnd_assets", "adv20"),  # adv20 is free
    ]
    respx.post(URL).mock(return_value=gemini_reply(ideas))
    result, _, _ = generate_round(client, kb, store, Hurdles(), n=5)
    kept = [i for i in result.ideas if i.kept]
    assert len(kept) == 2  # each of the four uses fundamental_b
    out = [i for i in result.ideas if not i.kept]
    assert all("dataset fundamental_b" in i.problems[0] and i.outranked for i in out)


def test_dataset_switch_never_plans_too_many_slots_per_dataset(store):
    for family in FAMILIES:
        for i in range(3):
            _dead_lineage(store, family, dataset="other", i=i)
    for dataset in PREFERRED_DATASETS[1:]:
        for i in range(3):
            _dead_lineage(store, "value", dataset=dataset, i=i)
    plan = plan_round(memory(store), 5)
    assert plan.switched == "dataset"
    assert [s.dataset for s in plan.slots] == [PREFERRED_DATASETS[0]] * ASKED_PER_DATASET + [
        None
    ] * 2


def test_unknown_family_rejected(kb, store, client):
    with pytest.raises(ValueError):
        generate_round(client, kb, store, Hurdles(), family="crypto")


# ---- CLI --------------------------------------------------------------------------------
@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "credentials.env").write_text(
        f"LLM_MODEL={LITE}\nGEMINI_API_KEY=test-key\nLLM_RPM=100\n"
    )
    knowledge = tmp_path / "private" / "knowledge"
    knowledge.mkdir(parents=True)
    rows = "\n".join(
        f"| {f} | demo | 100% | 10 |"
        for f in ("anl_eps_mean", "fnd_income", "fnd_assets", "volume", "adv20")
    )
    (knowledge / "fields.md").write_text(
        "## DATASET: Analyst (analyst_a)\n\n| Field ID | Description | Coverage | Alpha Count |\n"
        f"|---|---|---|---|\n{rows}\n"
    )
    monkeypatch.chdir(tmp_path)
    for var in ("DATA_DIR", "KNOWLEDGE_DIR", "LLM_MODEL", "GEMINI_API_KEY", "LLM_RPM"):
        monkeypatch.delenv(var, raising=False)
    return tmp_path


@respx.mock
def test_cli_generate_prints_ideas_and_settings(project):
    respx.post(URL).mock(return_value=gemini_reply([IDEAS[0], IDEAS[2]]))
    res = CliRunner().invoke(app, ["generate", "--n", "2"])
    assert res.exit_code == 0, res.output
    out = res.output
    assert "v1" in out and "Alpha Expression" in out and "Economic Intuition" in out
    assert "ts_decay_linear(ts_delta(anl_eps_mean, 20), 5)" in out
    for setting in ("Region", "USA", "TOP3000", "Truncation", "0.08", "Pasteurization"):
        assert setting in out
    assert "Neutralization" in out and "Test Period" in out
    assert "dropped" in out and "1 of 2 ideas kept" in out
    quota = CliRunner().invoke(app, ["quota"])
    assert LITE in quota.output


@respx.mock
def test_cli_generate_says_when_google_is_busy(project):
    respx.post(URL).mock(return_value=httpx.Response(500, json={"error": {"message": "x"}}))
    res = CliRunner().invoke(app, ["generate", "--n", "1"])
    assert res.exit_code == 1
    assert (
        "is overloaded at Google" in res.output and "details:" in res.output and "500" in res.output
    )


def test_cli_generate_dry_run_makes_no_call(project):
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(URL)
        res = CliRunner().invoke(app, ["generate", "--dry-run"])
    assert res.exit_code == 0, res.output
    assert not route.called and "Fields by dataset" in res.output


def test_cli_generate_bad_family(project):
    res = CliRunner().invoke(app, ["generate", "--family", "crypto"])
    assert res.exit_code == 2


# ---- multi-dataset, pasted and half-working alphas ----------------------------------------
NEUTRAL = "group_neutralize(rank({}), sector)"
MIX = NEUTRAL.format("0.5 * rank(ts_delta(anl_eps_mean, 60)) + 0.5 * rank(ts_mean(scl_mood, 5))")


def test_a_mix_names_every_dataset_and_family(kb, store):
    _tested(store, MIX, [1.06])  # typed in by hand, no family saved
    mem = Memory.load(store, kb, Hurdles())
    o = mem.outcomes[0]
    assert o.datasets == ["analyst_a", "socialmedia_a"]
    assert set(o.families) == {"momentum", "sentiment"}
    (block,) = building_blocks(store, mem, kb)
    assert "analyst_a+socialmedia_a" in block and "a mix of 2 datasets" in block
    (line,) = mem.summaries()
    assert "analyst_a+socialmedia_a" in line and "(pasted)" in line
    assert "anl_eps_mean" not in line  # no field names of pasted alphas
    assert store.ideas() == []  # inferred only, nothing written


def test_half_working_ideas_do_not_exhaust_a_family(kb, store):
    for i, sharpe in enumerate((-0.71, 0.84, 0.6)):
        code = NEUTRAL.format(f"ts_mean(scl_mood, {i + 5})")
        _tested(store, code, [sharpe], "sentiment", "socialmedia_a")
    assert plan_round(Memory.load(store, kb, Hurdles()), 5).exhausted_families == []
    for i in range(3):
        _tested(store, NEUTRAL.format(f"ts_mean(scl_mood, {i + 50})"), [0.1])  # pasted
    assert plan_round(Memory.load(store, kb, Hurdles()), 5).exhausted_families == ["sentiment"]


def test_long_only_results_still_count_as_dead(kb, store):
    _tested(store, "rank(ts_mean(scl_mood, 5))", [0.9], "sentiment", "socialmedia_a")
    mem = Memory.load(store, kb, Hurdles())
    assert mem.is_dead(mem.outcomes[0]) and building_blocks(store, mem, kb) == []


def test_save_pasted_keeps_the_family_and_the_lineage(kb, store):
    first = lint(MIX, kb)
    a, existed = save_pasted(store, kb, MIX, first, family="value")
    assert not existed and [(i.round_id, i.family) for i in store.ideas()] == [("manual", "value")]
    code = NEUTRAL.format("ts_mean(scl_mood, 5)")
    b, _ = save_pasted(store, kb, code, lint(code, kb), parent_id=a.id)
    assert (b.version, b.lineage_id) == (2, a.lineage_id) and len(store.ideas()) == 1
    code = NEUTRAL.format("fnd_income")
    save_pasted(store, kb, code, lint(code, kb))
    assert store.ideas()[-1].family == "quality"  # inferred from its dataset


# ---- descriptions, raw prices, direction, dropped ideas -------------------------------------
@pytest.fixture
def described(kb):
    for name, dataset, desc in (
        ("news_last", "news_a", "Price when the story broke"),
        ("scl_vec", "socialmedia_a", "Sentiment vector, made up"),
    ):
        kb.fields[name] = FieldRecord(name, dataset=dataset, description=desc)
    return kb


def _news_idea(signal, **kw):
    return {
        "family": "sentiment",
        "expression": f"group_neutralize(rank(ts_decay_linear({signal}, 10)), sector)",
        "economic_intuition": "Slow reaction.",
        **kw,
    }


def test_prompt_labels_each_field_and_marks_vectors(described, store):
    plan = plan_round(memory(store), 5)
    args = (Hurdles(), memory(store), plan)
    system, prompt = build_prompt(described, *args, Counter({"news_last": 4}))
    assert (
        "news_last (used 4x, avoid): share price when news came out (a price, not the tone)\n"
        in prompt
    )
    assert "scl_vec (vector: write vec_avg(scl_vec)): sentiment" in prompt
    assert "vec_avg, vec_sum" in prompt.split("Operators: ")[1].splitlines()[0]
    assert "Go by the label" in system and "Never rank a raw price" in system
    assert '"position"' in system
    del described.fields["scl_vec"]
    assert "vec_avg" not in build_prompt(described, *args, Counter())[1]


def _runs(text, n):
    """Every run of n words on one line; a field name (with its underscores) is one word."""
    lines = [re.findall(r"[a-z0-9%_]+", x) for x in text.lower().splitlines()]
    return {" ".join(w[i : i + n]) for w in lines for i in range(len(w) - n + 1)}


def leaked(sent, kb, n=3):
    """Runs of n words of any description (whole ones when shorter) that the prompt holds,
    apart from words that stand in our own labels."""
    ours, sent = " ".join(sorted(LABELS)), _runs(sent, n) | _runs(sent, 2)
    found = set()
    for rec in kb.fields.values():
        size = min(n, len(re.findall(r"[a-z0-9%_]+", (rec.description or "").lower())))
        if size >= 2:
            found |= _runs(rec.description, size) & sent - _runs(ours, size)
    return found


@respx.mock
def test_no_description_text_reaches_gemini(described, store, client):
    for i, rec in enumerate(list(described.fields.values())):
        text = f"{rec.description or 'Daily thing'} zqx{i} plus hidden wording zqy{i}"
        described.fields[rec.id] = replace(rec, description=text)
    route = respx.post(URL).mock(return_value=gemini_reply([_news_idea("news_last")]))
    generate_round(client, described, store, Hurdles(), n=1)  # leaves a dropped idea behind
    assert "zqx" in " ".join(store.dropped()[0].reasons)  # the user does see the description
    generate_round(client, described, store, Hurdles(), n=1)
    for call in route.calls:
        body = call.request.content.decode().replace("\\n", "\n")
        assert "zqx" not in body and "zqy" not in body and "hidden wording" not in body
        assert "news_last: share price when news came out" in body
        assert not leaked(body, described)
    assert leaked("x Price when the story broke", described)  # the check itself works


@pytest.mark.skipif(not PRIVATE_KNOWLEDGE.is_dir(), reason="private knowledge files not present")
def test_no_description_text_from_the_real_notes_reaches_the_prompt(store):
    kb = KnowledgeBase(PRIVATE_KNOWLEDGE).load()
    if kb.is_empty:
        pytest.skip("private knowledge folder has no parsable files")
    system, prompt = build_prompt(
        kb, Hurdles(), memory(store), plan_round(memory(store), 5), Counter()
    )
    assert not leaked(system + "\n" + prompt, kb)


@pytest.mark.parametrize(
    ("name", "dataset", "description", "label"),
    [
        ("close", "pv_base", "Made-up closing price", "share price"),
        ("n0", "news_a", "Price when the story broke", NEWS_PRICE),
        ("n1", "news_a", "Top price before the story", PRICE_BEFORE_NEWS),
        ("n3", "news_a", "Low price after the story", PRICE_AFTER_NEWS),
        ("o1", "option_b", "Call breakeven price, 20 days", "option-implied price"),
        ("n2", "news_a", "% price change in first minute after news", "return after news"),
        ("a1", "analyst_a", "EPS mean of estimations", "analyst estimate per share"),
        ("a2", "analyst_a", "EBIT middle of estimations", "analyst estimate of a company total"),
        ("a9", "analyst_a", "Net profit, consensus guess", "analyst estimate of a company total"),
        ("o9", "option_a", "Historical volatility, made up", "past volatility of the share price"),
        ("a8", "analyst_a", "Assets, consensus guess", "analyst estimate of a company total"),
        ("a7", "analyst_a", "Number of guesses for net profit", "count of analyst estimates"),
        (
            "a6",
            "analyst_a",
            "Standard deviation of the guesses for sales",
            "spread between analyst estimates",
        ),
        (
            "o8",
            "option_a",
            "Skew, made up",
            "skew in option prices (high means protection is expensive)",
        ),
        ("a3", "analyst_a", "EBIT number of made-up estimations", "count of analyst estimates"),
        ("a4", "analyst_a", "Mean of estimations", "analyst estimate of an unnamed item"),
        ("f1", "fundamental_b", "Income before extra items", "reported income or cost"),
        ("f2", "fundamental_b", "Inventories, made up", "balance-sheet item"),
        ("f4", "fundamental_b", "Deferred Revenue, made up", "balance-sheet item"),
        ("f5", "fundamental_b", "Goodwill, made up", "balance-sheet item"),
        ("m1", "model_x", "Sales-to-market ratio", "valuation ratio, high means cheap"),
        ("s1", "socialmedia_a", "Sentiment score", "sentiment"),
        ("f3", "fundamental_b", "Made-up identification number", "unknown"),
        ("x1", "model_x", "Something nobody explained", "unknown"),
        ("x2", "model_x", None, "unknown"),
    ],
)
def test_field_labels(name, dataset, description, label):
    assert label_of(FieldRecord(name, dataset=dataset, description=description)) == label
    assert label in LABELS


def test_unknown_fields_are_offered_last(described):
    described.fields["scl_a"] = FieldRecord("scl_a", dataset="socialmedia_a", priority=True)
    lines = select_fields(described, Counter({"scl_vec": 3}))["socialmedia_a"]
    assert lines[0].startswith("scl_vec (used 3x") and lines[1] == "scl_a: unknown"


@respx.mock
def test_raw_price_ideas_are_dropped_and_recorded(described, store, client):
    good = _news_idea(
        "ts_mean(ts_delta(news_last, 20) / news_last, 40)", position="Buys\n risers; shorts x"
    )
    respx.post(URL).mock(return_value=gemini_reply([_news_idea("news_last"), good]))
    result, _, _ = generate_round(client, described, store, Hurdles(), n=2)
    raw, kept = result.ideas
    assert not raw.kept and "price in dollars" in raw.problems[0] and raw.alpha_id is None
    assert any("does not say which stocks" in n for n in raw.notes)
    assert kept.kept and not any("does not say which stocks" in n for n in kept.notes)
    saved = store.get(kept.alpha_id).intuition
    assert saved == "Slow reaction.\nPosition: Buys risers; shorts x"
    (dropped,) = store.dropped()
    assert dropped.round_id == result.round_id and dropped.family == "sentiment"
    assert "ts_decay_linear(news_last, 10)" in dropped.expression
    assert "W110" in dropped.reasons[0]


@respx.mock
def test_every_kind_of_dropped_idea_is_recorded(kb, store, client):
    respx.post(URL).mock(return_value=gemini_reply(IDEAS[:1]))
    generate_round(client, kb, store, Hurdles(), n=1)
    assert store.dropped() == []
    broken = {"family": "value", "expression": "rank(close)"}  # no intuition
    extra = [{**IDEAS[0], "expression": "rank(close)"}] * CANDIDATES
    respx.post(URL).mock(return_value=gemini_reply([broken, "text", *IDEAS[:3], *extra]))
    generate_round(client, kb, store, Hurdles(), n=3)
    reasons = {d.expression[:45]: d.reasons[0] for d in store.dropped()}
    assert "invalid" in reasons["text"]
    assert any("already alpha #1" in r for r in reasons.values())
    assert any("made_up_field" in r for r in reasons.values())
    every = [r for d in store.dropped() for r in d.reasons]
    assert any("economic_intuition missing" in r for r in every)
    assert any(f"more than the {CANDIDATES} ideas" in r for r in every)


@respx.mock
def test_a_reply_without_ideas_is_not_an_error(kb, store, client):
    respx.post(URL).mock(return_value=gemini_reply("none today"))
    result, _, _ = generate_round(client, kb, store, Hurdles(), n=2)
    assert result.ideas == [] and any("no list" in a for a in result.attempts)
