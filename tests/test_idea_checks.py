"""Checks of generated ideas against their own words, failed signals and submitted data."""

from collections import Counter

import pytest
import respx

from research_agent.generate import (
    TURNED,
    IdeaOut,
    Known,
    check_idea,
    generate_round,
    select_fields,
)
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import (
    FAMILIES_PATH,
    NO_FAMILIES,
    direction,
    family_name,
    load_families,
    price_called_mood,
    stated_direction,
    wrong_words,
)
from research_agent.knowledge.labels import ATTENTION, label_of
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint import lint
from research_agent.lint.grammar import parse
from research_agent.lint.inliner import resolve
from research_agent.results import SimResult
from research_agent.themes import Theme, load_themes
from tests.conftest import PROJECT_ROOT
from tests.test_generate import NEUTRAL, URL, client, gemini_reply, kb, store  # noqa: F401

FIELDS = {
    "spending": ("fundamental_b", "Made-up spending"),
    "q_income": ("fundamental_b", "Made-up income line"),
    "assets": ("fundamental_b", "Made-up assets"),
    "anl_total_a": ("analyst_a", "Made-up total A"),
    "anl_total_b": ("analyst_a", "Made-up total B"),
    "scl_mood": ("socialmedia_a", "Made-up sentiment"),
    "scl_crowd": ("socialmedia_a", "Made-up buzz count"),
}

FAMILIES = {"company totals": ["anl_total_*"], "crowd": ["scl_*"]}


@pytest.fixture
def more(kb):  # noqa: F811
    for name, (dataset, text) in FIELDS.items():
        kb.fields[name] = FieldRecord(name, dataset=dataset, description=text)
    return kb


def check(kb, core, known=None, **words):  # noqa: F811
    raw = {"family": "value", "economic_intuition": "why", "expression": NEUTRAL.format(core)}
    return check_idea(IdeaOut(**raw | words), kb, Counter(), known)


def add(store, core, sharpe=None, grade="FAIL"):  # noqa: F811
    code = NEUTRAL.format(core)
    alpha, _ = store.add_alpha(code_original=code, code_inline=code, ast_hash=code)
    if sharpe is not None:
        store.add_result(alpha.id, SimResult(sharpe=sharpe), grade)
    return alpha.id


# ---- direction ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("core", "field", "sign"),
    [
        ("ts_delta(spending / (q_income + 1), 250)", "spending", 1),
        ("-ts_delta(vec_avg(scl_mood), 5)", "scl_mood", -1),
        ("-(assets - spending)", "spending", 1),
        ("cap / assets", "assets", None),  # nothing says cap is above zero
        ("spending * q_income", "spending", None),
        ("ts_std_dev(spending, 20)", "spending", None),
        ("spending / ts_mean(spending, 60)", "spending", None),
        ("abs(spending)", "spending", None),
    ],
)
def test_direction_is_read_only_from_simple_code(core, field, sign):
    assert direction(resolve(parse(NEUTRAL.format(core)))[0], field) == sign


def test_code_against_the_stated_direction_is_dropped(more):
    core = "ts_delta(spending / assets, 250)"
    bad = check(more, core, main_field="spending", high_values="short")
    assert bad.problems == ["the idea says it shorts high spending, but the code buys it"]
    assert check(more, "-" + core, main_field="spending", high_values="Shorts").kept
    unsure = check(more, "ts_std_dev(spending, 60)", main_field="spending", high_values="short")
    assert unsure.kept  # the code does not settle it
    other = check(more, core, main_field="cap", high_values="short")
    assert other.kept  # not a field of this idea


LOW = "Buys stocks with low spending; shorts stocks with high spending."


def test_only_a_wrong_sign_is_turned_round_before_a_test(more):
    core = "ts_mean(spending / assets, 60)"
    says = {"main_field": "spending", "high_values": "short", "position": LOW}
    turned = check(more, core, **says)
    assert turned.kept and turned.lint.inlined == NEUTRAL.format("-" + core)
    assert turned.turned_from == NEUTRAL.format(core) and turned.notes[0] == TURNED
    short_long = check(more, "ts_mean(spending, 20) / assets - 1", **says)
    assert short_long.lint.inlined == NEUTRAL.format("-(ts_mean(spending, 20) / assets - 1)")
    high = LOW.replace("low", "x").replace("high", "low").replace("x", "high")
    back = check(more, "-" + core, **says | {"high_values": "buy", "position": high})
    assert back.kept and back.lint.inlined == NEUTRAL.format(core)
    right = check(more, "-" + core, **says)
    assert right.kept and right.turned_from is None


@pytest.mark.parametrize(
    "words",
    [
        {"position": "Buys cheap stocks; shorts expensive stocks."},
        {"position": "Buys stocks with low spending; shorts the rest."},
        {"position": "Buys stocks with low risk; shorts stocks with high risk."},  # not the field
        # a low price for high spending: the formula is right and the field is only divided by
        {"position": "Buys a low price relative to spending; shorts a high price to spending."},
        {"position": LOW.replace("spending", "spending volatility")},
        {"economic_intuition": "Companies with high spending tend to outperform."},  # argues both
    ],
)
def test_a_formula_is_not_turned_when_the_text_is_unclear(more, words):
    says = {"main_field": "spending", "high_values": "short", "position": LOW} | words
    idea = check(more, "ts_mean(spending / assets, 60)", **says)
    assert not idea.kept and idea.turned_from is None


def test_a_signal_is_never_turned_after_its_result(more, store):  # noqa: F811
    core = "ts_mean(spending / assets, 60)"
    add(store, core, -1.4)
    known = Known.load(store, more, FAMILIES)
    says = {"main_field": "spending", "high_values": "short", "position": LOW}
    idea = check(more, core, known, **says)
    assert not idea.kept and idea.turned_from is None and "which failed" in idea.problems[0]


def test_a_wrong_answer_about_high_values_is_ignored_when_text_and_code_agree(more):
    says = {"main_field": "spending", "high_values": "buy", "position": LOW}
    idea = check(more, "-ts_mean(spending / assets, 60)", **says)
    assert idea.kept and idea.turned_from is None and "was ignored" in idea.notes[0]


@respx.mock
def test_a_turned_formula_is_saved_with_what_gemini_wrote(client, more, store):  # noqa: F811
    code = NEUTRAL.format("ts_mean(spending / assets, 60)")
    raw = {"family": "value", "dataset": "fundamental_b", "expression": code, "position": LOW}
    raw |= {"economic_intuition": "why", "main_field": "spending", "high_values": "short"}
    respx.post(URL).mock(return_value=gemini_reply([raw]))
    result, _, _ = generate_round(client, more, store, Hurdles(), n=1)
    saved = store.get(result.ideas[0].alpha_id)
    assert saved.code_original == code and "rank(-ts_mean(" in saved.code_inline
    assert saved.change_note.endswith(TURNED)


def test_text_against_the_code_is_only_flagged(more):
    text = (
        "Buys stocks with decreasing spending relative to earnings over the year;"
        " shorts stocks with increasing relative spending."
    )
    idea = check(more, "ts_delta(spending / assets, 250)", position=text)
    assert idea.kept and "check the direction: the text shorts high spending" in idea.notes[0]
    assert not any("direction" in n for n in check(more, "-spending / assets", position=text).notes)
    for vague in (
        "Buys stocks with low spending; shorts the rest.",
        "Buys stocks with low price to high spending; shorts stocks with high price to spending.",
        "Buys cheap stocks; shorts expensive stocks.",
    ):
        assert stated_direction(vague, "spending") is None


# ---- repeats --------------------------------------------------------------------------------
def test_a_failed_signal_with_another_lookback_or_group_is_dropped(more, store):  # noqa: F811
    failed = add(store, "-ts_std_dev(spending / assets, 60)", 0.5)
    add(store, "ts_mean(spending / assets, 60)", 1.5, "PASS")
    add(store, "ts_mean(q_income / assets, 60)")  # not tested yet
    known = Known.load(store, more, FAMILIES)
    again = check(more, "-ts_std_dev(spending / assets, 20)", known)
    assert f"the same signal as alpha #{failed}, which failed" in again.problems[0]
    raw = IdeaOut(
        family="value",
        economic_intuition="why",
        expression="group_neutralize(rank(-ts_std_dev(spending / assets, 60)), sector)",
    )
    assert not check_idea(raw, more, Counter(), known).kept
    assert check(more, "ts_std_dev(spending / assets, 20)", known).kept  # the opposite bet
    assert check(more, "ts_mean(spending / assets, 20)", known).kept
    assert check(more, "ts_mean(q_income / assets, 20)", known).kept


# ---- close relatives ---------------------------------------------------------------------------
def test_relatives_of_submitted_data(more, store):  # noqa: F811
    done = add(
        store,
        "0.5 * rank(ts_mean(anl_total_a / cap, 120)) + 0.5 * rank(ts_mean(spending, 20))",
        1.6,
        "PASS",
    )
    store.mark_submitted(done)
    known = Known.load(store, more, FAMILIES)
    assert known.related == {"anl_total_b": "company totals"}
    same = check(more, "ts_mean(anl_total_b / cap, 60)", known)
    assert "already uses company totals data in the same way" in same.problems[0]
    other = check(more, "anl_total_b / cap", known)
    assert other.kept and any("company totals" in n for n in other.notes)
    assert not check(more, "anl_total_a / assets", known).kept  # the very same field
    lines = select_fields(more, Counter(), known.taken, known.related)["analyst_a"]
    assert any(x.startswith("anl_total_b (close to my submitted alphas)") for x in lines)
    assert not any(x.startswith("anl_total_a") for x in lines)


def test_the_family_file_is_the_users_own(tmp_path):
    assert load_families(tmp_path) == {} and not (tmp_path / FAMILIES_PATH).exists()
    example = load_families_text(PROJECT_ROOT / "data_families.example.toml", tmp_path)
    assert family_name("example_total_x", example) == "made-up example"
    assert family_name("another", example) is None
    path = tmp_path / FAMILIES_PATH
    path.write_text("not toml [", encoding="utf-8")
    assert load_families(tmp_path) == {}


def load_families_text(source, root):
    (root / FAMILIES_PATH).parent.mkdir(parents=True, exist_ok=True)
    (root / FAMILIES_PATH).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    return load_families(root)


def test_a_round_says_when_no_related_fields_are_listed(more, store):  # noqa: F811
    def notes(families):
        result, _, _ = generate_round(
            None, more, store, Hurdles(), n=2, dry_run=True, families=families
        )
        return result.plan.notes

    assert NO_FAMILIES not in notes({})  # nothing submitted, nothing to stay away from
    store.mark_submitted(add(store, "ts_mean(anl_total_a / assets, 60)", 1.6, "PASS"))
    assert NO_FAMILIES in notes({}) and NO_FAMILIES in notes(None)
    assert NO_FAMILIES not in notes(FAMILIES)


# ---- words, denominators, themes ----------------------------------------------------------------
def test_attention_and_sentiment_are_not_mixed_up(more):
    assert label_of(more.fields["scl_crowd"]) == ATTENTION
    buzz, mood = "Fades bursts of social buzz.", "Follows improving investor mood."
    assert "field measures sentiment" in wrong_words(buzz, ["scl_mood"], more)
    assert "field measures attention" in wrong_words(mood, ["scl_crowd"], more)
    assert wrong_words(mood, ["scl_mood"], more) is None
    assert wrong_words(buzz + mood, ["scl_mood"], more) is None
    assert wrong_words(buzz, ["volume"], more) is None
    dropped = check(more, "-ts_delta(scl_mood, 5)", economic_intuition=buzz)
    assert not dropped.kept


def test_a_price_is_not_news_tone(more):
    for name, text in (("n_ton", "Price when the story broke"), ("n_pct", "% price change, 1 h")):
        more.fields[name] = FieldRecord(name, dataset="news_a", description=text)
    tone = {"position": "Buys stocks with better tone; shorts stocks with worse tone"}
    idea = check(more, "ts_delta(n_ton / close, 5)", **tone)
    assert not idea.kept and "only a share price" in idea.problems[0]
    assert not check(more, "ts_mean(n_pct, 20)", **tone).kept
    slow = "Investors pay little attention to news, so prices drift."
    risers = "Buys stocks that rose after news; shorts stocks that fell"
    assert check(more, "ts_mean(n_pct, 20)", economic_intuition=slow, position=risers).kept
    text = "A change in news tone is not priced in yet."
    assert price_called_mood(text, risers, ["n_ton"], more)
    for fields in (["scl_mood"], ["n_ton", "scl_mood"], ["volume", "close"], []):
        assert price_called_mood(text, tone["position"], fields, more) is None


def test_ideas_that_mix_units_are_dropped_only_when_clear(more):
    for name, text in (
        ("anl_a", "EPS estimate, made up"),
        ("fnd_a", "Made-up earnings per share"),
    ):
        dataset = "analyst_a" if name == "anl_a" else "fundamental_b"
        more.fields[name] = FieldRecord(name, dataset=dataset, description=text)
    more.fields["anl_n"] = FieldRecord(
        "anl_n", dataset="analyst_a", description="Made-up number of estimates"
    )
    mixed = check(more, "ts_mean((anl_a - anl_n) / close, 60)")
    assert not mixed.kept and "number of estimates" in mixed.problems[0]
    clear, unsure = check(more, "ts_mean(anl_a / assets, 20)"), check(more, "fnd_a / assets")
    assert not clear.kept and clear.problems[0].startswith("W114")
    assert unsure.kept and "W114" in {w.code for w in unsure.lint.warnings}


@pytest.mark.parametrize(
    ("core", "warned"),
    [
        ("spending / (q_income + 1)", True),
        ("spending / ts_mean(q_income, 60)", True),
        ("spending / abs(q_income)", False),
        ("q_income / assets", False),
        ("q_income / cap", False),
    ],
)
def test_denominators_that_can_be_negative_are_warned_about(more, core, warned):
    codes = [w.code for w in lint(NEUTRAL.format(core), more).warnings]
    assert ("W112" in codes) == warned


@respx.mock
def test_the_theme_is_saved_with_the_idea(more, store, client, tmp_path):  # noqa: F811
    themes = [Theme("Slow spending", "companies that invest less do better")]
    idea = {"family": "value", "economic_intuition": "x"}
    ideas = [
        {**idea, "expression": NEUTRAL.format("-spending / assets"), "theme": "slow spending"},
        {**idea, "expression": NEUTRAL.format("q_income / assets"), "theme": "made up"},
    ]
    route = respx.post(URL).mock(return_value=gemini_reply(ideas))
    result, _, _ = generate_round(client, more, store, Hurdles(), n=2, themes=themes)
    assert [i.theme for i in result.ideas] == ["Slow spending", None]
    first = result.ideas[0].alpha_id
    assert store.idea_themes() == {first: "Slow spending"}
    sent = route.calls[0].request.content.decode()
    assert "main_field" in sent and "high_values" in sent
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "idea_themes.md").write_text(
        "- [ ] Slow spending: companies that invest less do better.\n"
        "- [ ] Not in the notes: a pasted alpha used it. (fields: other_field)\n",
        encoding="utf-8",
    )
    assert [(t.tried, t.alphas) for t in load_themes(tmp_path, store, more)] == [
        (False, [first]),
        (False, []),
    ]
    store.add_result(first, SimResult(sharpe=0.1), "FAIL")
    add(store, "ts_mean(other_field_2, 5)", 0.4)
    assert all(t.tried for t in load_themes(tmp_path, store, more))
