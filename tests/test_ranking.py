"""Which ideas of a round are kept, the lessons Gemini gets, and used-up yields."""

import re
from collections import Counter

import pytest
import respx

from research_agent.blends import Discounts, find_blends, is_tilted
from research_agent.generate import (
    FORMS,
    OUTRANKED,
    SAME_FORM,
    SET_ASIDE,
    IdeaOut,
    Known,
    check_idea,
    generate_round,
    is_single_signal,
    select_fields,
    was_outranked,
)
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import (
    FAMILIES_PATH,
    load_used_up,
    shape_of,
    used_up_yield,
    yields_to_avoid,
)
from research_agent.knowledge.defaults import LOOKBACK_GRID
from research_agent.knowledge.parser import FieldRecord
from research_agent.lessons import lessons
from research_agent.lint.grammar import parse
from research_agent.lint.inliner import resolve
from research_agent.ranking import (
    Candidate,
    Context,
    Score,
    form_of,
    kind_of,
    likely_turnover,
    pick,
    score,
    too_fast,
)
from research_agent.results import SimResult
from research_agent.themes import load_themes, parse_themes
from tests.test_blends import ONE, full, log, profit  # noqa: F401
from tests.test_brain_cli_ui import project  # noqa: F401
from tests.test_generate import URL, client, gemini_reply, kb, store  # noqa: F401
from tests.test_panel_dashboard import panel  # noqa: F401

NEUTRAL = "group_neutralize(rank({}), sector)"
USED_UP = {"operating profit": ["fnd_income*"]}


def node(core):
    return resolve(parse(NEUTRAL.format(core)))[0]


@pytest.fixture
def priced(kb):  # noqa: F811
    kb.fields["cap"] = FieldRecord(
        "cap", description="Made-up market capitalization", dataset="pv_base"
    )
    kb.fields["close"] = FieldRecord(
        "close", description="Made-up closing price", dataset="pv_base"
    )
    kb.fields["news_a"] = FieldRecord(
        "news_a", description="% change", dataset="news_a", coverage=0.9
    )
    return kb


def idea(core, **words):
    raw = {"family": "value", "economic_intuition": "why", "position": "Buys stocks with more"}
    return raw | {"expression": NEUTRAL.format(core)} | words


def add(store, core, sharpe=None, grade="FAIL"):  # noqa: F811
    code = NEUTRAL.format(core)
    alpha, _ = store.add_alpha(code_original=code, code_inline=code, ast_hash=code)
    if sharpe is not None:
        store.add_result(alpha.id, SimResult(sharpe=sharpe, sub_universe_sharpe=0.0), grade)
    return alpha.id


# ---- the rules ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("core", "speed"),
    [
        ("fnd_income / fnd_assets", "slow"),
        ("ts_decay_linear(anl_eps_mean / close, 20)", "slow"),
        ("ts_rank(fnd_income / cap, 120)", "fine"),
        ("ts_mean(news_a, 20)", "fast"),
        ("ts_mean(news_a, 60)", "fine"),
        ("ts_decay_linear(ts_delta(scl_mood, 60), 5)", "fast"),
    ],
)
def test_turnover_is_guessed_from_the_data_and_the_smoothing(priced, core, speed):
    assert likely_turnover(node(core), priced) == speed


def test_points_say_in_words_what_counts(priced):
    priced.confirmed = {"scl_mood"}
    priced.fields["scl_mood"].coverage = 0.9
    ctx = Context({"analyst data"}, [(frozenset({"fnd_income"}), 7)])
    good = score(node("ts_mean(scl_mood, 20)"), ["scl_mood"], priced, ctx)
    assert good.bad == [] and len(good.good) == 4
    poor = score(node("fnd_income / fnd_assets"), ["fnd_income", "fnd_assets"], priced, ctx)
    assert "it uses the same data as #7, which failed" in poor.bad
    assert "it would probably hardly trade" in poor.bad and poor.points < good.points
    assert kind_of("pv_links") == "connected companies" and kind_of("new9") == "other data"


def test_the_best_are_spread_over_kinds_of_data():
    def one(i, points, kind, dataset):
        return Candidate(i, Score(points), {kind}, {dataset})

    found = [
        one(0, 5, "news", "news_a"),
        one(1, 5, "news", "news_a"),
        one(2, 5, "news", "news_a"),
        one(3, 4, "options", "option_a"),
        one(4, 0, "social media", "social12"),
    ]
    full_ones = []
    assert pick(found, 4, 2, lambda i, d: full_ones.append((i, d))) == [0, 3, 1, 4]
    assert full_ones == [(2, ["news_a"])]
    assert pick(found, 2, 2) == [0, 3]


# ---- variety and pace ---------------------------------------------------------------------
def test_the_form_leaves_out_fields_numbers_and_signs():
    change = form_of(node("ts_mean(ts_delta(fnd_income / cap, 63), 20)"))
    assert change == form_of(node("-ts_mean(ts_delta(anl_eps_mean / close, 20), 5)"))
    assert "fnd" not in change and "63" not in change
    for other in ("ts_mean(fnd_income / cap, 20)", "ts_mean(ts_zscore(fnd_income, 63), 20)"):
        assert form_of(node(other)) != change


def test_at_most_two_of_the_same_form_are_kept():
    def one(i, form):
        return Candidate(i, Score(5 - i), {str(i)}, {str(i)}, form)

    out = []
    found = [one(0, "a"), one(1, "a"), one(2, "a"), one(3, "b"), one(4, "")]
    assert pick(found, 5, 2, lambda i, d: out.append((i, d))) == [0, 1, 3, 4]
    assert out == [(2, [])]


def test_news_needs_a_longer_window(priced):
    assert "at least 40 days" in too_fast(node("ts_decay_linear(news_a, 10)"), priced)
    assert "at least 20 days" in too_fast(node("scl_mood"), priced)
    assert too_fast(node("ts_mean(news_a, 60)"), priced) is None
    assert too_fast(node("fnd_income / close"), priced) is None


def test_option_data_against_its_own_past_needs_smoothing(priced):
    priced.fields["opt_a"] = FieldRecord("opt_a", description="Made-up", dataset="option_a")
    raw = node("ts_rank(opt_a, 250)")
    assert "at least 20 days" in too_fast(raw, priced) and likely_turnover(raw, priced) == "fast"
    for fine in ("ts_rank(ts_mean(opt_a, 20), 250)", "opt_a / close", "ts_delta(opt_a, 63)"):
        assert too_fast(node(fine), priced) is None
    assert too_fast(node("ts_rank(fnd_income / close, 250)"), priced) is None


@respx.mock
def test_fast_and_uniform_ideas_are_set_aside(priced, store, client):  # noqa: F811
    replies = [
        idea("ts_decay_linear(news_a, 10)"),
        idea("ts_rank(fnd_income / cap, 60)"),
        idea("ts_rank(anl_eps_mean / close, 120)"),
        idea("-ts_rank(mdl_x_value_score / cap, 20)"),
    ]
    respx.post(URL).mock(return_value=gemini_reply(replies))
    result, system, _ = generate_round(client, priced, store, Hurdles(), n=5)
    news, *same = result.ideas
    assert not news.kept and news.outranked and news.problems[0].startswith(SET_ASIDE)
    assert [i.kept for i in same].count(True) == 2
    assert [i.problems for i in same if not i.kept] == [[SAME_FORM]]
    assert all(was_outranked(d.reasons) for d in store.dropped())
    assert "most 2 ideas of the same form" in system and "news over at least 40 days" in system


@respx.mock
def test_twelve_are_asked_for_and_the_best_are_saved(priced, store, client):  # noqa: F811
    replies = [
        idea("fnd_income / fnd_assets"),  # hardly trades
        idea("ts_mean(scl_mood, 20)"),
        idea("ts_rank(anl_eps_mean, 120)"),
        idea("made_up"),
        idea("ts_mean(scl_mood, 20)"),  # twice
    ]
    route = respx.post(URL).mock(return_value=gemini_reply(replies))
    result, system, prompt = generate_round(client, priced, store, Hurdles(), n=2)
    assert route.call_count == 1 and prompt.startswith("Write 12 ideas")
    assert "only the best 2" in system
    assert [i.kept for i in result.ideas] == [False, True, True, False, False]
    slow = result.ideas[0]
    assert slow.outranked and slow.problems[0].startswith(OUTRANKED)
    assert "hardly trade" in slow.problems[0] and result.ideas[1].why
    assert "same code" in result.ideas[4].problems[0]
    assert len(store.ideas()) == 2
    assert Counter(was_outranked(d.reasons) for d in store.dropped()) == {True: 1, False: 2}


# ---- used-up yields -----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("core", "found"),
    [
        ("ts_rank(fnd_income / cap, 120)", True),
        ("-cap / (fnd_income + 1)", True),
        ("ts_mean(ts_backfill(fnd_income, 60) / (close + 1), 20)", True),
        ("fnd_income / fnd_assets", False),  # no price in it
        ("fnd_assets / cap", False),
        ("ts_delta(fnd_income, 60)", False),
    ],
)
def test_a_used_up_yield_is_an_amount_over_a_price(priced, core, found):
    assert (used_up_yield(node(core), USED_UP, priced) == "operating profit") == found
    raw = IdeaOut(**idea(core))
    kept = check_idea(raw, priced, Counter(), Known(used_up=USED_UP))
    assert any("used up" in p for p in kept.problems) == found
    assert not any("used up" in p for p in check_idea(raw, priced, Counter()).problems)


def test_the_user_can_allow_a_used_up_yield_again(tmp_path, store):  # noqa: F811
    assert load_used_up(tmp_path) == {}
    path = tmp_path / FAMILIES_PATH
    path.parent.mkdir(parents=True)
    path.write_text(
        'used_up_yields = ["income", "not listed"]\n[families]\n"income" = ["fnd_income*"]\n',
        encoding="utf-8",
    )
    assert yields_to_avoid(tmp_path, store) == {"income": ["fnd_income*"]}
    store.avoid_yield("income", False)
    assert yields_to_avoid(tmp_path, store) == {} and "income" in load_used_up(tmp_path)
    store.avoid_yield("income")
    assert yields_to_avoid(tmp_path, store)


def test_the_page_switches_a_used_up_yield(panel, project):  # noqa: F811
    client_ = panel
    assert client_.get("/api/used-up").json() == []
    (project / FAMILIES_PATH).write_text(
        'used_up_yields = ["income"]\n[families]\n"income" = ["x_income*"]\n', encoding="utf-8"
    )
    assert client_.get("/api/used-up").json() == [{"family": "income", "avoid": True}]
    off = client_.post("/api/used-up", json={"family": "income", "avoid": False})
    assert off.json() == [{"family": "income", "avoid": False}]
    assert client_.post("/api/used-up", json={"family": "x", "avoid": True}).status_code == 404


def test_blends_leave_used_up_yields_out(full):  # noqa: F811
    from research_agent.blends import find_blends

    name = "opt_gap"
    full.kb.fields["cap"] = FieldRecord(
        "cap", description="Made-up market capitalization", dataset="pv_base"
    )
    code = ONE.format(f"ts_rank({name} / cap, 60)")
    new = full.add(code, profit(9, 1.4))
    before = find_blends(full.store, full.kb, Hurdles(), full.cache)
    assert new in before.signals
    after = find_blends(full.store, full.kb, Hurdles(), full.cache, used_up={"profit": [name]})
    assert new not in after.signals
    assert any(x["id"] == new and "used up" in x["why"] for x in after.left_out)


# ---- discounts ----------------------------------------------------------------------------
def test_discounts_come_from_the_blends_that_were_run():
    def run(miss, moved=False, reversed=False):
        return {"sharpe": 2.0, "real_sharpe": 2.0 - miss, "moved": moved, "reversed": reversed}

    none = Discounts.fit([])
    assert none.of(False, False) == 0.10 and none.of(True, True) == pytest.approx(0.75)
    d = Discounts.fit([run(-0.2), run(0.1), run(0.3, moved=True), run(0.9, True, True)])
    assert d.of(False, False) == 0.10  # never a bonus
    assert d.of(True, False) == pytest.approx(0.3)
    assert d.of(True, True) == pytest.approx(0.9)
    assert d.of(False, True) == pytest.approx(0.7)


def test_blends_with_a_tilted_part_have_their_own_discount():
    def run(miss, tilted=False):
        plain = {"moved": False, "reversed": False, "tilted": tilted}
        return plain | {"sharpe": 2.0, "real_sharpe": 2.0 - miss}

    assert Discounts.fit([]).of(False, False, True) == pytest.approx(0.5)
    d = Discounts.fit([run(0.2), run(0.8, True)], tilt_floor=0.4)
    assert d.of(False, False) == pytest.approx(0.2)  # the others do not pay for it
    assert d.of(False, False, True) == pytest.approx(0.8) and d.seen["tilted"] == 1
    assert Discounts.fit([run(0.2, True)], tilt_floor=0.4).tilted == 0.4  # at least this much
    for code, tilted in (
        ("rank(rank(ts_mean(x, 20)) * rank(adv20))", True),
        ("ts_mean(x, 20) * adv20", False),
        ("rank(volume / adv20)", False),
    ):
        assert is_tilted(resolve(parse(code))[0]) is tilted


def test_the_sub_universe_discount_comes_from_real_blends_too():
    def run(estimate, real):
        plain = {"sharpe": 2.0, "real_sharpe": 2.0, "moved": False, "reversed": False}
        return plain | {"sub_universe": estimate, "real_sub_universe": real}

    assert Discounts.fit([run(1.0, 0.5)], 0.1).sub_universe == 0.1  # one is too few
    d = Discounts.fit([run(1.0, 0.7), run(1.0, 0.9), run(None, 0.2)], 0.1)
    assert d.sub_universe == pytest.approx(0.2) and d.seen["sub_universe"] == 2
    assert Discounts.fit([run(0.5, 0.9), run(0.5, 0.9)], 0.1).sub_universe == 0.1  # no bonus


def test_room_is_what_is_left_after_the_sub_universe_discount(full):  # noqa: F811
    def rooms(least):
        hurdles = Hurdles(blend_sub_universe_discount=least)
        return find_blends(full.store, full.kb, hurdles, full.cache).blends

    best = rooms(0.0)[0]
    assert best.estimate.expected_sub_universe <= best.estimate.sub_universe
    assert best.sub_universe_needed == Hurdles().sub_universe_threshold(best.estimate.expected)
    for b in rooms(5.0):
        assert b.estimate.sub_discount == 5.0 and b.room < 0 and "sub-universe" in b.tightest


def test_the_discount_is_taken_off_every_suggestion(full):  # noqa: F811
    report = full.find()
    for b in report.blends:
        e = b.estimate
        assert e.expected == pytest.approx(e.sharpe - e.discount) and e.expected_fitness < e.fitness
        turned = any(p["reversed"] for p in b.parts)
        assert any("turned round" in w for w in b.warnings) == turned
        assert "expected about" in b.change_note


# ---- lessons and themes -------------------------------------------------------------------
def test_lessons_are_labels_and_numbers_only(priced, store):  # noqa: F811
    assert lessons(store, priced, Hurdles(), is_single_signal) == []
    priced.fields["fnd_income"] = FieldRecord(
        "fnd_income", description="Made-up income", dataset="fundamental_b"
    )
    for i, days in enumerate((20, 60, 120)):
        add(store, f"ts_rank(fnd_income / cap, {days})", 1.0 + i / 10)
        add(store, f"ts_mean(scl_mood, {days})", -0.3)
    add(store, "rank(fnd_income) + rank(scl_mood)", 3.0)  # a blend teaches nothing here
    lines = lessons(store, priced, Hurdles(), is_single_signal)
    assert lines[0].startswith("company accounts: worked.") and "Sharpe 1.20" in lines[0]
    assert lines[1].startswith("social media: weak so far.") and "opposite" in lines[1]
    assert "own past had an average Sharpe of 1.10 (3 tested), the others 0.30" in lines[2]
    text = " ".join(lines)
    assert "weak among the most liquid stocks (3 of 6)" in text
    assert not any(name in text for name in priced.fields if name not in {"cap", "close", "volume"})


def test_a_theme_brings_the_fields_it_needs(priced, store, tmp_path):  # noqa: F811
    for i in range(20):
        name = f"opt_{i:02d}"
        priced.fields[name] = FieldRecord(name, description="Made-up call IV", dataset="option_a")
    assert not any(f.startswith("opt_19") for f in select_fields(priced, Counter())["option_a"])
    path = tmp_path / "private" / "idea_themes.md"
    path.parent.mkdir()
    path.write_text(
        "- [ ] Vol change: rising volatility. (needs: opt_19)\n- [ ] No data: x. (needs: nope)\n",
        encoding="utf-8",
    )
    add(store, "ts_mean(opt_19, 60)", 0.2)
    change, none = load_themes(tmp_path, store, priced)
    assert not change.tried and not change.missing and none.missing  # needs never mean tried
    lines = select_fields(priced, Counter(), wanted=["opt_19"])["option_a"]
    # one measure over 20 windows: 3 of them, and the one that is needed
    assert any(f.startswith("opt_19") for f in lines) and len(lines) == 4
    assert parse_themes("- [ ] A: b (fields: c, d)")[0].fields == ["c", "d"]


def test_a_theme_is_tried_once_a_new_version_was_tested(priced, store, tmp_path):  # noqa: F811
    path = tmp_path / "private" / "idea_themes.md"
    path.parent.mkdir()
    path.write_text("- [ ] Cash yield: cheap.\n", encoding="utf-8")
    first = add(store, "fnd_income / cap")
    store.add_idea(
        first,
        round_id="r",
        family="value",
        dataset=None,
        horizon=None,
        fields=[],
        model=None,
        theme="Cash yield",
    )
    assert not load_themes(tmp_path, store, priced)[0].tried
    code = NEUTRAL.format("ts_rank(fnd_income / cap, 60)")
    v2, _ = store.add_alpha(code_original=code, code_inline=code, ast_hash=code, parent_id=first)
    store.add_result(v2.id, SimResult(sharpe=0.4), "FAIL")
    assert load_themes(tmp_path, store, priced)[0].tried


def test_every_slot_gets_a_form_that_gemini_can_write(priced, store, client):  # noqa: F811
    with respx.mock:
        respx.post(URL).mock(return_value=gemini_reply([]))
        _, _, user = generate_round(client, priced, store, Hurdles(), n=12)
    slots = [x for x in user.splitlines() if ", form: " in x]
    forms = Counter(x.split(", form: ")[1] for x in slots)
    assert len(slots) == 12 and max(forms.values()) <= 12 / len(forms)
    offered = {n for n, o in priced.operators.items() if o.offered}
    for form in FORMS:
        code = form.split("  (")[0]
        lookbacks = {int(n) for n in re.findall(r"\d+", code)}
        assert lookbacks <= LOOKBACK_GRID, form
        assert (form in forms) == (set(re.findall(r"ts_\w+", code)) <= offered)
    assert len({form_of(node(f.split("  (")[0])) for f in FORMS}) == len(FORMS)


def test_the_median_of_the_forecasts_repeats_their_mean(priced):
    a = shape_of(node("ts_mean(anl_cfps_mean / close, 20)"), priced)
    assert a == shape_of(node("ts_mean(anl_cfps_median / close, 60)"), priced)
    assert a == shape_of(node("ts_mean(anl_cfps_mean / close, 60)"), priced)
    assert a != shape_of(node("ts_mean(anl_cfps_high / close, 20)"), priced)
