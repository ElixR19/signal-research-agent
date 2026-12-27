"""One test, ever, for a theme with a new reason although its kind of data is closed."""

import pytest

from research_agent.adapt import EXPLORING, FAVOURED, Mix
from research_agent.blends import find_blends
from research_agent.generate import generate_round, run_once
from research_agent.hurdles import Hurdles, read_hurdles_file
from research_agent.idea_checks import either_way
from research_agent.lint import lint
from research_agent.lint.grammar import parse
from research_agent.lint.inliner import resolve
from research_agent.results import SimResult
from research_agent.themes import load_themes
from tests.test_adapt import idea, ideas, slot  # noqa: F401
from tests.test_blends import ONE, SIGNALS, Log, profit

CODE = "group_neutralize(rank(-ts_mean(ts_std_dev(opt_f2, 20) / ts_mean(opt_f2, 20), 60)), sector)"
CORE = CODE.removeprefix("group_neutralize(rank(").removesuffix("), sector)")
THEME = "- [ ] Restless: unsteady stocks do worse. (needs: opt_f2)\n"


@pytest.fixture
def shut(ideas, tmp_path):  # noqa: F811
    """Option data is closed; the plan has one favoured and two exploring slots."""
    path = tmp_path / "private" / "idea_themes.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(THEME, encoding="utf-8")
    ideas.gemini.ideas = [idea("fun_f0", "ts_rank(fun_f0 / cap, 250)")]

    def mix(plan, _data):
        plan.exhausted_datasets = ["option_a"]
        exploring = [slot("fundamental_b", f, EXPLORING) for f in ("own_past", "level")]
        return Mix([slot("fundamental_b", "change", FAVOURED), *exploring], [], [])

    def go(n=1, tests=(("restless", CODE),), **kw):
        return generate_round(
            ideas.gemini,
            ideas.kb,
            ideas.store,
            Hurdles(),
            n=n,
            mix=mix,
            themes=load_themes(tmp_path, ideas.store, ideas.kb),
            one_tests=tests,
            **kw,
        )[0]

    ideas.go = go
    return ideas


def test_it_takes_an_exploring_slot_and_says_what_it_is(shut):
    r = shut.go()
    (kept,) = [i for i in r.ideas if i.kept]
    assert kept.single and kept.fields == ["opt_f2"] and kept.kind == EXPLORING
    assert kept.why[0].startswith("one test of a new reason") and "Restless" in kept.why[0]
    assert "one test of a new reason" in shut.store.get(kept.alpha_id).change_note
    slots = shut.store.mixes()[0]["slots"]
    assert len(slots) == 3 and [s.get("theme") for s in slots] == [None, None, "Restless"]
    assert "Write 2 ideas" in shut.gemini.prompt


def test_it_is_never_offered_twice_and_the_data_stays_closed(shut):
    first = next(i for i in shut.go().ideas if i.kept)
    assert not any(i.single for i in shut.go().ideas)  # started, though without a result yet
    shut.store.add_result(first.alpha_id, SimResult(sharpe=1.5, fitness=1.1), "NEAR_MISS")
    r = shut.go()
    assert not any(i.single for i in r.ideas) and r.plan.closed_themes == []


def test_a_run_by_hand_uses_up_the_test_and_the_theme(shut, tmp_path):
    a, _ = shut.store.add_alpha(
        code_original=CODE, code_inline=CODE, ast_hash=lint(CODE, shut.kb).ast_hash
    )
    themes = load_themes(tmp_path, shut.store, shut.kb)
    hurdles = Hurdles(one_tests=[("restless", CODE)])
    assert run_once(shut.store, shut.kb, hurdles.one_tests) == {}  # saved, but not run yet
    shut.store.add_result(a.id, SimResult(sharpe=0.1, fitness=0.1), "FAIL")
    assert run_once(shut.store, shut.kb, hurdles.one_tests) == {a.id: "restless"}
    generate_round(None, shut.kb, shut.store, hurdles, n=1, dry_run=True, themes=themes)
    assert themes[0].tried
    assert not any(i.single for i in shut.go().ideas)


def test_only_listed_themes_get_one(shut):
    assert not any(i.single for i in shut.go(tests=()).ideas)
    assert not any(i.single for i in shut.go(tests=(("Something else", CODE),)).ideas)


def test_a_field_of_a_submitted_alpha_may_be_used_in_another_way(shut):
    code = "group_neutralize(rank(ts_rank(opt_f2, 250)), sector)"
    a, _ = shut.store.add_alpha(code_original=code, code_inline=code, ast_hash="sent")
    shut.store.add_result(a.id, SimResult(sharpe=1.5, fitness=1.1), "PASS")
    shut.store.mark_submitted(a.id)
    kept = next(i for i in shut.go().ideas if i.single)
    assert kept.kept and "uses opt_f2 in another way" in kept.against[0]
    again = shut.go(tests=(("Restless", code),))  # but not in the same way
    assert not any(i.single for i in again.ideas)


def test_it_does_not_matter_whether_its_data_is_open(shut, tmp_path):
    def go(themes):
        plan = Mix(
            [slot("option_a", "level", FAVOURED), slot("option_a", "change", EXPLORING)], [], []
        )
        return generate_round(
            shut.gemini,
            shut.kb,
            shut.store,
            Hurdles(one_tests=[("restless", CODE)]),
            n=1,
            mix=lambda _plan, _data: plan,
            themes=themes,
            one_tests=[("restless", CODE)],
        )[0]

    themes = load_themes(tmp_path, shut.store, shut.kb)
    r = go(themes)
    assert not r.plan.exhausted_datasets and not themes[0].closed
    (kept,) = [i for i in r.ideas if i.kept and i.single]
    assert kept.fields == ["opt_f2"]
    assert "Restless" not in shut.gemini.prompt  # the model gets no try at it


def test_a_ticked_theme_is_never_tested(shut, tmp_path):
    path = tmp_path / "private" / "idea_themes.md"
    path.write_text(THEME.replace("[ ]", "[x]"), encoding="utf-8")
    assert not any(i.single for i in shut.go().ideas)


def test_a_single_test_that_lost_money_is_not_turned_round_in_a_blend(tmp_path):
    log = Log(tmp_path)
    code = ONE.format(SIGNALS["options"])
    log.add(code, profit(1, -1.5))
    for i, k in enumerate(("value", "news", "buzz")):
        log.add(ONE.format(SIGNALS[k]), profit(i + 5, 1.2))
    args = log.store, log.kb
    assert any(p["reversed"] for p in find_blends(*args, Hurdles(), log.cache).pool)
    listed = Hurdles(one_tests=[("x", code)])
    assert not any(p["reversed"] for p in find_blends(*args, listed, log.cache).pool)


def test_every_check_still_counts(shut):
    r = shut.go(tests=(("Restless", CODE.replace("opt_f2", "no_such_field")),))
    assert not any(i.single for i in r.ideas) and "No single test" in r.plan.mix.notes[0]
    assert len(r.plan.slots) == 3


def test_the_list_is_read_from_the_settings_file(tmp_path):
    path = tmp_path / "h.toml"
    path.write_text('[rounds]\none_tests = [["A theme", "rank(x)"]]\n', encoding="utf-8")
    assert read_hurdles_file(path).one_tests == [("A theme", "rank(x)")]
    assert Hurdles().one_tests == []


def test_a_mistake_in_the_list_is_told_and_stops_nothing(shut):
    r = shut.go(tests=(("restless", "group_neutralize(rank(opt_f2, sector"),))
    assert r.ideas and not any(i.single for i in r.ideas)
    assert any(n.startswith("No single test of 'Restless'") for n in r.plan.mix.notes)


def test_a_name_without_a_theme_is_told(shut):
    r = shut.go(tests=(("restles", CODE), ("restless", CODE)))
    assert "No single test of 'restles': no theme has this name." in r.plan.mix.notes
    assert [i.single for i in r.ideas if i.kept] == [True]


def test_the_model_gets_no_second_try_at_it(shut):
    shut.gemini.ideas = [idea("opt_f2", CORE)]
    r = shut.go(n=3)
    assert [i.single for i in r.ideas if i.kept] == [True]  # not twice in one round
    a = next(i.alpha_id for i in r.ideas if i.kept)
    shut.store.add_result(a, SimResult(sharpe=-1.1, fitness=-0.8, turnover=0.2), "FAIL")
    shut.gemini.ideas = [idea("opt_f2", CORE.removeprefix("-").replace("60", "90"))]
    (again,) = shut.go(n=3).ideas  # nor turned round later
    assert not again.kept and "no other version" in again.problems[0]


def test_the_same_signal_is_known_either_way_round(shut):
    def shape(core):
        return either_way(resolve(parse(ONE.format(core)))[0], shut.kb)

    assert shape("opt_f2 - fun_f0") == shape("fun_f0 - opt_f2") == shape("-(opt_f2 - fun_f0)")
    assert shape("opt_f2 / fun_f0") != shape("fun_f0 / opt_f2")
    other = resolve(parse("group_neutralize(zscore(-ts_mean(opt_f2, 5)), sector)"))[0]
    assert either_way(other, shut.kb) == shape("ts_mean(opt_f2, 60)")
