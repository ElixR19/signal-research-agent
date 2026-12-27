"""What a signal adds, the scores, and the mix of ideas that follows from them. Invented data."""

import json
import math
import random
from collections import Counter

import pytest

from research_agent import adapt as A
from research_agent.blends import Stats
from research_agent.evaluate import evaluate
from research_agent.forms import FORM_TEXT, forms_for, in_form, measure
from research_agent.forms import form_name as name_of
from research_agent.generate import (
    EXPLORING,
    FAVOURED,
    IdeaOut,
    Known,
    Memory,
    RoundPlan,
    check_idea,
    generate_round,
    untried_fields,
)
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import reason_against_position, reversed_direction
from research_agent.knowledge.labels import BAD_MOOD, FEW_MENTIONS, label_of
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint.grammar import parse
from research_agent.lint.inliner import resolve, to_source
from research_agent.llm import LLMResponse
from research_agent.profit import sharpe_of
from research_agent.results import SimResult
from tests.test_blends import DAYS, ONE, SIGNALS, Log, mixed, profit

NO_PLAN = RoundPlan([], [], [], [], [], "x")
DATA = ["analyst_a", "fundamental_b", "news_a", "option_a", "pv_links", "socialmedia_a"]


def core(text):
    return resolve(parse(text))[0]


def stats(**profits):
    return Stats({int(k[1:]): dict(zip(DAYS, v, strict=True)) for k, v in profits.items()})


def signal(i, dataset, form="level", added=0.0, sharpe=None, **kw):
    sharpe = added if sharpe is None else sharpe
    kw = {"thin": False, "line": i} | kw
    return A.Signal(i, form=form, datasets=frozenset([dataset]), sharpe=sharpe, added=added, **kw)


def evidence(*signals):
    return A.Evidence({s.id: s for s in signals}, {}, {s.line: s.id for s in signals})


def mix(ev=None, datasets=DATA, **kw):
    return A.plan_mix(ev or evidence(), datasets, NO_PLAN, **kw)


def count(m, key, kind=None):
    return Counter(s[key] for s in m.slots if kind in (None, s["kind"]))


# ---- added Sharpe -------------------------------------------------------------------------
def test_added_sharpe_is_what_is_left_after_the_alphas_i_have():
    mine, new = profit(1, 1.5), profit(2, 0.9)
    s = stats(a1=mine, a2=new, a3=mixed((0.7, mine), (0.3, new)), a4=mine)
    assert A.added_sharpe(2, [], s) == pytest.approx(sharpe_of(new), abs=0.02)
    assert A.added_sharpe(2, [1], s) == pytest.approx(0.9, abs=0.1)  # unrelated: nearly all of it
    # a mix of an old one and a new one adds what the new one does
    assert A.added_sharpe(3, [1], s) == pytest.approx(A.added_sharpe(2, [1], s), abs=0.1)
    assert A.added_sharpe(4, [1], s) == 0  # a copy adds nothing
    assert A.added_sharpe(9, [1], s) is None  # no history


def test_two_equal_alphas_do_not_break_the_sums():
    mine, new = profit(1, 1.5), profit(2, 0.9)
    s = stats(a1=mine, a2=new, a3=mine)
    assert A.added_sharpe(2, [1, 3], s) == pytest.approx(A.added_sharpe(2, [1], s), abs=0.02)


def test_value_counts_nothing_below_zero_for_thin_signals_or_for_copies():
    assert signal(1, "x", added=0.7).value == 0.7
    assert signal(1, "x", added=-0.7).value == 0 and signal(1, "x", added=9).value == A.MAX_VALUE
    assert signal(1, "x", added=0.7, thin=True).value == 0
    assert signal(1, "x", added=0.7, copy_of=2).value == 0
    assert signal(1, "x", added=None).value is None


def test_evidence_from_a_log(tmp_path):
    log = Log(tmp_path)
    p = [profit(i, s) for i, s in enumerate((1.6, 0.9, 0.8))]
    a = log.add(ONE.format(SIGNALS["value"]), p[0])
    b = log.add(ONE.format(SIGNALS["options"]), p[1])
    same = log.add(ONE.format(SIGNALS["news"]), p[1])
    thin = log.add(ONE.format(SIGNALS["buzz"]), p[2], stocks=1000)
    unsaved = log.add(ONE.format("ts_rank(news_tone, 60)"), p[2], save=False)
    log.store.mark_submitted(a)
    ev = A.load_evidence(log.store, log.kb, Hurdles(), log.cache)
    s = ev.signals
    assert abs(s[a].added) < 1.6 and s[a].value < s[b].value + 1
    assert s[b].value == pytest.approx(0.9, abs=0.1) and s[b].usable and s[b].form == "level"
    assert s[same].copy_of == b and s[same].value == 0  # repeating yourself never pays
    assert s[thin].thin and s[thin].value == 0 and s[thin].datasets == {"socialmedia_a"}
    assert s[unsaved].value is None and not ev.unread
    log.store.mark_submitted(unsaved)
    assert A.load_evidence(log.store, log.kb, Hurdles(), log.cache).unread == [unsaved]


# ---- scores -------------------------------------------------------------------------------
def test_scores_are_pulled_to_the_average_and_little_tested_data_gets_a_bit_extra():
    ev = evidence(signal(1, "a", added=1.2), signal(2, "b", added=0.0), signal(3, "b", added=0.0))
    scores = A.dataset_scores(ev, ["a", "b", "c"])
    overall = 0.4
    assert scores["a"].score == pytest.approx((1.2 + 2 * overall) / 3 + 0.3 / math.sqrt(2))
    assert scores["b"].score == pytest.approx(2 * overall / 4 + 0.3 / math.sqrt(3))
    assert scores["c"].score == pytest.approx(overall + 0.3) and scores["c"].average is None


def test_a_hedge_counts_with_its_own_weak_sharpe():
    hedge, good, turned = (
        signal(1, "a", added=1.2, sharpe=0.3),
        signal(2, "b", added=0.5, sharpe=1.1),
        signal(3, "c", added=0.8, sharpe=-0.2),
    )
    assert (hedge.worth, good.worth, turned.worth) == (0.3, 0.5, 0.0)
    assert hedge.usable and hedge.value == 1.2  # for a blend or a follow-up nothing changes
    assert signal(4, "a", added=None, sharpe=1.0).worth is None
    scores = A.dataset_scores(evidence(hedge, good, turned), ["a", "b", "c"])
    assert [scores[d].average for d in "abc"] == [0.3, 0.5, 0.0]


def test_data_on_too_few_stocks_gets_no_slots(ideas):
    kb, wanted = ideas.kb, ["option_a", "fundamental_b"]
    assert A.well_covered(wanted, kb, Hurdles(), evidence()) == wanted
    kb.fields["fun_f0"].coverage = 0.45
    assert A.well_covered(wanted, kb, Hurdles(), evidence()) == ["option_a"]
    kb.fields["fun_f0"].coverage = None  # not known, so it may be tried
    assert A.well_covered(wanted, kb, Hurdles(), evidence()) == wanted
    # the limit is a share of what the widest signal holds, which may be over 3,000 stocks
    for i in range(3):
        kb.fields[f"fun_f{i}"].coverage = 0.61
    ideas.add(ONE.format(SIGNALS["options"]), profit(1, 0.5), stocks=3140)
    wide = A.load_evidence(ideas.store, kb, Hurdles(), ideas.cache)
    assert A.well_covered(wanted, kb, Hurdles(), wide) == ["option_a"]
    assert A.well_covered(["fundamental_b"], kb, Hurdles(), wide) == [
        "fundamental_b"
    ]  # all there is


def test_a_line_counts_once_for_data_and_once_per_form():
    v1 = signal(1, "a", "change", added=0.2, sharpe=0.5)
    v2 = signal(2, "a", "level", added=0.9, sharpe=2.5, line=1)
    ev = A.Evidence({1: v1, 2: v2}, {}, {1: 2})
    assert A.dataset_scores(ev, ["a"])["a"].tested == 1
    assert A.dataset_scores(ev, ["a"])["a"].average == 0.9
    forms = A.form_scores(ev)
    assert forms["change"].average == 0.5 and forms["level"].average == A.MAX_VALUE


# ---- the mix ------------------------------------------------------------------------------
def test_eight_favoured_and_four_exploring_within_the_limits():
    m = mix(evidence(signal(1, "option_a", added=1.5), signal(2, "news_a", added=0.0)))
    assert len(m.slots) == 12 and count(m, "kind") == {FAVOURED: 8, EXPLORING: 4}
    assert max(count(m, "dataset").values()) <= 3
    forms = count(m, "form")
    assert set(forms) == set(FORM_TEXT) and max(forms.values()) <= 4
    assert mix().to_dict() == mix().to_dict()  # the same log, the same plan


def test_good_data_gets_more_and_the_exploring_slots_ignore_scores():
    tests = [signal(i, d, f) for i, (d, f) in enumerate((d, f) for d in DATA for f in FORM_TEXT)]
    poor = mix(evidence(*tests))
    best = [
        signal(s.id, *s.datasets, s.form, added=1.4 if s.datasets == {"option_a"} else 0.0)
        for s in tests
    ]
    good = mix(evidence(*best))
    # a good kind of data gets its full 3; what the others cannot take is explored
    assert count(good, "dataset")["option_a"] == 3 == max(count(good, "dataset").values())
    assert count(good, "kind")[EXPLORING] > 4 == count(poor, "kind")[EXPLORING]
    pairs = [
        [(s["dataset"], s["form"]) for s in m.slots if s["kind"] == EXPLORING] for m in (poor, good)
    ]
    assert pairs[0] == pairs[1][:4]


def test_data_whose_tests_all_counted_for_nothing_gets_no_favoured_slot():
    nothing = signal(1, "news_a", added=-0.4)
    m = mix(evidence(nothing, signal(2, "option_a", added=0.5)))
    assert max(count(m, "dataset").values()) <= 3
    assert "news_a" not in count(m, "dataset", FAVOURED) and count(m, "kind")[FAVOURED] == 8
    few = mix(evidence(nothing, *[signal(i, d) for i, d in enumerate(DATA) if d != "option_a"]))
    assert count(few, "dataset", FAVOURED).keys() == {"option_a"} and len(few.slots) == 12
    once = mix(evidence(nothing, signal(3, "news_a", added=0.6), signal(2, "option_a", added=0.5)))
    assert count(once, "dataset", FAVOURED)["news_a"]  # one of two did add something
    none = mix(evidence(*[signal(i, d) for i, d in enumerate(DATA)]))
    assert count(none, "kind") == {FAVOURED: 8, EXPLORING: 4}  # nothing left to prefer


def test_data_without_a_test_is_explored_first():
    tested = [signal(i, d) for i, d in enumerate(DATA[:4])]
    m = mix(evidence(*tested))
    first = [s["dataset"] for s in m.slots if s["kind"] == EXPLORING]
    assert set(first[:2]) == set(DATA[4:]) and len(set(first[:4])) == 4
    assert next(r for r in m.datasets if r["name"] == DATA[5])["why"] == "Not tested yet."


def test_nothing_moves_by_more_than_two_slots_between_rounds():
    rnd = random.Random(3)
    for seed in range(20):
        signals = [
            signal(i, rnd.choice(DATA), rnd.choice(list(FORM_TEXT)), rnd.uniform(-1, 2), seed / 10)
            for i in range(rnd.randint(0, 30))
        ]
        before = mix(evidence(*signals)).to_dict()
        new = [signal(100 + i, DATA[seed % 6], "steady", 1.5, 1.5) for i in range(12)]
        after = mix(evidence(*signals, *new), past=[json.loads(json.dumps(before))])
        for key, names in (("dataset", DATA), ("form", FORM_TEXT)):
            was = Counter(s[key] for s in before["slots"])
            now = count(after, key)
            stopped = {d["name"] for d in after.datasets if d["average"] == 0}  # may drop at once
            moved = [n for n in names if abs(was[n] - now[n]) > A.MAX_CHANGE]
            assert all(n in stopped and now[n] < was[n] for n in moved), (seed, key)
            assert max(now.values()) <= (3 if key == "dataset" else 4)


def test_few_kinds_of_data_still_fill_the_round():
    m = mix(datasets=["analyst_a", "option_a"])
    assert len(m.slots) == 12 and count(m, "dataset") == {"analyst_a": 6, "option_a": 6}


def test_data_with_3_dead_ideas_is_explored_a_little_and_never_favoured():
    open_ = {"pv_links": ["a", "b", "c"], "socialmedia_a": ["d", "e", "f"]}
    plan = RoundPlan([], [], [], [], [], "x", reopened=open_)
    # even when its old tests look good, and also when little else is left
    ev = evidence(signal(1, "pv_links", added=1.5), signal(2, "option_a", added=0.5))
    for datasets in (DATA[:4], ["analyst_a", "option_a"], ["option_a"]):
        m = A.plan_mix(ev, datasets, plan)
        assert len(m.slots) == 12 and not open_.keys() & count(m, "dataset", FAVOURED).keys()
        explored = count(m, "dataset", EXPLORING)
        assert explored["socialmedia_a"] and max(explored[d] for d in open_) <= 2
    why = next(r["why"] for r in m.datasets if r["name"] == "pv_links")
    assert "only its untried fields" in why


def test_market_risk_is_only_asked_for_as_a_level():
    m = mix(datasets=[*DATA, "model_risk", "news_tone"])
    assert {s["form"] for s in m.slots if s["dataset"] == "model_risk"} == {"level"}
    assert "steady" not in {s["form"] for s in m.slots if s["dataset"] == "news_tone"}
    assert set(forms_for("option_a")) == set(FORM_TEXT) and len(m.slots) == 12


def test_an_idea_explores_only_when_it_is_the_pair_asked_for():
    slots = [
        {"dataset": "a", "form": "level", "kind": EXPLORING, "family": "value"},
        {"dataset": "a", "form": "change", "kind": FAVOURED, "family": "value"},
    ]
    m = A.Mix(slots, [], [])
    assert m.kinds_of([({"a"}, "steady"), ({"a"}, "level"), ({"b"}, "level")]) == [
        FAVOURED,
        EXPLORING,
        None,
    ]
    assert m.kinds_of([({"a"}, "steady"), ({"a"}, "change")]) == [None, FAVOURED]


def test_the_comparison_of_favoured_and_exploring():
    rows = [
        {"kind": FAVOURED, "value": 0.5},
        {"kind": FAVOURED, "value": 0.1},
        {"kind": EXPLORING, "value": None},
    ]
    a, b = A.summarise(rows)
    assert (a["tested"], a["usable"], a["average"]) == (2, 1, 0.3)
    assert (b["tested"], b["usable"], b["average"]) == (0, 0, None)


# ---- in a round of ideas ------------------------------------------------------------------
class Gemini:
    def __init__(self, ideas):
        self.ideas = ideas

    def generate_json(self, prompt, **_kw):
        self.prompt = prompt
        return LLMResponse({"ideas": self.ideas}, "", "m", attempts=[])


def idea(field, code):
    return {
        "family": "sentiment",
        "expression": ONE.format(code),
        "economic_intuition": "A reason.",
        "position": f"Buys stocks with high {field}; shorts stocks with low {field}.",
        "main_field": field,
        "high_values": "buy",
    }


@pytest.fixture
def ideas(tmp_path):
    log = Log(tmp_path)
    for i in range(3):
        for ds, text in (("option_a", "Implied volatility"), ("fundamental_b", "Total assets")):
            name = f"{ds[:3]}_f{i}"
            log.kb.fields[name] = FieldRecord(name, description=text, dataset=ds, coverage=0.9)
    log.gemini = Gemini(
        [idea("opt_f0", "ts_mean(opt_f0, 20)"), idea("opt_f1", "ts_rank(opt_f1, 250)")]
        + [idea("fun_f0", "ts_rank(fun_f0 / cap, 250)")]
    )

    def go(n, chosen):
        plan = A.Mix(chosen, [], [])
        return generate_round(
            log.gemini, log.kb, log.store, Hurdles(), n=n, mix=lambda _plan, _data: plan
        )[0]

    log.go = go
    return log


def slot(dataset, form, kind):
    return {"dataset": dataset, "form": form, "kind": kind, "family": "sentiment"}


def test_one_of_the_ideas_that_get_tested_explores(ideas):
    chosen = [slot("option_a", "own_past", FAVOURED), slot("fundamental_b", "own_past", EXPLORING)]
    r = ideas.go(1, chosen)
    kept = [i for i in r.ideas if i.kept]
    assert [i.fields for i in kept] == [["cap", "fun_f0"]] and kept[0].kind == EXPLORING
    assert ideas.store.idea_slots() == {kept[0].alpha_id: EXPLORING}
    assert ideas.store.mixes()[0]["slots"] == chosen
    assert "dataset=fundamental_b, form: ts_rank(x / y, 250)" in ideas.gemini.prompt


def test_news_slots_ask_for_a_long_average(ideas):
    ideas.go(1, [slot("news_a", "own_past", FAVOURED)])
    assert "where x is ts_mean(your field, 60)" in ideas.gemini.prompt


def test_option_data_against_its_own_past_is_asked_for_smoothed(ideas):
    ideas.go(1, [slot("option_a", "own_past", FAVOURED)])
    assert "ts_rank(x / y, 250)" in ideas.gemini.prompt
    assert "where x is ts_mean(your field, 20)" in ideas.gemini.prompt
    ideas.go(1, [slot("option_a", "change", FAVOURED)])
    assert "where x is" not in ideas.gemini.prompt


def test_fields_with_the_same_measure_count_as_one(ideas):
    same = {"volatility": ["opt_f*"]}
    r = generate_round(ideas.gemini, ideas.kb, ideas.store, Hurdles(), n=5, same=same)[0]
    a, b, _ = r.ideas
    assert a.kept and "another idea in this round uses volatility" in b.problems[0]
    ideas.store.add_result(a.alpha_id, SimResult(sharpe=1), "FAIL")
    known = Known.load(ideas.store, ideas.kb, {}, same=same)
    raw = IdeaOut.model_validate(idea("opt_f2", "ts_mean(opt_f2, 60)"))
    found = check_idea(raw, ideas.kb, Counter(), known)
    assert f"the same measure in the same way as #{a.alpha_id}" in found.problems[0]


# ---- forms --------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("code", "form"),
    [
        *((text.split("  (")[0], key) for key, (text, _) in FORM_TEXT.items()),
        ("ts_mean(ts_backfill(a - b, 60), 40)", "difference"),
        ("-ts_decay_linear(ts_av_diff(a, 60), 5)", "short_long"),
        ("ts_decay_linear(a_fast - a, 10)", "difference"),
        ("ts_zscore(a, 126)", "own_past"),
        ("a / (cap + 1)", "level"),
    ],
)
def test_the_form_of_a_formula(code, form):
    assert name_of(core(code)) == form


def test_the_same_measure_in_another_form():
    sign, x = measure(core("-ts_decay_linear(ts_delta(a / b, 63), 20)"))
    assert sign == -1 and to_source(x) == "a / b"
    assert to_source(in_form("own_past", sign, x)) == "-ts_rank(a / b, 250)"
    assert measure(core("-ts_std_dev(a / b, 120)")) is None  # its level would mean something else
    assert to_source(measure(core("ts_mean(a, 20) - ts_mean(a, 120)"))[1]) == "a"
    assert to_source(measure(core("ts_mean(ts_backfill(a, 60), 40)"))[1]) == "ts_backfill(a, 60)"


# ---- new kinds of data --------------------------------------------------------------------
def test_labels_of_the_new_data():
    def label(dataset, text):
        return label_of(FieldRecord("f", description=text, dataset=dataset))

    assert (
        label("news_tone", "Tone of company news, made up")
        == "tone of company news (high is good news)"
    )
    assert label("news_tone", "Number of stories in a day") == "number of news items"
    assert label("socialmedia_a", "Few mentions, made up") == FEW_MENTIONS
    assert label("socialmedia_a", "Bad mood, made up") == BAD_MOOD
    assert label("model_risk", "Beta, made up") == "beta to the market"
    assert "follows the market" in label("model_risk", "How much is due to the market")


def test_a_field_with_its_sign_turned_is_checked_the_other_way_round(ideas):
    ideas.kb.fields["mood_x"] = FieldRecord(
        "mood_x", description="Few mentions, made up", dataset="socialmedia_a"
    )
    says = "Buys stocks with little buzz; shorts stocks with heavy buzz."
    assert reversed_direction(says, FEW_MENTIONS) == 1
    assert reversed_direction("Buys a good mood; shorts a bad mood.", BAD_MOOD) == -1

    def problems(code, buys):
        raw = {**idea("mood_x", code), "position": says, "high_values": buys}
        raw["economic_intuition"] = "Attention fades."
        return check_idea(IdeaOut.model_validate(raw), ideas.kb, Counter()).problems

    assert problems("ts_mean(mood_x, 20)", "buy") == []
    assert "sign of this field is turned" in problems("-ts_mean(mood_x, 20)", "short")[0]


LOW_BETA = "Finds low beta or low market correlation names that earn higher risk-adjusted returns."
HIGH_RISK = "Buys stocks with high systematic risk; shorts stocks with low systematic risk."
YIELD = "Buys stocks with high cash flow yield; shorts stocks with low cash flow yield."


@pytest.mark.parametrize(
    ("reason", "position", "wrong"),
    [
        (LOW_BETA, HIGH_RISK, True),
        (LOW_BETA, "Buys stocks with low beta; shorts stocks with high beta.", False),
        ("It favors stocks with lower idiosyncratic risk.", HIGH_RISK, False),  # something else
        (
            "It favors stocks with lower idiosyncratic risk.",
            "Buys stocks with high unsystematic risk; shorts stocks with low unsystematic risk.",
            True,
        ),
        ("Companies with stronger cash flow yield tend to outperform.", YIELD, False),
        ("High cash flow yield is bad.", YIELD, True),
        ("High cash flow yield is not good.", YIELD, False),  # unclear, so left alone
        ("Low cash flow yield is good. High cash flow yield is good.", YIELD, False),
        ("Cash flow is harder to dress up than earnings.", YIELD, False),
        (LOW_BETA, "Buys the best stocks.", False),
    ],
)
def test_the_reason_and_the_position_agree(reason, position, wrong):
    assert bool(reason_against_position(reason, position)) is wrong


def test_an_idea_that_argues_against_itself_is_dropped(ideas):
    ideas.kb.fields["sys_x"] = FieldRecord(
        "sys_x", description="Market share", dataset="model_risk"
    )
    raw = {**idea("sys_x", "ts_decay_linear(sys_x, 20)"), "position": HIGH_RISK}
    raw["economic_intuition"] = LOW_BETA
    found = check_idea(IdeaOut.model_validate(raw), ideas.kb, Counter()).problems
    assert found == ["its reason calls low values good, but it says it buys high ones"]


def test_a_text_about_levels_does_not_fit_code_that_buys_changes(ideas):
    def found(code, position):
        raw = {**idea("opt_f0", code), "position": position, "high_values": ""}
        problems = check_idea(IdeaOut.model_validate(raw), ideas.kb, Counter()).problems
        return any("rising or falling" in p for p in problems)

    levels = "Buys stocks with low charges; shorts stocks with high charges."
    moves = "Buys stocks with high growth in charges; shorts stocks with falling charges."
    short_long = "ts_mean(opt_f0, 20) - ts_mean(opt_f0, 120)"
    assert found(short_long, levels) and found("ts_delta(opt_f0, 63)", levels)
    assert not found(short_long, moves) and not found("ts_mean(opt_f0, 20)", levels)


def test_a_change_in_market_risk_is_held_back(ideas):
    for name in ("beta_x", "share_x"):
        ideas.kb.fields[name] = FieldRecord(name, description="Beta to it", dataset="model_risk")
    ideas.kb.fields["returns"] = FieldRecord("returns", dataset="pv_base")

    def held(code):
        raw = IdeaOut.model_validate({**idea("beta_x", code), "position": "", "high_values": ""})
        return any("only its level" in p for p in check_idea(raw, ideas.kb, Counter()).problems)

    assert held("-ts_decay_linear(ts_delta(beta_x, 63), 20)") and held("-ts_std_dev(beta_x, 120)")
    assert not held("-ts_decay_linear(beta_x, 20)")
    assert not held("-(ts_std_dev(returns, 63) * sqrt(share_x))")


# ---- data with 3 dead ideas ---------------------------------------------------------------
def dead(log, field, how):
    alpha = log.add(ONE.format(how.format(field)), profit(len(how), 0.1), says=0.1)
    ds = log.kb.fields[field].dataset
    about = {"family": "sentiment", "dataset": ds, "horizon": "short", "theme": None, "slot": None}
    log.store.add_idea(alpha, round_id="r", fields=[field], model="m", **about)


@pytest.fixture
def closed(ideas):
    """Three failed ideas on two option fields; five option fields that nobody has tried."""
    for i, text in enumerate(("Implied volatility", "Put-to-call ratio", "Put-to-call ratio")):
        ideas.kb.fields[f"opt_n{i}"] = FieldRecord(f"opt_n{i}", text, 0.9, dataset="option_a")
    ideas.kb.fields["opt_n3"] = FieldRecord("opt_n3", "Put-to-call ratio", 0.9, dataset="option_a")
    for how in ("ts_mean({}, 20)", "ts_rank({}, 250)", "ts_delta({}, 5)"):
        dead(ideas, "opt_f0", how)
    return ideas


def left(log, families=None):
    memory = Memory(log.store.lineage_outcomes(lambda r: evaluate(r)))
    known = Known.load(log.store, log.kb, families or {})
    return untried_fields(log.store, log.kb, memory, known, ["option_a"])


def test_only_the_kind_of_field_that_failed_is_closed(closed):
    # three dead ideas on implied volatility close all of it, but not the put-to-call ratios
    assert left(closed) == {"option_a": ["opt_n1", "opt_n2", "opt_n3"]}
    # a close relative of a tried field counts as tried, and two fields are too few to reopen
    assert left(closed, {"x": ["opt_f0", "opt_n1"]}) == {}


def test_the_prompt_offers_only_the_untried_fields_of_closed_data(closed):
    def chosen(plan, datasets):
        assert "option_a" not in datasets and "option_a" in plan.reopened
        return A.Mix([slot("option_a", "level", EXPLORING)], [], [])

    r = generate_round(closed.gemini, closed.kb, closed.store, Hurdles(), n=1, mix=chosen)[0]
    text = closed.gemini.prompt
    assert r.plan.reopened == {"option_a": ["opt_n1", "opt_n2", "opt_n3"]}
    assert "In option_a, 3+ ideas failed: use only the fields listed below" in text
    assert "Exhausted datasets" not in text and "with dataset option_a" not in text
    offered = {f for f in closed.kb.fields if f"{f}: " in text}
    assert {"opt_n1", "opt_n2", "opt_n3"} <= offered and not {"opt_f0", "opt_f1"} & offered


def test_closed_data_without_a_slot_stays_closed(closed):
    def chosen(plan, datasets):
        return A.Mix([slot("fundamental_b", "level", EXPLORING)], [], [])

    r = generate_round(closed.gemini, closed.kb, closed.store, Hurdles(), n=1, mix=chosen)[0]
    assert r.plan.reopened == {} and "Exhausted datasets (avoid): option_a" in closed.gemini.prompt
