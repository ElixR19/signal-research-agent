"""Ideas written ahead of a round, with invented data and no network."""

from datetime import UTC, datetime, timedelta

import httpx
import pytest
import respx
from sqlmodel import Session, select

from research_agent import stock as K
from research_agent.adapt import EXPLORING, FAVOURED, Mix
from research_agent.generate import generate_round
from research_agent.hurdles import Hurdles
from research_agent.llm import LLMError
from research_agent.llm.gemini import PREPARE
from research_agent.results import SimResult
from research_agent.store import StoredIdea
from tests.test_adapt import idea, ideas, slot  # noqa: F401
from tests.test_llm import LITE, STRONG, busy, client, clock, quota, reply, url  # noqa: F401
from tests.test_research import click, lab, notes, past, step  # noqa: F401

PLAN = [slot("option_a", "level", FAVOURED), slot("fundamental_b", "own_past", EXPLORING)]


@pytest.fixture
def shop(ideas):  # noqa: F811
    """A Gemini with three ideas, and a stock that they can go to."""
    ideas.gemini.ideas = [
        idea("opt_f0", "ts_mean(opt_f0, 20)"),
        idea("opt_f1", "ts_rank(opt_f1, 250)"),  # not smoothed, so it never gets in
        idea("fun_f0", "ts_rank(fun_f0 / cap, 250)"),
    ]
    mix = {"mix": lambda _plan, _data: Mix(PLAN, [], [])}
    ideas.prepare = lambda: K.prepare(
        ideas.gemini, ideas.kb, ideas.store, Hurdles(), model="strong", **mix
    )
    ideas.round = lambda n=1, enough=1: generate_round(
        ideas.gemini,
        ideas.kb,
        ideas.store,
        Hurdles(),
        n=n,
        stock=lambda desk: K.fitting(desk, Hurdles()),
        enough=enough,
        **mix,
    )[0]
    return ideas


def test_only_ideas_that_pass_every_check_are_stored(shop):
    done = shop.prepare()
    assert (done["written"], done["stored"], done["model"]) == (3, 2, "m")
    assert any("20 days" in why for why in done["reasons"])
    assert [r.fields for r in shop.store.stock()] == [["opt_f0"], ["cap", "fun_f0"]]
    assert shop.store.alphas() == []  # nothing becomes an alpha before a round uses it
    assert shop.gemini.strong_only and shop.gemini.pace is PREPARE
    again = shop.prepare()
    assert again["stored"] == 0 and any("the same code" in why for why in again["reasons"])


def test_preparing_does_not_move_the_plan_of_the_next_round(shop):
    shop.prepare()
    assert shop.store.mixes() == [] and len(shop.store.mixes(ahead=True)) == 1
    shop.round()
    assert len(shop.store.mixes()) == 1 == len(shop.store.mixes(ahead=True))


def test_data_on_few_stocks_does_not_get_in(shop):
    shop.kb.fields["fun_f0"].coverage = 0.4
    assert shop.prepare()["stored"] == 1


def test_a_round_takes_from_the_stock_and_asks_nobody(shop):
    shop.prepare()
    shop.gemini.generate_json = None  # any call would fail
    r = shop.round()
    (used,) = [i for i in r.ideas if i.kept]
    assert used.kind == EXPLORING and shop.store.get(used.alpha_id) and r.model is None
    assert any(w.startswith("from the stock, written by m less than") for w in used.why)
    assert [r.fields for r in shop.store.stock()] == [["opt_f0"]]  # the other one waits on
    assert len(r.ideas) == 1 and r.from_stock == 2
    assert shop.store.ideas()[0].model == "m"


def test_with_too_few_it_asks_as_well_and_goes_on_without_an_answer(shop):
    shop.prepare()
    shop.gemini.ideas = [idea("opt_f2", "ts_mean(opt_f2, 60)")]
    r = shop.round(n=3, enough=6)
    assert {f for i in r.ideas if i.kept for f in i.fields} >= {"opt_f2", "fun_f0"}

    def fail(*_a, **_kw):
        raise LLMError("503", "Google is busy.")

    shop.gemini.generate_json = fail
    shop.store.add_stock(
        "x", '{"family": "value", "expression": "bad(", "economic_intuition": "x"}', [], "m", None
    )
    with pytest.raises(LLMError):  # the only stored idea is no good, so there is nothing to use
        shop.round(enough=6)


def test_no_answer_is_no_problem_with_something_in_stock(shop):
    shop.prepare()

    def fail(*_a, **_kw):
        raise LLMError("503", "Google is busy.")

    shop.gemini.generate_json = fail
    r = shop.round(enough=6)
    assert r.no_answer == "Google is busy." and sum(i.kept for i in r.ideas) == 1


def test_a_stored_idea_is_checked_again_before_use(shop):
    shop.prepare()
    code = "group_neutralize(rank(ts_rank(fun_f0 / cap, 120)), subindustry)"
    from research_agent.lint import lint

    lr = lint(code, shop.kb)
    a, _ = shop.store.add_alpha(code_original=code, code_inline=lr.inlined, ast_hash=lr.ast_hash)
    shop.store.add_result(a.id, SimResult(sharpe=0.1, fitness=0.1), "FAIL")
    r = shop.round()
    assert [i.fields for i in r.ideas if i.kept] == [["opt_f0"]]
    assert shop.store.stock() == [] and f"#{a.id}" in shop.store.dropped()[0].reasons[0]


def test_one_without_a_place_in_the_plan_waits(shop):
    shop.prepare()
    level = Mix([slot("option_a", "level", FAVOURED)], [], [])
    r = generate_round(
        None,
        shop.kb,
        shop.store,
        Hurdles(),
        n=2,
        mix=lambda _p, _d: level,
        stock=lambda desk: K.fitting(desk, Hurdles()),
        enough=1,
    )[0]
    assert [i.fields for i in r.ideas] == [["opt_f0"]]
    assert [r.fields for r in shop.store.stock()] == [["cap", "fun_f0"]]


def test_ages_are_in_words():
    now = datetime(2026, 1, 9, 12, tzinfo=UTC)
    for hours, text in ((0.5, "less than an hour ago"), (1, "1 hour ago"), (72, "3 days ago")):
        assert K.age_of(now - timedelta(hours=hours), now) == text


def test_a_damaged_idea_is_set_aside_and_stops_nothing(shop):
    shop.prepare()
    shop.store.add_stock("r", "{broken", ["opt_f0"], "strong", None)
    assert len(K.shelf(shop.store, shop.kb)) == 2  # the page still opens
    shop.store.add_stock("r", '{"family": 3}', ["opt_f0"], "strong", None)
    r = shop.round(n=2, enough=1)
    assert [i for i in r.ideas if i.kept] and r.from_stock
    with Session(shop.store.engine) as s:
        rows = list(s.exec(select(StoredIdea).where(StoredIdea.status == "aside")))
    assert [x.reason for x in rows] == ["its saved text is damaged"] * 2


# ---- patience ------------------------------------------------------------------------------
@respx.mock
def test_a_patient_client_waits_longer_and_says_so(quota, clock):  # noqa: F811
    quota.limits[STRONG].__dict__["daily"] = 20
    strong = respx.post(url(STRONG)).mock(return_value=busy())
    lite = respx.post(url(LITE)).mock(return_value=reply("[]"))
    c, said = client(quota), []
    c.pace, c.on_wait = PREPARE, said.append
    assert c.generate_json("hi", model=STRONG).model == LITE and lite.called
    assert strong.call_count == len(PREPARE.waits) + 1
    assert [s for s in clock.slept if s in PREPARE.waits][: len(PREPARE.waits)]
    assert any("is overloaded at Google. Trying again in 60 seconds" in s for s in said)
    assert sum(clock.slept) < PREPARE.patience


@respx.mock
def test_the_button_never_falls_back_to_another_model(quota):  # noqa: F811
    respx.post(url(STRONG)).mock(return_value=busy())
    lite = respx.post(url(LITE)).mock(return_value=reply("[]"))
    c = client(quota)
    c.pace, c.strong_only = PREPARE, True
    with pytest.raises(LLMError):
        c.generate_json("hi", model=STRONG)
    assert not lite.called


@respx.mock
def test_answers_that_never_come_do_not_take_longer_than_before(quota, clock):  # noqa: F811
    def slow(_request):
        clock.now += 300
        raise httpx.ReadTimeout("slow")

    started = clock.now
    strong = respx.post(url(STRONG)).mock(side_effect=slow)
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    c = client(quota)
    c.pace = PREPARE
    c.generate_json("hi", model=STRONG)
    assert strong.call_count == 2 and clock.now - started <= PREPARE.patience


@respx.mock
def test_no_try_starts_that_could_end_after_the_limit(quota, clock):  # noqa: F811
    def slow(_request):
        clock.now += 200
        return busy()

    started = clock.now
    strong = respx.post(url(STRONG)).mock(side_effect=slow)
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    c = client(quota)
    c.pace = PREPARE
    c.generate_json("hi", model=STRONG)
    assert strong.call_count == 2  # a third could have ended after 745 seconds
    assert clock.now - started < PREPARE.patience


# ---- on the page ----------------------------------------------------------------------------
def test_the_button_stores_ideas_and_the_next_round_uses_them(lab, monkeypatch, tmp_path):  # noqa: F811
    d = lab.get("/api/stock").json()
    assert d["ideas"] == [] and "LLM_MODEL_STRONG" in d["why_not"]
    assert lab.post("/api/stock/prepare", json={}).status_code == 409
    monkeypatch.setenv("LLM_MODEL_STRONG", "strong-model")
    d = lab.post("/api/stock/prepare", json={}).json()
    n = len(d["ideas"])
    assert n >= 4 and d["last"]["ok"] and "written by strong-model" in d["last"]["text"]
    assert all(i["model"] == "strong-model" and i["age"] and i["form"] for i in d["ideas"])
    assert lab.brain.requests == [] and lab.gemini.calls == 1
    path = tmp_path / "private" / "hurdles.toml"
    path.write_text("[rounds]\nadjust_plan = false\n", encoding="utf-8")
    r = click(lab)
    assert "of the stock fit this round" in notes(r, "ideas")
    assert "from the stock, written by strong-model" in notes(r, "ideas")
    assert len(lab.get("/api/stock").json()["ideas"]) < n


def test_the_round_says_when_stored_ideas_do_not_fit_its_plan(lab, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LLM_MODEL_STRONG", "strong-model")
    bank = lab.gemini.bank  # the plan never asks for this data: it has only two fields
    lab.gemini.bank = [
        i for i in bank if i.get("dataset") in ("pv_links_demo", "shortinterest_demo")
    ]
    n = len(lab.post("/api/stock/prepare", json={}).json()["ideas"])
    lab.gemini.bank = bank
    r = click(lab)
    assert n and f"{n} stored ideas have no place in this round's plan" in notes(r, "ideas")
    assert lab.gemini.calls == 2


def test_a_busy_google_stores_nothing(lab, monkeypatch):  # noqa: F811
    monkeypatch.setenv("LLM_MODEL_STRONG", "strong-model")
    lab.gemini.fail = LLMError("503", "Google's models are busy right now.")
    d = lab.post("/api/stock/prepare", json={}).json()
    assert d["ideas"] == [] and not d["last"]["ok"] and "busy" in d["last"]["text"]
