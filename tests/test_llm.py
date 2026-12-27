"""Quota tracker and Gemini client, with mocked HTTP only (no live calls)."""

import json
import sqlite3
from datetime import datetime

import httpx
import pytest
import respx
from pydantic import SecretStr
from typer.testing import CliRunner

from research_agent.cli import app
from research_agent.config import AppConfig
from research_agent.llm import (
    GeminiClient,
    Limits,
    LLMError,
    QuotaExceeded,
    QuotaTracker,
    parse_json_text,
    who_answered,
)
from research_agent.llm.gemini import (
    BASE_URL,
    BUSY_WAIT,
    KEEP_CUT,
    OFFLINE,
    OVERLOADED,
    PREPARE,
    ROUND,
    SLOW,
    UNUSABLE,
    complete_items,
)
from research_agent.llm.quota import NONE_LEFT, NOT_OFFERED, PACIFIC, next_reset, pacific_day

LITE, STRONG, FALLBACK = "gemini-lite-test", "gemini-strong-test", "gemma-test-it"
SECOND = "gemini-second-test"
KEY = "test-key-not-real"


class FakeClock:
    def __init__(self, start: float) -> None:
        self.now = start
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


# 2026-12-19 10:00 Pacific
T0 = datetime(2026, 12, 19, 10, 0, tzinfo=PACIFIC).timestamp()


@pytest.fixture
def clock():
    return FakeClock(T0)


@pytest.fixture
def quota(tmp_path, clock):
    limits = {
        LITE: Limits(daily=3, rpm=2),
        STRONG: Limits(daily=4, rpm=4),
        SECOND: Limits(daily=9, rpm=9),
        FALLBACK: Limits(daily=5, rpm=30),
    }
    return QuotaTracker(tmp_path / "q.db", limits, clock=clock, sleep=clock.sleep)


def url(model: str) -> str:
    return f"{BASE_URL}/models/{model}:streamGenerateContent?alt=sse"


def stream(*parts, end: str | None = "STOP", tin: int = 10, tout: int = 5) -> bytes:
    """An answer as Google streams it: one ``data:`` line for each part. A tuple is a thought."""
    lines = []
    for i, part in enumerate(parts):
        content = {"text": part[0], "thought": True} if isinstance(part, tuple) else {"text": part}
        cand = {"content": {"parts": [content]}}
        if end and i == len(parts) - 1:
            cand["finishReason"] = end
        usage = {"promptTokenCount": tin, "candidatesTokenCount": tout, "thoughtsTokenCount": 7}
        lines.append(f"data: {json.dumps({'candidates': [cand], 'usageMetadata': usage})}\r\n\r\n")
    return "".join(lines).encode()


def reply(*parts, **kw) -> httpx.Response:
    return httpx.Response(200, content=stream(*parts, **kw))


class Breaks(httpx.SyncByteStream):
    """An answer that stops coming."""

    def __init__(self, sent: bytes, error: Exception) -> None:
        self.sent, self.error = sent, error

    def __iter__(self):
        yield self.sent
        raise self.error


def broken(sent: bytes, error: Exception | None = None) -> httpx.Response:
    return httpx.Response(200, stream=Breaks(sent, error or httpx.ReadError("gone")))


def client(quota, **kw) -> GeminiClient:
    kw = {"model": LITE, "fallback": FALLBACK, "http": httpx.Client()} | kw
    return GeminiClient(SecretStr(KEY), quota, **kw)


# ---- quota ------------------------------------------------------------------------------
def test_pacific_day_boundary():
    before = datetime(2026, 12, 19, 23, 59, tzinfo=PACIFIC).timestamp()
    assert pacific_day(before) == "2026-12-19"
    assert pacific_day(before + 120) == "2026-12-20"
    assert next_reset(before).hour == 0 and next_reset(before).day == 20


def test_budget_counts_and_resets_at_pacific_midnight(quota, clock):
    for _ in range(3):
        quota.record(LITE, status=200, ok=True)
    assert quota.used_today(LITE) == 3 and quota.remaining(LITE) == 0
    with pytest.raises(QuotaExceeded):
        quota.check_budget(LITE)
    clock.now = datetime(2026, 12, 20, 0, 1, tzinfo=PACIFIC).timestamp()
    assert quota.remaining(LITE) == 3
    quota.check_budget(LITE)


def test_rpm_waits_for_a_free_slot(quota, clock):
    assert quota.wait_for_slot(LITE) == 0
    quota.record(LITE, status=200, ok=True)
    clock.now += 10
    quota.record(LITE, status=200, ok=True)
    clock.now += 5
    waited = quota.wait_for_slot(LITE)  # oldest call was 15 s ago -> ~45 s to wait
    assert 44 < waited < 46 and clock.slept


def test_summary_rows(quota):
    quota.record(LITE, status=200, ok=True)
    quota.record(LITE, status=429, ok=False)
    rows = {r.model: r for r in quota.summary()}
    assert rows[LITE].used == 2 and rows[LITE].errors == 1 and rows[LITE].remaining == 1
    assert rows[FALLBACK].used == 0


def test_a_request_counts_before_it_is_sent(quota):
    calls = [quota.claim(LITE) for _ in range(3)]  # none of them has an answer yet
    with pytest.raises(QuotaExceeded):
        quota.claim(LITE)
    quota.finish(calls[0], status=503, ok=False)
    rows = {r.model: r for r in quota.summary()}
    assert rows[LITE].used == 3 and rows[LITE].errors == 1


# ---- JSON parsing ---------------------------------------------------------------------
def test_parse_json_text_variants():
    assert parse_json_text('[{"a": 1}]') == [{"a": 1}]
    assert parse_json_text('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_text("Sure! Here it is: [1, 2] hope it helps") == [1, 2]
    with pytest.raises(ValueError):
        parse_json_text("no json here")


# ---- client ---------------------------------------------------------------------------
@respx.mock
def test_generate_json_requests_json_mode_and_records(quota):
    route = respx.post(url(LITE)).mock(return_value=reply('{"ideas": []}'))
    res = client(quota).generate_json("hi", system="sys", purpose="test")
    assert res.data == {"ideas": []} and res.model == LITE and res.tokens_in == 10
    req = route.calls.last.request
    assert req.headers["x-goog-api-key"] == KEY and KEY not in str(req.url)
    body = req.read().decode()
    assert '"responseMimeType":"application/json"' in body.replace(" ", "")
    assert "systemInstruction" in body
    assert quota.used_today(LITE) == 1


@respx.mock
def test_falls_back_on_429(quota):
    respx.post(url(LITE)).mock(
        return_value=httpx.Response(
            429, json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota"}}
        )
    )
    fb = respx.post(url(FALLBACK)).mock(return_value=reply('```json\n[{"x": 1}]\n```'))
    res = client(quota).generate_json("hi", system="sys")
    assert res.model == FALLBACK and res.data == [{"x": 1}]
    assert "429" in res.attempts[0]
    body = fb.calls.last.request.read().decode()
    assert "responseMimeType" not in body and "systemInstruction" not in body  # gemma
    assert "sys" in body
    assert quota.used_today(LITE) == 1 and quota.used_today(FALLBACK) == 1


@respx.mock
def test_falls_back_when_local_budget_spent(quota):
    for _ in range(3):
        quota.record(LITE, status=200, ok=True)
    lite = respx.post(url(LITE)).mock(return_value=reply("[]"))
    respx.post(url(FALLBACK)).mock(return_value=reply("[]"))
    res = client(quota).generate_json("hi")
    assert res.model == FALLBACK and not lite.called


@respx.mock
def test_refuses_when_every_budget_is_spent(quota):
    for _ in range(3):
        quota.record(LITE, status=200, ok=True)
    for _ in range(5):
        quota.record(FALLBACK, status=200, ok=True)
    route = respx.post(url(LITE)).mock(return_value=reply("[]"))
    with pytest.raises(QuotaExceeded):
        client(quota).generate_json("hi")
    assert not route.called


@respx.mock
def test_non_retryable_error_raises_without_key(quota):
    respx.post(url(LITE)).mock(
        return_value=httpx.Response(400, json={"error": {"message": "bad request"}})
    )
    with pytest.raises(LLMError) as exc:
        client(quota).generate_json("hi")
    assert "400" in str(exc.value) and KEY not in str(exc.value)


@respx.mock
def test_invalid_json_moves_to_fallback(quota):
    respx.post(url(LITE)).mock(return_value=reply("not json at all"))
    respx.post(url(FALLBACK)).mock(return_value=reply("[]"))
    assert client(quota).generate_json("hi").model == FALLBACK


@respx.mock
def test_thought_parts_are_ignored(quota):
    respx.post(url(LITE)).mock(return_value=reply(("thinking...",), "[", "]"))
    assert client(quota).generate_json("hi").data == []


# ---- busy models ----------------------------------------------------------------------
def busy(status: int = 503) -> httpx.Response:
    return httpx.Response(status, json={"error": {"status": "UNAVAILABLE", "message": "demand"}})


@respx.mock
def test_strong_that_times_out_goes_to_lite_then_the_fallback(quota):
    strong = respx.post(url(STRONG)).mock(side_effect=httpx.ReadTimeout("slow"))
    lite = respx.post(url(LITE)).mock(return_value=reply("[]"))
    fb = respx.post(url(FALLBACK)).mock(return_value=reply("[]"))
    res = client(quota).generate_json("hi", model=STRONG)
    assert res.model == LITE and "ReadTimeout" in res.attempts[0]
    assert strong.call_count == 2 and lite.call_count == 1 and not fb.called
    assert quota.used_today(STRONG) == 2 and quota.used_today(LITE) == 1
    lite.mock(return_value=busy(500))
    assert client(quota).generate_json("hi", model=STRONG).model == FALLBACK


@pytest.mark.parametrize(("status", "calls"), [(503, 2), (500, 2), (429, 1)])
@respx.mock
def test_the_chosen_model_is_tried_once_more_unless_it_is_out_of_quota(quota, clock, status, calls):
    strong = respx.post(url(STRONG)).mock(return_value=busy(status))
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    assert client(quota).generate_json("hi", model=STRONG).model == LITE
    assert strong.call_count == calls == quota.used_today(STRONG)
    assert clock.slept == ([BUSY_WAIT] if calls == 2 else [])


@pytest.mark.parametrize("first", [busy(), busy(500), httpx.ReadTimeout("slow"), reply("no json")])
@respx.mock
def test_a_failure_that_clears_keeps_the_chosen_model(quota, first):
    respx.post(url(STRONG)).mock(side_effect=[first, reply("[]")])
    assert client(quota).generate_json("hi", model=STRONG).model == STRONG


@respx.mock
def test_only_a_503_repeats_a_model_that_was_not_chosen(quota):
    respx.post(url(STRONG)).mock(return_value=busy(429))
    lite = respx.post(url(LITE)).mock(return_value=busy(500))
    respx.post(url(FALLBACK)).mock(return_value=reply("[]"))
    assert client(quota).generate_json("hi", model=STRONG).model == FALLBACK
    assert lite.call_count == 1


@respx.mock
def test_every_model_busy_ends_with_plain_words(quota):
    routes = [respx.post(url(m)).mock(return_value=busy()) for m in (STRONG, LITE, FALLBACK)]
    with pytest.raises(LLMError) as exc:
        client(quota).generate_json("hi", model=STRONG)
    assert f"{STRONG} {OVERLOADED}; {LITE} {OVERLOADED}" in exc.value.plain
    assert "503" in str(exc.value) and "Nothing was lost" in exc.value.plain
    assert [r.call_count for r in routes] == [2, 2, 2]


@respx.mock
def test_the_fallback_is_the_last_resort(quota):
    lite = respx.post(url(LITE)).mock(return_value=reply("[]"))
    respx.post(url(FALLBACK)).mock(return_value=busy(500))
    with pytest.raises(LLMError):
        client(quota).generate_json("hi", model=FALLBACK)
    assert not lite.called


@pytest.mark.parametrize(
    ("outcome", "plain"),
    [
        ({"side_effect": httpx.ConnectError("no route")}, OFFLINE),
        ({"return_value": None}, UNUSABLE),
    ],
)
@respx.mock
def test_other_failures_do_not_blame_google(quota, outcome, plain):
    for m in (LITE, FALLBACK):
        respx.post(url(m)).mock(**{k: v or reply("not json") for k, v in outcome.items()})
    with pytest.raises(LLMError) as exc:
        client(quota).generate_json("hi")
    assert plain in exc.value.plain and OVERLOADED not in exc.value.plain


def test_who_answered_names_the_tier(tmp_path):
    cfg = AppConfig(
        root=tmp_path, llm_model=LITE, llm_model_strong=STRONG, llm_model_fallback=FALLBACK
    )
    assert who_answered(cfg, None, LITE) == f"Lite ({LITE}) wrote these ideas."
    text = who_answered(cfg, STRONG, LITE)
    assert text == f"Strong could not answer, so Lite ({LITE}) wrote these ideas."


# ---- a second strong model, limits and answers that break off ----------------------------
def ideas(n: int) -> str:
    return '{"ideas": [' + ", ".join(
        f'{{"name": "idea {i}", "tags": ["a, b", "["]}}' for i in range(n)
    )


@respx.mock
def test_the_second_strong_model_comes_before_lite(quota):
    respx.post(url(STRONG)).mock(return_value=busy())
    second = respx.post(url(SECOND)).mock(return_value=reply("[]"))
    lite = respx.post(url(LITE)).mock(return_value=reply("[]"))
    c = client(quota, second=SECOND)
    assert c.generate_json("hi", model=STRONG).model == SECOND and not lite.called
    second.mock(return_value=busy())
    c.strong_only = True
    with pytest.raises(LLMError) as exc:
        c.generate_json("hi", model=STRONG)
    assert not lite.called and second.call_count == 3
    assert SECOND in exc.value.plain and LITE not in exc.value.plain
    assert c.chain(LITE) == [LITE, FALLBACK]  # who asks for lite never gets a strong one


@respx.mock
def test_a_round_loses_five_minutes_at_most_on_a_model_that_hangs(quota, clock):
    limits = []

    def hang(request):
        limits.append(request.extensions["timeout"]["read"])
        clock.now += limits[-1]
        raise httpx.ReadTimeout("quiet")

    respx.post(url(STRONG)).mock(side_effect=hang)
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    for pace, most in ((ROUND, 300), (PREPARE, 720)):
        c, started = client(quota), clock.now
        c.pace = pace
        res = c.generate_json("hi", model=STRONG)
        assert clock.now - started <= most and SLOW in res.attempts[0]
        assert len(limits) == 2 and limits.pop() == limits.pop() == pace.quiet


@pytest.mark.parametrize(
    ("line", "thinks"), [(stream(("hm",), end=None), 1), (b": keep-alive\n\n", 0), (b"\n", 0)]
)
@respx.mock
def test_an_answer_that_never_ends_is_stopped(quota, clock, line, thinks):
    class Slow(httpx.SyncByteStream):
        def __iter__(self):
            for _ in range(100):
                clock.now += 50
                yield line

    strong = respx.post(url(STRONG)).mock(return_value=httpx.Response(200, stream=Slow()))
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    c, started, said = client(quota), clock.now, []
    c.pace, c.on_wait = ROUND, said.append
    res = c.generate_json("hi", model=STRONG)
    assert res.model == LITE and strong.call_count == 1 and SLOW in res.attempts[0]
    assert clock.now - started <= ROUND.longest + 50
    assert said.count(f"{STRONG} is thinking.") == thinks


@pytest.mark.parametrize(("status", "why"), [(404, NOT_OFFERED), (429, NONE_LEFT)])
@respx.mock
def test_a_model_without_answers_today_is_left_out_until_the_reset(quota, clock, status, why):
    detail = {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}
    error = {"status": "X", "message": "no", "details": [detail] if status == 429 else []}
    strong = respx.post(url(STRONG)).mock(
        return_value=httpx.Response(status, json={"error": error})
    )
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    assert client(quota).generate_json("hi", model=STRONG).model == LITE
    res = client(quota).generate_json("hi", model=STRONG)
    assert strong.call_count == 1 and why in res.attempts[0]
    assert {r.model: r.skipped for r in quota.summary()} == {
        LITE: None,
        STRONG: why,
        SECOND: None,
        FALLBACK: None,
    }
    clock.now += 24 * 3600
    client(quota).generate_json("hi", model=STRONG)
    assert strong.call_count == 2


@respx.mock
def test_a_429_without_a_daily_limit_does_not_end_the_day(quota):
    respx.post(url(STRONG)).mock(return_value=busy(429))
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    client(quota).generate_json("hi", model=STRONG)
    assert quota.skipped(STRONG) is None


def test_complete_items_of_a_list_that_broke_off():
    assert len(complete_items(ideas(7))) == 7
    assert len(complete_items(ideas(7)[:-5])) == 6
    assert complete_items("") == complete_items('{"ideas": [') == complete_items("[{") == []


@pytest.mark.parametrize("how", ["error", "limit", "message"])
@respx.mock
def test_the_complete_ideas_of_a_broken_answer_are_used(quota, how):
    text = ideas(KEEP_CUT) + ', {"name": "half'
    overload = b'data: {"error": {"code": 503, "status": "UNAVAILABLE", "message": "x"}}\n\n'
    answers = {
        "error": broken(stream(text, end=None)),
        "limit": reply(text, end="MAX_TOKENS"),
        "message": httpx.Response(200, content=stream(text, end=None) + overload),
    }
    strong = respx.post(url(STRONG)).mock(return_value=answers[how])
    res = client(quota).generate_json("hi", model=STRONG)
    assert res.model == STRONG and strong.call_count == 1
    assert [i["name"] for i in res.data] == [f"idea {i}" for i in range(KEEP_CUT)]
    assert f"{KEEP_CUT} complete ideas" in res.attempts[0]


@respx.mock
def test_too_little_of_an_answer_counts_as_none(quota):
    half = stream(ideas(KEEP_CUT - 1), end=None)
    strong = respx.post(url(STRONG)).mock(side_effect=[broken(half), broken(half)])
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    res = client(quota).generate_json("hi", model=STRONG)
    assert res.model == LITE and strong.call_count == 2 and "broke off" in res.attempts[0]


@respx.mock
def test_only_the_strong_models_get_a_thinking_level(quota):
    sent = []
    for m in (STRONG, SECOND, LITE, FALLBACK):
        answer = reply("[]") if m == FALLBACK else busy(429)
        respx.post(url(m)).mock(return_value=answer)
    c = client(quota, second=SECOND, thinking="low")
    c.generate_json("hi", model=STRONG)
    sent = [json.loads(x.request.read()).get("generationConfig", {}) for x in respx.calls]
    low = {"includeThoughts": True, "thinkingLevel": "low"}
    assert [g.get("thinkingConfig") for g in sent] == [low, low, None, None]
    c.pace = PREPARE  # leaves the level to Google
    assert c.body(STRONG, "hi", None)["generationConfig"]["thinkingConfig"] == {
        "includeThoughts": True
    }


@respx.mock
def test_a_model_that_refuses_the_thinking_level_is_asked_without_it(quota):
    no = httpx.Response(400, json={"error": {"message": "Thinking level is not supported"}})
    strong = respx.post(url(STRONG)).mock(side_effect=[no, reply("[]")])
    assert client(quota, thinking="low").generate_json("hi", model=STRONG).model == STRONG
    assert "thinkingConfig" not in strong.calls.last.request.read().decode()


@respx.mock
def test_a_second_model_that_refuses_the_request_does_not_stop_the_others(quota):
    respx.post(url(STRONG)).mock(return_value=busy(429))
    respx.post(url(SECOND)).mock(return_value=busy(403))
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    assert client(quota, second=SECOND).generate_json("hi", model=STRONG).model == LITE


@respx.mock
def test_every_call_is_kept_with_its_times_and_its_error(quota, clock):
    def slow(_request):
        clock.now += 20
        return httpx.Response(503, json={"error": {"message": f"overloaded {KEY}"}})

    respx.post(url(STRONG)).mock(side_effect=slow)
    respx.post(url(LITE)).mock(return_value=reply("[]"))
    client(quota).generate_json("hi", model=STRONG)
    calls = quota.latest()
    assert [c["model"] for c in calls] == [LITE, STRONG, STRONG]
    assert calls[0]["ok"] and calls[0]["error"] is None and calls[0]["status"] == 200
    assert calls[1]["ended"] - calls[1]["ts"] == 20 and calls[1]["status"] == 503
    assert OVERLOADED in calls[1]["error"] and KEY not in calls[1]["error"]


def test_a_log_of_an_older_version_gets_the_new_columns(tmp_path, clock):
    with sqlite3.connect(tmp_path / "q.db") as db:
        db.execute(
            "CREATE TABLE calls (id INTEGER PRIMARY KEY, model TEXT NOT NULL, day TEXT NOT NULL,"
            " ts REAL NOT NULL, status INTEGER, ok INTEGER NOT NULL,"
            " tokens_in INTEGER, tokens_out INTEGER, purpose TEXT)"
        )
        row = (LITE, pacific_day(T0), T0, 503, 0)
        db.execute("INSERT INTO calls (model, day, ts, status, ok) VALUES (?, ?, ?, ?, ?)", row)
    for _ in range(2):  # opening it again changes nothing
        q = QuotaTracker(tmp_path / "q.db", {LITE: Limits(3, 3)}, clock=clock, sleep=clock.sleep)
    assert q.used_today(LITE) == 1 and q.latest()[0]["error"] is None


def test_the_second_model_needs_a_first_one_and_can_be_switched_off(tmp_path):
    def second(**kw):
        return AppConfig(root=tmp_path, **({"llm_model": LITE} | kw)).second_model

    assert second() is None  # no strong model is set
    assert second(llm_model_strong=STRONG) == "gemini-3.6-flash"
    assert second(llm_model_strong="gemini-3.6-flash") is None
    assert second(llm_model_strong=STRONG, llm_model_second="none") is None
    cfg = AppConfig(root=tmp_path, llm_model=LITE, llm_model_strong=STRONG, llm_thinking="none")
    assert cfg.thinking_level is None
    text = who_answered(cfg, STRONG, "gemini-3.6-flash")
    assert text.endswith("so Second strong (gemini-3.6-flash) wrote these ideas.")


# ---- CLI ------------------------------------------------------------------------------
def test_cli_quota(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    (tmp_path / "credentials.env").write_text(
        f"LLM_MODEL={LITE}\nLLM_MODEL_FALLBACK={FALLBACK}\nLLM_DAILY_BUDGET=450\n"
    )
    monkeypatch.chdir(tmp_path)
    for var in ("DATA_DIR", "LLM_MODEL", "LLM_MODEL_FALLBACK", "LLM_DAILY_BUDGET"):
        monkeypatch.delenv(var, raising=False)
    res = CliRunner().invoke(app, ["quota"])
    assert res.exit_code == 0, res.output
    assert LITE in res.output and "450" in res.output and "resets at" in res.output
