"""An invented market, a fake BRAIN that tests alphas on it, and a fake Gemini with ideas for it.

Every field, expression and number here is made up. Nothing in this file opens a connection:
FakeBrain answers the ordinary BRAIN client through httpx.MockTransport, so the demo and the
tests run the same code as the real thing, with the same limits.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

import httpx

from research_agent.blends import components
from research_agent.brain.client import API_URL
from research_agent.fixer import signal_of
from research_agent.lint.inliner import to_source
from research_agent.llm import LLMResponse

DAYS = [
    d.isoformat()
    for i in range(5 * 365)
    if (d := date(2019, 1, 1) + timedelta(days=i)).weekday() < 5
]
YEAR = 252
GAP_FROM, GAP_TO = 0.0, 0.45
RETURNS = 0.065  # a year, per point of Sharpe
STRENGTH = 0.9  # of every signal; higher makes the demo easier


@dataclass(frozen=True)
class Data:
    """One invented field, and how good a signal it hides (never shown to the assistant)."""

    name: str
    dataset: str
    about: str
    coverage: int
    sharpe: float  # of buying high values
    turnover: float
    liquid: float  # share of the Sharpe left on the most liquid stocks
    family: str
    form: str  # the signal; {} is the field
    why: str
    buys: str
    shorts: str


FIELDS = (
    Data(
        "demo_order_backlog", "fundamental_demo", "Growth in unfilled customer orders", 88,
        1.02, 0.09, 0.8, "quality", "ts_mean({}, 60)",
        "A growing order book points to sales that analysts have not counted yet.",
        "growing orders", "shrinking orders",
    ),
    Data(
        "demo_repeat_buyers", "fundamental_demo", "Share of repeat customers, change in a year", 71,
        1.21, 0.08, 0.7, "quality", "ts_delta({}, 250)",
        "Customers who come back make future sales steadier than the market expects.",
        "more repeat customers", "fewer repeat customers",
    ),
    Data(
        "demo_warehouse_days", "fundamental_demo", "Days that goods wait in the warehouse, growth", 83,
        -0.93, 0.07, 0.8, "quality", "-ts_delta({}, 120)",
        "Goods that wait longer are often sold at a discount later.",
        "goods that sell faster", "goods that wait longer",
    ),
    Data(
        "demo_supplier_delay", "fundamental_demo", "Late deliveries by suppliers, ratio", 64,
        -0.35, 0.12, 0.6, "quality", "-ts_mean({}, 60)",
        "Late suppliers raise costs before they show up in the accounts.",
        "few late deliveries", "many late deliveries",
    ),
    Data(
        "demo_forecast_lift", "analyst_demo", "Revisions of sales forecasts, last month", 90,
        1.24, 0.24, 0.9, "momentum", "ts_mean({}, 20)",
        "Analysts change their forecasts in small steps, so one rise is followed by others.",
        "rising forecasts", "falling forecasts",
    ),
    Data(
        "demo_forecast_spread", "analyst_demo", "Std dev of the sales estimates", 85,
        -1.02, 0.11, 0.7, "momentum", "-ts_mean({}, 60)",
        "When analysts disagree, the optimists set the price and are often let down.",
        "agreement", "disagreement",
    ),
    Data(
        "demo_target_gap", "analyst_demo", "Analyst rating, average", 92,
        0.21, 0.10, 0.5, "momentum", "ts_mean({}, 60)",
        "Well-rated companies attract more buyers.",
        "well rated", "badly rated",
    ),
    Data(
        "demo_forecast_count", "analyst_demo", "Number of analysts who follow the company", 95,
        0.12, 0.05, 0.6, "momentum", "ts_delta({}, 120)",
        "New analysts bring new buyers to a stock.",
        "more analysts", "fewer analysts",
    ),
    Data(
        "demo_headline_tone", "news_demo", "Sentiment of headlines about the company", 78,
        1.17, 0.38, 0.9, "sentiment", "ts_mean({}, 20)",
        "Readers react slowly to a steady run of good news.",
        "a friendly tone", "a harsh tone",
    ),
    Data(
        "demo_headline_count", "news_demo", "Mentions of the company in the news", 81,
        -0.44, 0.45, 0.6, "sentiment", "-ts_mean({}, 20)",
        "Stocks in every headline tend to be overpriced for a while.",
        "quiet stocks", "stocks in every headline",
    ),
    Data(
        "demo_interview_tone", "news_demo", "Sentiment of interviews with managers", 76,
        0.98, 0.31, 0.5, "sentiment", "ts_mean({}, 40)",
        "Managers sound more confident when business is good.",
        "confident managers", "cautious managers",
    ),
    Data(
        "demo_review_score", "socialmedia_demo", "Sentiment of product reviews", 60,
        0.91, 0.19, 0.8, "sentiment", "ts_delta({}, 60)",
        "Better product reviews come before better sales.",
        "improving reviews", "worsening reviews",
    ),
    Data(
        "demo_review_count", "socialmedia_demo", "Message count about the products", 60,
        0.18, 0.41, 0.5, "sentiment", "ts_mean({}, 20)",
        "Products that people talk about sell better.",
        "products people talk about", "products nobody mentions",
    ),
    Data(
        "demo_staff_mood", "socialmedia_demo", "Sentiment of employee reviews", 52,
        0.96, 0.13, 0.7, "quality", "ts_mean({}, 60)",
        "Happy staff stay longer, and that shows in the results a year later.",
        "content staff", "unhappy staff",
    ),
    Data(
        "demo_option_fear", "option_demo", "Implied volatility of puts less calls", 74,
        -1.08, 0.33, 0.9, "sentiment", "-ts_mean({}, 20)",
        "Costly protection means that informed traders expect trouble.",
        "cheap protection", "costly protection",
    ),
    Data(
        "demo_option_slope", "option_demo", "Implied volatility, short against long dated", 73,
        -1.05, 0.36, 0.8, "sentiment", "-ts_mean({}, 20)",
        "Short-dated options are dear when bad news is close.",
        "calm in the near term", "worry in the near term",
    ),
    Data(
        "demo_put_ratio", "option_demo", "Put-to-call ratio of traded options", 76,
        0.09, 0.52, 0.5, "sentiment", "-ts_mean({}, 20)",
        "Heavy buying of puts shows fear.",
        "few puts", "many puts",
    ),
    Data(
        "demo_option_calm", "option_demo", "Implied volatility, change in a month", 75,
        -0.71, 0.29, 0.8, "sentiment", "-ts_mean({}, 20)",
        "Falling option prices show that traders see less trouble ahead.",
        "falling volatility", "rising volatility",
    ),
    Data(
        "demo_lending_fee", "shortinterest_demo", "Fee to borrow the share for short selling", 87,
        -1.15, 0.12, 0.6, "liquidity", "-ts_mean({}, 60)",
        "A high fee means that many investors want to bet against the company.",
        "shares that are cheap to borrow", "shares that are costly to borrow",
    ),
    Data(
        "demo_lending_use", "shortinterest_demo", "Share of lendable stock that is on loan", 86,
        -0.71, 0.14, 0.6, "liquidity", "-ts_delta({}, 60)",
        "Short sellers who add to their bets are usually right.",
        "falling demand for loans", "rising demand for loans",
    ),
    Data(
        "demo_partner_return", "pv_links_demo", "Past return of business partners", 69,
        0.89, 0.42, 0.9, "momentum", "ts_mean({}, 20)",
        "News about a customer reaches its suppliers with a delay.",
        "partners that did well", "partners that did badly",
    ),
    Data(
        "demo_partner_count", "pv_links_demo", "Number of business partners", 69,
        0.15, 0.04, 0.6, "quality", "ts_delta({}, 250)",
        "A wider circle of partners makes sales safer.",
        "more partners", "fewer partners",
    ),
    Data(
        "demo_cash_yield", "model_demo", "Free cash flow to price", 91,
        1.12, 0.08, 0.8, "value", "ts_mean({}, 60)",
        "Companies that are cheap for the cash they earn catch up over time.",
        "cheap for their cash flow", "expensive for their cash flow",
    ),
    Data(
        "demo_asset_yield", "model_demo", "Net assets to price", 93,
        0.34, 0.06, 0.6, "value", "ts_mean({}, 60)",
        "Shares below the value of the assets are often cheap for no good reason.",
        "cheap for their assets", "expensive for their assets",
    ),
    Data(
        "demo_sales_yield", "model_demo", "Sales to price", 90,
        1.06, 0.07, 0.8, "value", "ts_mean({}, 60)",
        "Shares that cost little for the sales behind them catch up over time.",
        "cheap for their sales", "expensive for their sales",
    ),
    Data(
        "demo_dividend_yield", "model_demo", "Dividend to price", 82,
        0.48, 0.07, 0.8, "value", "ts_mean({}, 60)",
        "A steady dividend keeps patient buyers in the share.",
        "high dividends", "low dividends",
    ),
)  # fmt: skip
BY_NAME = {f.name: f for f in FIELDS}
GHOST = "demo_store_visits"  # in the notes, but the fake BRAIN does not know it

KNOWLEDGE = "\n".join(
    [
        "# Made-up field list for the demo",
        "",
        "## DATASET 1: Prices (pv_base)",
        "",
        "| Field ID | Description | Coverage | Alpha Count |",
        "|---|---|---|---|",
        "| close | Closing price | 100% | 0 |",
        "| volume | Share volume | 100% | 0 |",
        *(
            line
            for n, dataset in enumerate(dict.fromkeys(f.dataset for f in FIELDS), 2)
            for line in [
                "",
                f"## DATASET {n}: Demo {dataset.removesuffix('_demo')} data ({dataset})",
                "",
                "| Field ID | Description | Coverage | Alpha Count |",
                "|---|---|---|---|",
                *(
                    f"| {f.name} | {f.about} | {f.coverage}% | 0 |"
                    for f in FIELDS
                    if f.dataset == dataset
                ),
                *(
                    [f"| {GHOST} | Growth in visits to the stores | 80% | 0 |"]
                    if dataset == "fundamental_demo"
                    else []
                ),
            ]
        ),
        "",
    ]
)


def expression(name: str, form: str | None = None) -> str:
    f = BY_NAME.get(name)
    core = (form or (f.form if f else "ts_mean({}, 60)")).format(name)
    return f"group_neutralize(rank({core}), subindustry)"


def blend(*parts: tuple[float, str]) -> str:
    """The code of a blend of the usual signals of some fields."""
    mix = " + ".join(f"{w} * rank({BY_NAME[name].form.format(name)})" for w, name in parts)
    return f"group_neutralize(rank({mix}), subindustry)"


# ---- the market ----------------------------------------------------------------------------
def _noise(seed: str) -> list[float]:
    rnd = random.Random(seed)
    return _unit([rnd.gauss(0, 1) for _ in DAYS])


def _unit(z: list[float]) -> list[float]:
    mean = sum(z) / len(z)
    sd = math.sqrt(sum((x - mean) ** 2 for x in z) / (len(z) - 1)) or 1.0
    return [(x - mean) / sd for x in z]


def _sharpe(z: list[float]) -> float:
    mean = sum(z) / len(z)
    sd = math.sqrt(sum((x - mean) ** 2 for x in z) / (len(z) - 1)) or 1.0
    return mean / sd * math.sqrt(YEAR)


def _correlation(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(_unit(a), _unit(b), strict=True)) / (len(a) - 1)


@dataclass
class Tested:
    code: str
    profit: list[float]  # one number a day, spread 1
    turnover: float
    sub: float  # Sharpe on the most liquid stocks


class Market:
    """What an expression would have earned in the invented market. The same code always gives
    the same numbers."""

    def __init__(self) -> None:
        self._known: dict[str, Tested] = {}

    def test(self, code: str) -> Tested:
        if code not in self._known:
            self._known[code] = self._test(code)
        return self._known[code]

    def _test(self, code: str) -> Tested:
        core, _ = signal_of(code)
        parts = components(core) if core is not None else []
        if parts:
            found = [(w, self._single(to_source(p))) for w, p in parts]
            total = _unit([sum(w * f.profit[t] for w, f in found) for t in range(len(DAYS))])
            exact = _sharpe([sum(w * f.profit[t] for w, f in found) for t in range(len(DAYS))])
            # a blend rarely reaches the sum of its parts, and how far it falls short varies
            real = exact - random.Random(f"gap {code}").uniform(GAP_FROM, GAP_TO)
            mixed = _unit([x + 0.15 * e for x, e in zip(total, _noise(code), strict=True)])
            scale = sum(abs(w) for w, _ in found)
            turnover = 0.85 * max(f.turnover for _, f in found)
            sub = real * sum(abs(w) * f.sub / max(_sharpe(f.profit), 0.1) for w, f in found) / scale
            return Tested(code, [x + real / math.sqrt(YEAR) for x in mixed], turnover, sub)
        return self._single(to_source(core) if core is not None else code)

    def _single(self, core: str) -> Tested:
        sign = -1.0 if core.startswith("-") else 1.0
        plain = core.removeprefix("-").removeprefix("(").strip()
        fields = [BY_NAME[n] for n in re.findall(r"[a-z_]+", core) if n in BY_NAME]
        own = _noise(plain.rstrip(")"))
        if not fields:
            sharpe = random.Random(plain).gauss(0, 0.25)
            return Tested(core, [sign * (x + sharpe / math.sqrt(YEAR)) for x in own], 0.5, 0.0)
        f = fields[0]
        usual = f.form.removeprefix("-").format(f.name) == plain
        sharpe = STRENGTH * f.sharpe
        if not usual:
            sharpe *= random.Random(plain).uniform(0.6, 1.05)
        z = _unit([0.92 * a + 0.39 * b for a, b in zip(_noise(f.name), own, strict=True)])
        profit = [sign * (x + sharpe / math.sqrt(YEAR)) for x in z]
        return Tested(core, profit, f.turnover, sign * sharpe * f.liquid)


# ---- the fake BRAIN ------------------------------------------------------------------------
class DemoBrain:
    """Answers like the BRAIN API. It has no address: it only exists inside this program."""

    def __init__(self, market: Market | None = None) -> None:
        self.market = market or Market()
        self.codes: dict[str, str] = {}  # its own alpha id -> code
        self.submitted: list[str] = []  # codes that new alphas are compared with
        self.polls = 0  # "still working" answers before a simulation is done
        self.wait = "5"  # seconds it asks for in those answers
        self.requests: list[str] = []
        self.answers: list[httpx.Response | None] = []  # for the next simulations; None: normal
        self.signed_in = True
        self._waiting: dict[str, int] = {}

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def add(self, code: str) -> str:
        """Its id for this code."""
        for known, c in self.codes.items():
            if c == code:
                return known
        alpha_id = f"Demo{len(self.codes) + 1:03}"
        self.codes[alpha_id] = code
        return alpha_id

    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, path = request.method, request.url.path
        self.requests.append(f"{method} {path}")
        if path == "/authentication" and method == "POST":
            if not self.signed_in:
                return httpx.Response(401, json={"detail": "Incorrect credentials"})
            body = {"user": {"id": "demo"}, "token": {"expiry": 14400.0}}
            cookie = {"Set-Cookie": "t=demo; Domain=api.worldquantbrain.com; Path=/"}
            return httpx.Response(201, headers=cookie, json=body)
        if not self.signed_in:
            return httpx.Response(401, json={"detail": "expired"})
        if path == "/simulations" and method == "POST":
            return self._simulate(json.loads(request.content)["regular"])
        if m := re.fullmatch(r"/simulations/(\w+)", path):
            return self._progress(m[1])
        if (m := re.fullmatch(r"/alphas/(\w+)(/.+)?", path)) and m[1] in self.codes:
            return self._alpha(m[1], m[2] or "")
        return httpx.Response(404, json={"detail": "not found"})

    def _simulate(self, code: str) -> httpx.Response:
        answer = self.answers.pop(0) if self.answers else None
        if answer is not None:
            return answer
        if GHOST in code:
            text = f"Invalid data field {GHOST}"
            return httpx.Response(400, json={"detail": text})
        alpha_id = self.add(code)
        self._waiting[alpha_id] = self.polls
        return httpx.Response(201, headers={"Location": f"{API_URL}/simulations/{alpha_id}"})

    def _progress(self, alpha_id: str) -> httpx.Response:
        left = self._waiting.get(alpha_id, 0)
        if left:
            self._waiting[alpha_id] = left - 1
            done = {"progress": round(1 - left / (self.polls + 1), 2)}
            return httpx.Response(200, headers={"Retry-After": self.wait}, json=done)
        return httpx.Response(200, json={"status": "COMPLETE", "alpha": alpha_id})

    def _alpha(self, alpha_id: str, part: str) -> httpx.Response:
        code = self.codes[alpha_id]
        data = {
            "": lambda: self.alpha(code, alpha_id),
            "/recordsets/yearly-stats": lambda: self.yearly(code),
            "/recordsets/pnl": lambda: self.history(code),
            "/correlations/self": lambda: self.correlations(code),
        }.get(part)
        return httpx.Response(200, json=data()) if data else httpx.Response(404, json={})

    # ---- its answers ---------------------------------------------------------------
    def alpha(self, code: str, alpha_id: str) -> dict:
        t = self.market.test(code)
        sharpe = round(_sharpe(t.profit), 2)
        returns = round(RETURNS * sharpe + 0.004, 4)
        fitness = round(sharpe * math.sqrt(abs(returns) / max(t.turnover, 0.125)), 2)
        need = round(0.75 * math.sqrt(1 / 3) * sharpe, 2)

        def check(name: str, ok: bool, limit: float, value: float) -> dict:
            result = "PASS" if ok else "FAIL"
            return {"name": name, "result": result, "limit": limit, "value": value}

        return {
            "id": alpha_id,
            "is": {
                "sharpe": sharpe,
                "fitness": fitness,
                "turnover": round(t.turnover, 4),
                "returns": returns,
                "drawdown": round(0.12 / max(abs(sharpe), 0.5), 4),
                "margin": round(returns / max(t.turnover, 0.01) / 126, 5),
                "longCount": 1400,
                "shortCount": 1400,
                "checks": [
                    check("LOW_SHARPE", sharpe > 1.25, 1.25, sharpe),
                    check("LOW_FITNESS", fitness > 1, 1.0, fitness),
                    check("LOW_TURNOVER", t.turnover > 0.01, 0.01, t.turnover),
                    check("HIGH_TURNOVER", t.turnover < 0.7, 0.7, t.turnover),
                    {"name": "CONCENTRATED_WEIGHT", "result": "PASS"},
                    check("LOW_SUB_UNIVERSE_SHARPE", t.sub >= need, need, round(t.sub, 2)),
                    {"name": "SELF_CORRELATION", "result": "PENDING"},
                ],
            },
        }

    def yearly(self, code: str) -> dict:
        t = self.market.test(code)
        rows = []
        for year in sorted({d[:4] for d in DAYS}):
            mine = [x for d, x in zip(DAYS, t.profit, strict=True) if d.startswith(year)]
            sharpe = round(_sharpe(mine), 2)
            rows.append([year, round(t.turnover, 4), sharpe, round(0.055 * sharpe, 4)])
        names = ("year", "turnover", "sharpe", "returns")
        return {"schema": {"properties": [{"name": n} for n in names]}, "records": rows}

    def points(self, code: str) -> list[tuple[str, float]]:
        total, out = 0.0, []
        for day, x in zip(DAYS, self.market.test(code).profit, strict=True):
            total += x * 10_000
            out.append((day, round(total, 2)))
        return out

    def history(self, code: str) -> dict:
        columns = {"properties": [{"name": "date"}, {"name": "pnl"}]}
        return {"schema": columns, "records": [list(p) for p in self.points(code)]}

    def correlations(self, code: str) -> dict:
        mine, rows = self.market.test(code).profit, []
        for other in self.submitted:
            if other != code:
                t = self.market.test(other)
                value = round(_correlation(mine, t.profit), 4)
                rows.append([self.add(other), value, round(_sharpe(t.profit), 2)])
        rows.sort(key=lambda r: -r[1])
        names = ("id", "correlation", "sharpe")
        out = {"schema": {"properties": [{"name": n} for n in names]}, "records": rows}
        return {**out, "max": rows[0][1], "min": rows[-1][1]} if rows else out


# ---- the fake Gemini -----------------------------------------------------------------------
def _idea(name: str, form: str | None = None) -> dict:
    f = BY_NAME[name]
    code = expression(name, form)
    return {
        "family": f.family,
        "dataset": f.dataset,
        "fields": [name],
        "expression": code,
        "economic_intuition": f.why,
        "position": f"Buys {f.buys}; shorts {f.shorts}.",
        "main_field": name,
        "high_values": "short" if "rank(-" in code else "buy",
    }


# Gemini is asked for different forms, so not every idea is the usual average or change.
OTHER_FORMS = (
    "ts_zscore({}, 120)",
    "ts_rank({}, 60)",
    "ts_decay_linear({}, 40)",
    "ts_av_diff({}, 60)",
)


def _varied(i: int, f: Data) -> str | None:
    if i % 3 == 0:
        return None  # its usual form
    if f.dataset == "news_demo":  # news comes and goes, so it needs a long average
        return ("-" if f.form.startswith("-") else "") + "ts_mean({}, 60)"
    return ("-" if f.form.startswith("-") else "") + OTHER_FORMS[i % len(OTHER_FORMS)]


def idea_bank() -> list[dict]:
    """Ideas in the order they are given, with some faults that the checks should catch."""
    faulty = [
        {
            **_idea("demo_target_gap"),
            "expression": "group_neutralize(rank(ts_min(demo_target_gap, 20)), subindustry)",
        },
        {
            "family": "quality",
            "expression": expression("demo_secret_sauce"),
            "economic_intuition": "A field that does not exist.",
            "position": "Buys high values; shorts low values.",
        },
        {
            "family": "quality",
            "dataset": "fundamental_demo",
            "fields": [GHOST],
            "expression": expression(GHOST, "ts_delta({}, 60)"),
            "economic_intuition": "Busy stores come before good sales figures.",
            "position": "Buys busier stores; shorts quieter stores.",
            "main_field": GHOST,
            "high_values": "buy",
        },
    ]
    good = [_idea(f.name, _varied(i, f)) for i, f in enumerate(FIELDS)]
    other = [_idea(f.name, "ts_mean({}, 120)") for f in FIELDS if f.sharpe > 0]
    bank = good + other
    for place, idea in zip((3, 8, 13), faulty, strict=True):
        bank.insert(place, idea)
    return bank


class DemoGemini:
    """Gives the next ideas that are not in the log yet. ``known``: expressions already seen."""

    def __init__(
        self, known: Callable[[], set[str]] = set, sleep: Callable[[], None] | None = None
    ):
        self.known = known
        self.sleep = sleep
        self.bank = idea_bank()
        self.calls = 0
        self.fail: Exception | None = None

    def generate_json(self, prompt, *, system=None, model=None, purpose=None) -> LLMResponse:
        self.calls += 1
        if self.sleep:
            self.sleep()
        if self.fail:
            raise self.fail
        seen = self.known()
        slots = re.findall(r"^  \d+\. .*$", prompt or "", re.MULTILINE)
        asked = {f.dataset for f in FIELDS if any(f.dataset in line for line in slots)}
        offered = set(re.findall(r"^  (demo_\w+): ", prompt or "", re.MULTILINE))

        def misses(idea: dict) -> tuple[bool, bool]:
            fields = idea.get("fields", [])
            return not offered.issuperset(fields), idea.get("dataset") not in {*asked, None}

        # those on the fields and the data asked for come first, as a real model would do
        ideas = [i for i in self.bank if i["expression"] not in seen]
        ideas = sorted(ideas, key=misses)[:12]
        name = model or "demo-model"
        return LLMResponse({"ideas": ideas}, "", name, attempts=[f"{name}: ok"])
