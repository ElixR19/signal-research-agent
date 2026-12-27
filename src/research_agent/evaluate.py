"""Check a simulation result against BRAIN's pre-submission tests.

``Hurdles`` lives in :mod:`research_agent.hurdles` and is re-exported here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from statistics import mean
from typing import Literal

from research_agent.hurdles import Hurdles
from research_agent.results.model import SimResult

# "check": over the limit, but an exception may apply that only BRAIN can confirm
Status = Literal["pass", "fail", "unknown", "check"]
# CHECK: nothing failed, but BRAIN's submission check has to decide
Grade = Literal["PASS", "CHECK", "NEAR_MISS", "FAIL", "INCOMPLETE"]

NEAR_MISS_TOLERANCE = 0.25  # within 25% of the threshold
OPTIONAL_HURDLES = frozenset({"self_correlation", "max_weight"})
WEIGHT_CHECK = "CONCENTRATED_WEIGHT"  # BRAIN's name for the max-weight test
CORRELATION_CHECK = "SELF_CORRELATION"
BRAIN_TESTS = {
    "sharpe": "LOW_SHARPE",
    "fitness": "LOW_FITNESS",
    "sub_universe_sharpe": "LOW_SUB_UNIVERSE_SHARPE",
}
ROUNDING = 0.005 + 1e-9
HARD_LIMITS = ("turnover_max", "self_correlation")  # fixed first by the fixer

__all__ = ["Evaluation", "HurdleResult", "Hurdles", "Stability", "evaluate", "stability"]


@dataclass(frozen=True)
class HurdleResult:
    name: str  # e.g. "sharpe", "turnover_max"
    metric: str  # SimResult field
    op: Literal[">", ">=", "<"]
    threshold: float | None
    value: float | None
    status: Status

    @property
    def margin(self) -> float | None:
        """Positive = room to spare, negative = shortfall (in metric units)."""
        if self.value is None or self.threshold is None:
            return None
        return self.value - self.threshold if self.op != "<" else self.threshold - self.value

    @property
    def relative_miss(self) -> float:
        """Shortfall as a fraction of the threshold (0 when passing). A failure without a
        number has an unknown size, so it never counts as a near miss."""
        if self.status != "fail":
            return 0.0
        if self.margin is None:
            return float("inf")
        return abs(self.margin) / abs(self.threshold) if self.threshold else float("inf")


@dataclass
class Stability:
    years: int = 0
    positive_share: float | None = None
    decay: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class Evaluation:
    hurdles: list[HurdleResult]
    grade: Grade
    stability: Stability
    notes: list[str] = field(default_factory=list)

    def failed(self) -> list[HurdleResult]:
        return [h for h in self.hurdles if h.status == "fail"]

    def by_name(self, name: str) -> HurdleResult:
        return next(h for h in self.hurdles if h.name == name)


def _hurdle(name: str, metric: str, op: str, threshold: float | None, value: float | None):
    if value is None or threshold is None:
        status: Status = "unknown"
    elif op == ">":
        status = "pass" if value > threshold else "fail"
    elif op == ">=":
        status = "pass" if value >= threshold else "fail"
    else:
        status = "pass" if value < threshold else "fail"
    return HurdleResult(name, metric, op, threshold, value, status)


def _self_correlation(result: SimResult, h: Hurdles, notes: list[str]) -> HurdleResult:
    """Under the limit passes. Over it, BRAIN lets an alpha through when its Sharpe beats EVERY
    alpha it is too close to by a set ratio. The list we get may be incomplete, so that is
    never called a pass here: only BRAIN's own test, or the user's report of it, settles it."""
    limit, ratio = h.self_correlation_max, h.self_corr_sharpe_ratio
    row = _hurdle("self_correlation", "self_correlation", "<", limit, result.self_correlation)

    def settled(status: Status) -> HurdleResult:
        return HurdleResult(row.name, row.metric, row.op, row.threshold, row.value, status)

    verdict = result.verdict
    if verdict and verdict.outcome == "passed":
        return settled("pass")
    if verdict and verdict.test == row.name:
        return settled("fail")  # the reason is noted by evaluate()
    brain = next((c.result for c in result.checks if c.name.upper() == CORRELATION_CHECK), None)
    if brain == "FAIL":
        notes.append("BRAIN's own self-correlation test failed")
        return settled("fail")
    if brain == "PASS" or row.status == "unknown":
        return row if brain != "PASS" else settled("pass")
    if row.status == "pass":
        notes.append(
            "BRAIN's final self-correlation check is still pending: run it before submitting"
        )
        return row

    over = [c for c in result.correlated if c.correlation >= limit]
    sharpes = [c.sharpe for c in over if c.sharpe is not None]
    if not sharpes and result.correlated_sharpe is not None:
        sharpes = [result.correlated_sharpe]
    if result.sharpe is None or not sharpes:
        return row
    needed = ratio * max(sharpes)
    if result.sharpe < needed:
        notes.append(
            f"self-correlation exception needs Sharpe >= {needed:.2f} ({ratio:g} x "
            f"{max(sharpes):.2f}, the best Sharpe among the alphas it is too close to)"
        )
        return row
    why = f"self-correlation {row.value:.2f} is over {limit:g}. "
    listed_top = max((c.correlation for c in result.correlated), default=0.0)
    if not over:
        why += (
            f"Sharpe {result.sharpe:.2f} is high enough against the closest alpha "
            f"({max(sharpes):.2f}), but others over the limit may not be known"
        )
    elif len(sharpes) < len(over):
        why += "The Sharpe of some alphas it is too close to is missing"
    elif len(over) == len(result.correlated) or listed_top < row.value - 0.005:
        why += (
            f"Sharpe {result.sharpe:.2f} is high enough against the {len(over)} listed, but "
            "BRAIN's list may be cut short"
        )
    else:
        why += (
            f"Sharpe {result.sharpe:.2f} is high enough against all {len(over)} alphas over the "
            "limit, so the exception should apply"
        )
    notes.append(f"{why}: only BRAIN's submission check can confirm it")
    return settled("check")


def _settle_a_tie(row: HurdleResult, result: SimResult) -> HurdleResult:
    """BRAIN shows two decimals but tests the exact number. When the shown value sits on the
    limit, BRAIN's own PASS or FAIL decides."""
    test = BRAIN_TESTS.get(row.name)
    if test is None or row.value is None or row.threshold is None:
        return row
    said = next((c.result for c in result.checks if c.name.upper() == test), None)
    if said not in ("PASS", "FAIL") or abs(row.value - row.threshold) > ROUNDING:
        return row
    return replace(row, status=said.lower())


def _max_weight(result: SimResult, h: Hurdles, notes: list[str]) -> HurdleResult:
    """From the weight when known; otherwise from BRAIN's own test, which gives only
    PASS / FAIL and no number."""
    row = _hurdle("max_weight", "max_weight", "<", h.max_weight_max, result.max_weight)
    if row.status != "unknown":
        return row
    check = next((c for c in result.checks if c.name.upper() == WEIGHT_CHECK), None)
    if check is None or check.result not in {"PASS", "FAIL"}:
        notes.append("max weight unknown: check the weight test on the platform")
        return row
    status: Status = "pass" if check.result == "PASS" else "fail"
    if status == "fail":
        notes.append("BRAIN's weight test failed (it gives no number)")
    return HurdleResult(row.name, row.metric, row.op, row.threshold, None, status)


def stability(result: SimResult) -> Stability:
    years = sorted((y for y in result.yearly if y.sharpe is not None), key=lambda y: y.year)
    st = Stability(years=len(years))
    if not years:
        return st
    st.positive_share = round(sum(1 for y in years if y.sharpe > 0) / len(years), 3)
    if st.positive_share < 0.7:
        st.notes.append(f"only {st.positive_share:.0%} of years have positive Sharpe")
    if len(years) >= 4:
        early = mean(y.sharpe for y in years[:-2])
        late = mean(y.sharpe for y in years[-2:])
        if early > 0 and late < 0.5 * early:
            st.decay = True
            st.notes.append(
                f"signal decay: last 2 years mean Sharpe {late:.2f} vs {early:.2f} before"
            )
    return st


def evaluate(result: SimResult, hurdles: Hurdles | None = None) -> Evaluation:
    h = hurdles or Hurdles()
    notes: list[str] = []
    rows = [
        _hurdle("sharpe", "sharpe", ">", h.sharpe_min, result.sharpe),
        _hurdle("fitness", "fitness", ">", h.fitness_min, result.fitness),
        _hurdle("turnover_min", "turnover", ">", h.turnover_min, result.turnover),
        _hurdle("turnover_max", "turnover", "<", h.turnover_max, result.turnover),
        _hurdle(
            "sub_universe_sharpe",
            "sub_universe_sharpe",
            ">=",
            h.sub_universe_threshold(result.sharpe),
            result.sub_universe_sharpe,
        ),
        _max_weight(result, h, notes),
        _self_correlation(result, h, notes),
    ]
    rows = [_settle_a_tie(r, result) for r in rows]
    failed = [r for r in rows if r.status == "fail"]
    # Self-correlation and max weight are often only known at submission time: a missing
    # value is a note, not INCOMPLETE.
    unknown = [r for r in rows if r.status == "unknown" and r.name not in OPTIONAL_HURDLES]

    verdict = result.verdict
    if verdict:
        said = f": {verdict.reason}" if verdict.reason else ""
        notes.append(f"BRAIN's submission check {verdict.outcome} (recorded by you){said}")
    if verdict and verdict.outcome == "failed" and not failed:
        grade: Grade = "FAIL"  # a test that is not graded here
    elif not failed and not unknown:
        grade = "CHECK" if any(r.status == "check" for r in rows) else "PASS"
    elif (
        failed and len(failed) <= 2 and all(r.relative_miss <= NEAR_MISS_TOLERANCE for r in failed)
    ):
        grade = "NEAR_MISS"
    elif failed:
        grade = "FAIL"
    else:
        grade = "INCOMPLETE"  # nothing failed, but core numbers are missing

    lo, hi = h.turnover_preferred
    if result.turnover is not None and not (lo <= result.turnover <= hi):
        notes.append(f"turnover {result.turnover:.1%} is outside the preferred {lo:.0%}-{hi:.0%}")
    if result.self_correlation is None:
        notes.append("self-correlation unknown: check it on the platform before submitting")
    return Evaluation(rows, grade, stability(result), notes)


# ---- hurdles in words ---------------------------------------------------------------------
HURDLE_LABELS = {
    "sharpe": "Sharpe",
    "fitness": "Fitness",
    "turnover_min": "Turnover (min)",
    "turnover_max": "Turnover (max)",
    "sub_universe_sharpe": "Sub-universe Sharpe",
    "max_weight": "Max weight",
    "self_correlation": "Self-correlation",
}
PERCENT_METRICS = frozenset({"turnover", "max_weight", "returns", "drawdown"})


def fmt_metric(metric: str, value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1%}" if metric in PERCENT_METRICS else f"{value:.2f}"
