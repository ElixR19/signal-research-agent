"""Simulation result model (as copied from the BRAIN results page, or typed in)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CheckStatus = Literal["PASS", "FAIL", "WARNING", "PENDING"]

# Metrics stored as fractions (25.3% -> 0.253). Margin is kept in basis points.
PERCENT_FIELDS = frozenset({"turnover", "returns", "drawdown", "max_weight"})
METRIC_FIELDS = (
    "sharpe",
    "fitness",
    "turnover",
    "returns",
    "drawdown",
    "margin",
    "sub_universe_sharpe",
    "self_correlation",
    "max_weight",
    "correlated_sharpe",
)


class YearStat(BaseModel):
    year: int
    sharpe: float | None = None
    turnover: float | None = None
    fitness: float | None = None
    returns: float | None = None


class Check(BaseModel):
    name: str
    result: CheckStatus
    value: float | None = None
    limit: float | None = None


class Correlated(BaseModel):
    """An alpha BRAIN compared a new one with; it may not be the user's own."""

    id: str | None = None
    name: str | None = None
    correlation: float
    sharpe: float | None = None
    fitness: float | None = None
    returns: float | None = None
    turnover: float | None = None


class BrainVerdict(BaseModel):
    """What BRAIN's submission check said, typed in by the user."""

    outcome: Literal["passed", "failed"]
    test: str | None = None  # the hurdle that failed ("self_correlation"), or None for another
    reason: str = ""


class SimResult(BaseModel):
    sharpe: float | None = None
    fitness: float | None = None
    turnover: float | None = None
    returns: float | None = None
    drawdown: float | None = None
    margin: float | None = None  # bps
    sub_universe_sharpe: float | None = None
    self_correlation: float | None = None
    max_weight: float | None = None  # largest single-stock weight, fraction
    correlated_sharpe: float | None = None  # Sharpe of the alpha it is most correlated with
    correlated: list[Correlated] = Field(default_factory=list)  # every match BRAIN listed
    verdict: BrainVerdict | None = None  # kept in its own table; Store fills it in on reading
    yearly: list[YearStat] = Field(default_factory=list)
    checks: list[Check] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return all(getattr(self, f) is None for f in METRIC_FIELDS) and not self.yearly
