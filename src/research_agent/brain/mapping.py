"""Turn BRAIN API responses into the project's :class:`SimResult`.

Shapes follow community clients (``GET /alphas/{id}`` -> ``{"is": {...stats, "checks": [...]}}``);
anything unexpected becomes a warning on the result instead of an exception, so a changed
API degrades into "metric unknown" rather than a crash.

Units: the API reports turnover, returns and drawdown as fractions (0.25 = 25%) and
margin as a fraction of the book (0.002 = 20 bps). SimResult keeps the same
fractions and margin in basis points.
"""

from __future__ import annotations

import re
from typing import Any

from research_agent.results.model import Check, Correlated, SimResult, YearStat

_STATUSES = {"PASS", "FAIL", "WARNING", "PENDING"}

# BRAIN check name -> SimResult field filled from the check's value.
CHECK_FIELDS = {
    "LOW_SUB_UNIVERSE_SHARPE": "sub_universe_sharpe",
    "SELF_CORRELATION": "self_correlation",
    "CONCENTRATED_WEIGHT": "max_weight",
}


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fraction(value: Any) -> float | None:
    """A fraction; values that look like percents (> 1.5) are divided by 100."""
    v = _num(value)
    if v is None:
        return None
    return v / 100 if abs(v) > 1.5 else v


def _check(raw: Any, warnings: list[str]) -> Check | None:
    if not isinstance(raw, dict) or not raw.get("name"):
        warnings.append(f"unreadable check from BRAIN: {str(raw)[:80]}")
        return None
    result = str(raw.get("result") or "").upper()
    if result not in _STATUSES:
        result = "WARNING" if result in {"ERROR", "WARN"} else "PENDING"
    return Check(
        name=str(raw["name"]),
        result=result,
        value=_num(raw.get("value")),
        limit=_num(raw.get("limit")),
    )


def records(data: Any) -> list[dict]:
    """A BRAIN table ({"schema": {"properties": [{"name": ...}]}, "records": [[...]]})
    as a list of dicts. Returns [] for anything else."""
    if not isinstance(data, dict):
        return []
    schema = data.get("schema")
    props = schema.get("properties") if isinstance(schema, dict) else None
    rows = data.get("records")
    if not isinstance(props, list) or not isinstance(rows, list):
        return []
    names = [p.get("name") if isinstance(p, dict) else None for p in props]
    out = []
    for row in rows:
        if isinstance(row, list):
            out.append({n: v for n, v in zip(names, row, strict=False) if n})
        elif isinstance(row, dict):
            out.append(row)
    return out


def yearly_from(data: Any) -> list[YearStat]:
    out = []
    for rec in records(data):
        year = rec.get("year")
        try:
            year = int(str(year)[:4])
        except (TypeError, ValueError):
            continue
        out.append(
            YearStat(
                year=year,
                sharpe=_num(rec.get("sharpe")),
                turnover=_fraction(rec.get("turnover")),
                fitness=_num(rec.get("fitness")),
                returns=_fraction(rec.get("returns")),
            )
        )
    return sorted(out, key=lambda y: y.year)


def self_correlation_from(data: Any) -> tuple[float | None, float | None]:
    """(highest self-correlation, Sharpe of that correlated alpha) from /correlations/self."""
    if not isinstance(data, dict):
        return None, None
    rows = [r for r in records(data) if _num(r.get("correlation")) is not None]
    best = max(rows, key=lambda r: _num(r["correlation"]), default=None)
    top = _num(data.get("max"))
    if top is None and best is not None:
        top = _num(best["correlation"])
    return top, (_num(best.get("sharpe")) if best else None)


def correlated_from(data: Any) -> list[Correlated]:
    """Every alpha listed by /correlations/self, most correlated first."""
    out = []
    for rec in records(data):
        corr = _num(rec.get("correlation"))
        if corr is None:
            continue
        text = {k: str(rec[k]) if rec.get(k) not in (None, "") else None for k in ("id", "name")}
        out.append(
            Correlated(
                **text,
                correlation=corr,
                sharpe=_num(rec.get("sharpe")),
                fitness=_num(rec.get("fitness")),
                returns=_fraction(rec.get("returns")),
                turnover=_fraction(rec.get("turnover")),
            )
        )
    return sorted(out, key=lambda c: -c.correlation)


def result_from_alpha(
    alpha: dict,
    *,
    yearly: Any = None,
    correlations: Any = None,
) -> SimResult:
    """SimResult from GET /alphas/{id} (+ optional yearly-stats and correlations/self)."""
    warnings: list[str] = []
    stats = alpha.get("is") if isinstance(alpha, dict) else None
    if not isinstance(stats, dict):
        stats = {}
        warnings.append("BRAIN response has no 'is' (in-sample) block; metrics unknown")

    margin = _num(stats.get("margin"))
    values: dict[str, float | None] = {
        "sharpe": _num(stats.get("sharpe")),
        "fitness": _num(stats.get("fitness")),
        "turnover": _fraction(stats.get("turnover")),
        "returns": _fraction(stats.get("returns")),
        "drawdown": _fraction(stats.get("drawdown")),
        # fraction of book -> basis points
        "margin": None if margin is None else round(margin * 10_000, 4),
    }
    missing = [k for k in ("sharpe", "fitness", "turnover") if values[k] is None]
    if stats and missing:
        warnings.append(f"BRAIN response is missing {', '.join(missing)}")

    checks = []
    raw_checks = stats.get("checks", [])
    if not isinstance(raw_checks, list):
        warnings.append("BRAIN 'checks' is not a list; tests unknown")
        raw_checks = []
    for raw in raw_checks:
        check = _check(raw, warnings)
        if check is None:
            continue
        checks.append(check)
        field = CHECK_FIELDS.get(check.name.upper())
        if field and check.value is not None and values.get(field) is None:
            values[field] = _fraction(check.value) if field == "max_weight" else check.value
        if check.result == "FAIL" and field is None and not _known_metric_check(check.name):
            warnings.append(f"BRAIN test {check.name} failed")

    corr, corr_sharpe = self_correlation_from(correlations)
    if corr is not None:
        values["self_correlation"] = corr
        values["correlated_sharpe"] = corr_sharpe

    long_count = _num(stats.get("longCount"))
    short_count = _num(stats.get("shortCount"))
    if long_count is not None and short_count is not None:
        if short_count == 0 and long_count > 0:
            warnings.append("Short Count is 0: BRAIN ran this long-only (market beta)")
        elif long_count == 0 and short_count > 0:
            warnings.append("Long Count is 0: BRAIN ran this short-only")

    return SimResult(
        **{k: v for k, v in values.items() if v is not None},
        yearly=yearly_from(yearly),
        correlated=correlated_from(correlations),
        checks=checks,
        warnings=warnings,
    )


_METRIC_CHECK = re.compile(r"^(LOW|HIGH)_(SHARPE|FITNESS|TURNOVER)$")


def _known_metric_check(name: str) -> bool:
    """Checks the evaluator grades itself from the metrics (no extra warning needed)."""
    return bool(_METRIC_CHECK.match(name.upper()))
