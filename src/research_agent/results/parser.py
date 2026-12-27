"""Tolerant parser for results copy-pasted from the BRAIN results page.

Handles: "Label: value" / "Label value" on one line, a label and its value on
consecutive lines, header rows followed by a value row (tab or multi-space separated),
IS summary tables with a Year column, %, bps / permyriad, unicode minus, check sentences
like "Sub-universe Sharpe of 0.45 is below cutoff of 0.61", and JSON.
"""

from __future__ import annotations

import json
import re

from research_agent.results.model import (
    METRIC_FIELDS,
    PERCENT_FIELDS,
    Check,
    SimResult,
    YearStat,
)

NUM = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+"
UNIT = r"%|\u2031|\u2030|bps|bp"
_VALUE_RE = re.compile(rf"^\s*({NUM})\s*({UNIT})?\s*$", re.IGNORECASE)
_PAIR_RE = re.compile(
    rf"([A-Za-z][A-Za-z\- _]{{0,30}}?)\s*[:=]\s*({NUM})\s*({UNIT})?", re.IGNORECASE
)
_LABEL_THEN_VALUE_RE = re.compile(
    rf"^([A-Za-z][A-Za-z\- _]*?)\s+({NUM})\s*({UNIT})?\s*$", re.IGNORECASE
)
_CHECK_RE = re.compile(
    rf"(?:(?P<status>PASS(?:ED)?|FAIL(?:ED)?|WARNING|PENDING)\b[\s:\-]*)?"
    rf"(?P<name>[A-Za-z][A-Za-z \-_]*?)\s+of\s+(?P<val>{NUM})\s*(?P<u1>%)?\s+is\s+"
    rf"(?P<dir>below|above|less than|greater than|lower than|higher than)\s+"
    rf"(?:the\s+)?(?:cutoff|limit|threshold)?\s*(?:of\s+)?(?P<lim>{NUM})\s*(?P<u2>%)?",
    re.IGNORECASE,
)
_CELL_SPLIT_RE = re.compile(r"\t+|\s{2,}|\s*\|\s*")
_YEAR_RE = re.compile(r"^(19|20)\d{2}$")

_LABELS = {
    "sharpe": "sharpe",
    "sharpe ratio": "sharpe",
    "fitness": "fitness",
    "turnover": "turnover",
    "returns": "returns",
    "return": "returns",
    "drawdown": "drawdown",
    "max drawdown": "drawdown",
    "margin": "margin",
    "sub-universe sharpe": "sub_universe_sharpe",
    "sub universe sharpe": "sub_universe_sharpe",
    "subuniverse sharpe": "sub_universe_sharpe",
    "sub-sharpe": "sub_universe_sharpe",
    "sub sharpe": "sub_universe_sharpe",
    "self-correlation": "self_correlation",
    "self correlation": "self_correlation",
    "self corr": "self_correlation",
    "self-corr": "self_correlation",
    "selfcorrelation": "self_correlation",
    "max weight": "max_weight",
    "weight concentration": "max_weight",
    "concentrated weight": "max_weight",
    "max stock weight": "max_weight",
    "correlated sharpe": "correlated_sharpe",
    "correlated alpha sharpe": "correlated_sharpe",
    "year": "year",
}
_HIGHER_IS_BETTER = {"sharpe", "fitness", "sub_universe_sharpe"}
CORE_FIELDS = ("sharpe", "fitness", "turnover", "sub_universe_sharpe")


def normalize_text(text: str) -> str:
    for ch in ("\u2212", "\u2013", "\u2014", "\u2012"):
        text = text.replace(ch, "-")
    return text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")


def field_for_label(label: str) -> str | None:
    key = re.sub(r"[\s_]+", " ", label.strip().lower().rstrip(":")).strip()
    return _LABELS.get(key)


def to_number(raw: str, unit: str | None, field: str) -> float:
    value = float(raw.replace(",", ""))
    unit = (unit or "").lower()
    if field in PERCENT_FIELDS:
        if unit == "%" or abs(value) > 1.5:
            value /= 100.0
    elif field == "margin":
        if unit == "%":
            value *= 100.0  # % -> bps
        elif unit == "\u2030":
            value *= 10.0  # permille -> bps
    elif field == "self_correlation" and unit == "%":
        value /= 100.0
    return round(value, 6)


def _set(values: dict, field: str, raw: str, unit: str | None) -> None:
    if field in METRIC_FIELDS and field not in values:
        values[field] = to_number(raw, unit, field)


def _check_from_match(m: re.Match, values: dict) -> Check:
    name = m.group("name").strip()
    field = field_for_label(name)
    val_field = field or "sharpe"
    val = to_number(m.group("val"), m.group("u1"), val_field)
    lim = to_number(m.group("lim"), m.group("u2"), val_field)
    above = m.group("dir").lower() in {"above", "greater than", "higher than"}
    status = (m.group("status") or "").upper()
    if status.startswith("PASS"):
        result = "PASS"
    elif status.startswith("FAIL"):
        result = "FAIL"
    elif status in {"WARNING", "PENDING"}:
        result = status
    elif field in _HIGHER_IS_BETTER:
        result = "PASS" if above else "FAIL"
    elif field == "turnover":
        is_max_cutoff = lim >= 0.5
        result = ("FAIL" if above else "PASS") if is_max_cutoff else ("PASS" if above else "FAIL")
    elif field in {"self_correlation", "max_weight"}:
        result = "FAIL" if above else "PASS"
    else:
        result = "WARNING"
    if field and field in METRIC_FIELDS and field not in values:
        values[field] = val
    return Check(name=name, result=result, value=val, limit=lim)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in _CELL_SPLIT_RE.split(line.strip()) if c.strip()]


def _parse_json(text: str) -> SimResult | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    values: dict = {}
    for key, value in data.items():
        field = field_for_label(key.replace("_", " ")) or (key if key in METRIC_FIELDS else None)
        if field and field in METRIC_FIELDS and value is not None:
            if isinstance(value, str):
                m = _VALUE_RE.match(normalize_text(value))
                if m:
                    _set(values, field, m.group(1), m.group(2))
            else:
                _set(values, field, str(value), None)
    yearly = [YearStat(**y) for y in data.get("yearly", [])]
    checks = [Check(**c) for c in data.get("checks", [])]
    return SimResult(**values, yearly=yearly, checks=checks)


def parse_results(text: str) -> SimResult:
    text = normalize_text(text or "")
    stripped = text.strip()
    result: SimResult | None = None
    if stripped.startswith("{"):
        result = _parse_json(stripped)
    if result is None:
        result = _parse_text(text)
    missing = [f for f in CORE_FIELDS if getattr(result, f) is None]
    result.warnings.extend(f"missing {f.replace('_', ' ')}" for f in missing)
    if result.self_correlation is None:
        result.warnings.append("self correlation not given (check it on the platform)")
    return result


def _parse_text(text: str) -> SimResult:
    values: dict = {}
    yearly: list[YearStat] = []
    checks: list[Check] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue

        # 1) check sentences
        matches = list(_CHECK_RE.finditer(line))
        if matches:
            checks.extend(_check_from_match(m, values) for m in matches)
            continue

        # 2) header row of known labels (tab / multi-space separated)
        cells = _cells(line)
        known = [field_for_label(c) for c in cells]
        if len(cells) >= 2 and sum(1 for k in known if k) >= 2:
            has_year = "year" in known
            j = i
            while j < len(lines):
                row = _cells(lines[j])
                if not row:
                    if has_year and j > i:
                        break
                    j += 1
                    continue
                if has_year:
                    if not _YEAR_RE.match(row[0]):
                        break
                    stat = {"year": int(row[0])}
                    for col, cell in zip(known[1:], row[1:], strict=False):
                        m = _VALUE_RE.match(cell)
                        if col in {"sharpe", "turnover", "fitness", "returns"} and m:
                            stat[col] = to_number(m.group(1), m.group(2), col)
                    yearly.append(YearStat(**stat))
                    j += 1
                    continue
                parsed_any = False
                for col, cell in zip(known, row, strict=False):
                    m = _VALUE_RE.match(cell)
                    if col and m:
                        _set(values, col, m.group(1), m.group(2))
                        parsed_any = True
                j += 1
                if parsed_any:
                    break
            i = j
            continue

        # 3) "Label: value" pairs (possibly several per line)
        pairs = [(m, field_for_label(m.group(1))) for m in _PAIR_RE.finditer(line)]
        if any(f for _, f in pairs):
            for m, field in pairs:
                if field:
                    _set(values, field, m.group(2), m.group(3))
            continue

        # 4) "Label value" on one line
        m = _LABEL_THEN_VALUE_RE.match(line)
        if m and field_for_label(m.group(1)):
            _set(values, field_for_label(m.group(1)), m.group(2), m.group(3))
            continue

        # 5) label alone, value on the next non-empty line
        field = field_for_label(line)
        if field and field != "year":
            k = i
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k < len(lines):
                vm = _VALUE_RE.match(lines[k])
                if vm:
                    _set(values, field, vm.group(1), vm.group(2))
                    i = k + 1
    return SimResult(**values, yearly=yearly, checks=checks)


def result_from_values(**kwargs: float | None) -> SimResult:
    """Build a result from typed values (CLI flags). Percent fields accept 24 or 0.24."""
    values = {}
    for field, value in kwargs.items():
        if value is not None:
            values[field] = to_number(str(value), None, field)
    result = SimResult(**values)
    missing = [f for f in CORE_FIELDS if getattr(result, f) is None]
    result.warnings.extend(f"missing {f.replace('_', ' ')}" for f in missing)
    return result
