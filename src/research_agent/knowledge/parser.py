"""Parse markdown / pipe tables in knowledge files into fields and operators."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

FIELD_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_PAREN_ID_RE = re.compile(r"\(([a-z][a-z0-9_]*)\)")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
# "**3.1 Price-Volume (pv_base) — 100% coverage**" or "**1. Session Constants**"
_BOLD_NUM_HEADING_RE = re.compile(r"^\*\*\s*(\d+(?:\.\d+)*)\.?\s+(.*?)\*\*\s*$")
_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")
_SIGNATURE_RE = re.compile(r"^([a-z_][a-z0-9_]*)\s*\((.*)\)")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_BARE_DATASET_RE = re.compile(r"^([A-Za-z]+\d+)\b")


@dataclass
class FieldRecord:
    id: str
    description: str | None = None
    coverage: float | None = None  # fraction, 0..1
    priority: bool = False
    dataset: str | None = None

    def merge(self, other: FieldRecord) -> FieldRecord:
        """Richest record wins: non-null values fill gaps, priority is OR-ed."""
        merged = replace(self)
        for name in ("description", "coverage", "dataset"):
            mine = getattr(merged, name)
            theirs = getattr(other, name)
            if mine in (None, "") and theirs not in (None, ""):
                setattr(merged, name, theirs)
        if (
            other.description
            and merged.description
            and len(other.description) > len(merged.description)
        ):
            merged.description = other.description
        merged.priority = self.priority or other.priority
        return merged


@dataclass
class ParsedOperator:
    name: str
    arity: int
    description: str = ""


@dataclass
class ParseResult:
    fields: dict[str, FieldRecord] = field(default_factory=dict)
    operators: dict[str, ParsedOperator] = field(default_factory=dict)
    forbidden: dict[str, str] = field(default_factory=dict)

    def add_field(self, rec: FieldRecord) -> None:
        existing = self.fields.get(rec.id)
        self.fields[rec.id] = existing.merge(rec) if existing else rec

    def update(self, other: ParseResult) -> None:
        for rec in other.fields.values():
            self.add_field(rec)
        for name, op in other.operators.items():
            self.operators.setdefault(name, op)
        for name, repl in other.forbidden.items():
            self.forbidden.setdefault(name, repl)


def _clean(cell: str) -> str:
    return cell.replace("**", "").strip()


def _split_row(line: str) -> list[str]:
    inner = line.strip()
    inner = inner.removeprefix("|")
    inner = inner.removesuffix("|")
    return [_clean(c) for c in inner.split("|")]


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(_SEPARATOR_CELL_RE.match(c.replace(" ", "")) for c in cells if c)


def parse_coverage(text: str | None) -> float | None:
    if not text:
        return None
    m = _NUMBER_RE.search(text)
    if not m:
        return None
    value = float(m.group().replace(",", ""))
    if "%" in text or value > 1:
        value /= 100.0
    return round(value, 4)


def parse_signature(text: str) -> tuple[str, int] | None:
    """'ts_rank(x, d)' -> ('ts_rank', 2)."""
    m = _SIGNATURE_RE.match(text.strip())
    if not m:
        return None
    args = [a for a in m.group(2).split(",") if a.strip()]
    return m.group(1), len(args)


def _dataset_from_heading(text: str, top_level: bool, current: str | None) -> str | None:
    m = _PAREN_ID_RE.search(text)
    if m:
        return m.group(1)
    if top_level:
        bare = _BARE_DATASET_RE.match(text)
        return bare.group(1).lower() if bare else None
    return current


def parse_text(text: str) -> ParseResult:
    result = ParseResult()
    dataset: str | None = None
    header: list[str] | None = None
    table_kind: str | None = None  # "fields" | "operators" | "forbidden" | "other"
    pending_header: list[str] | None = None

    for raw in text.splitlines():
        line = raw.strip()

        md = _MD_HEADING_RE.match(line)
        bold = _BOLD_NUM_HEADING_RE.match(line) if not md else None
        if md or bold:
            header = pending_header = table_kind = None
            if md:
                level = len(md.group(1))
                dataset = _dataset_from_heading(md.group(2), level <= 2, dataset)
            else:
                number, title = bold.group(1), bold.group(2)
                top = number.count(".") <= 1  # "3" / "3.1" start a dataset section
                dataset = _dataset_from_heading(title, top, dataset)
            continue

        if not line.startswith("|"):
            # any non-table line (blank or text) ends the current table
            header = pending_header = table_kind = None
            continue

        cells = _split_row(line)
        if header is None:
            if pending_header is None:
                pending_header = cells
                continue
            if _is_separator(cells):
                header = [c.lower() for c in pending_header]
                first = header[0] if header else ""
                if first.startswith("operator"):
                    table_kind = "operators"
                elif first.startswith("forbidden"):
                    table_kind = "forbidden"
                else:
                    table_kind = "fields"
                continue
            # table without separator: treat the pending row as header anyway
            header = [c.lower() for c in pending_header]
            table_kind = "fields"
        if _is_separator(cells) or not cells:
            continue

        if table_kind == "operators":
            sig = parse_signature(cells[0])
            if sig:
                desc = cells[1] if len(cells) > 1 else ""
                result.operators.setdefault(sig[0], ParsedOperator(sig[0], sig[1], desc))
        elif table_kind == "forbidden":
            sig = parse_signature(cells[0])
            name = sig[0] if sig else cells[0].strip()
            if FIELD_ID_RE.match(name):
                result.forbidden[name] = cells[1] if len(cells) > 1 else ""
        elif table_kind == "fields":
            rec = _field_from_row(cells, header, dataset)
            if rec:
                result.add_field(rec)
    return result


def _column(header: list[str], cells: list[str], *names: str) -> str | None:
    for i, h in enumerate(header):
        if any(n in h for n in names) and i < len(cells):
            return cells[i]
    return None


def _field_from_row(cells: list[str], header: list[str], dataset: str | None) -> FieldRecord | None:
    first = cells[0]
    priority = "[PRIORITY]" in first.upper()
    field_id = re.sub(r"\[priority\]", "", first, flags=re.IGNORECASE).strip()
    if not FIELD_ID_RE.match(field_id):
        return None
    description = _column(header, cells, "description")
    if description is None and len(cells) > 1:
        description = cells[1]
    if description and "[PRIORITY]" in description.upper():
        priority = True
    own = (_column(header, cells, "dataset") or "").lower()  # tables of mixed fields say it
    return FieldRecord(
        id=field_id,
        description=description or None,
        coverage=parse_coverage(_column(header, cells, "coverage")),
        priority=priority,
        dataset=own if FIELD_ID_RE.match(own) else dataset,
    )


def parse_file(path: Path) -> ParseResult:
    return parse_text(path.read_text(encoding="utf-8", errors="replace"))


def parse_directory(folder: Path) -> ParseResult:
    result = ParseResult()
    if not folder.is_dir():
        return result
    for path in sorted([*folder.glob("*.md"), *folder.glob("*.txt")]):
        result.update(parse_file(path))
    return result
