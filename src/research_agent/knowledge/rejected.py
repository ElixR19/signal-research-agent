"""Fields BRAIN itself rejected ("Invalid data field ..."), kept in
``<knowledge_dir>/rejected_fields.json`` (under private/, gitignored).

The linter turns a rejected field into error E014 and the generator never offers one, so a
field that failed on the platform is not suggested again.
"""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from research_agent.brain_text import clean_brain_text

FILE_NAME = "rejected_fields.json"

# Phrasings of BRAIN's field errors (seen: "Invalid data field <name>"). Defensive:
# the exact wording is not documented.
_PATTERNS = (
    re.compile(
        r"\binvalid\s+(?:data\s+)?field\s*[:=]?\s*[\"'`]?([A-Za-z][A-Za-z0-9_]*)", re.IGNORECASE
    ),
    re.compile(
        r"\bunknown\s+(?:data\s+)?field\s*[:=]?\s*[\"'`]?([A-Za-z][A-Za-z0-9_]*)", re.IGNORECASE
    ),
    re.compile(
        r"\b(?:data\s+)?field\s+[\"'`]?([A-Za-z][A-Za-z0-9_]*)[\"'`]?\s+"
        r"(?:does\s+not\s+exist|is\s+not\s+(?:available|valid|found)|not\s+found)",
        re.IGNORECASE,
    ),
)


def fields_in_error(message: str | None) -> list[str]:
    """Field ids named in a BRAIN error message (deduplicated, in order)."""
    out: list[str] = []
    for rx in _PATTERNS:
        for m in rx.finditer(message or ""):
            name = m.group(1)
            if name.lower() not in {"field", "data"} and name not in out:
                out.append(name)
    return out


def path_for(knowledge_dir: Path) -> Path:
    return knowledge_dir / FILE_NAME


def load_rejected(knowledge_dir: Path | None) -> dict[str, str]:
    """{field: BRAIN's message}; empty when the file is missing or unreadable."""
    if knowledge_dir is None:
        return {}
    path = path_for(knowledge_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for name, info in data.items():
        msg = info.get("message") if isinstance(info, dict) else info
        out[str(name)] = clean_brain_text(str(msg or "")) or "rejected by BRAIN"
    return out


def add_rejected(knowledge_dir: Path, fields: list[str], message: str) -> list[str]:
    """Record fields as rejected; returns the ones that were new."""
    if not fields:
        return []
    path = path_for(knowledge_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    new = [f for f in fields if f not in data]
    for name in fields:
        data.setdefault(name, {"message": message[:300], "first_seen": stamp})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
    return new
