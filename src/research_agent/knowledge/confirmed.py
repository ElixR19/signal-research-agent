"""Which fields are known to exist on BRAIN: those in alphas of the log that have a result, and
those the user saw on the Data page, kept in ``confirmed_fields.json`` next to the notes:

    {"some_field": {"dataset": "xyz1", "description": "in your own words"},
     "a_grouping": {"type": "group"},      # only to neutralize within, never a signal
     "a_postcode": {"offer": false},       # exists, but is never offered for ideas
     "a_tone": {"dataset": "xyz1", "description": "...", "coverage": 0.9, "prefer": true}}

``coverage`` and ``prefer`` (over others that measure the same) are optional; with a coverage the
entry takes the place of what the notes say about the field.

The notes list more fields than an account can use, so a field in the notes is only a promise.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from lark.exceptions import LarkError

from research_agent.knowledge.kb import KnowledgeBase
from research_agent.knowledge.parser import FieldRecord
from research_agent.lint.grammar import Call, Node, Var, children, parse
from research_agent.lint.inliner import resolve
from research_agent.store import Store

SEEN_FILE = "confirmed_fields.json"


def _walk(node: Node, found: dict[str, bool], vector: bool = False) -> None:
    if isinstance(node, Var):
        found[node.name] = found.get(node.name, False) or vector
        return
    in_vec = isinstance(node, Call) and node.name.startswith("vec_")
    for c in node.args if isinstance(node, Call) else children(node):
        _walk(c, found, in_vec)


def fields_that_worked(store: Store, kb: KnowledgeBase) -> dict[str, bool]:
    """{field: True when it was used as a vector} from every alpha with a result."""
    tested = {r.alpha_id for r in store.results()}
    found: dict[str, bool] = {}
    for alpha in store.alphas():
        if alpha.id in tested:
            try:
                node, _ = resolve(parse(alpha.code_inline))
            except (LarkError, ValueError):  # old rows may not parse: skip them
                continue
            if node is not None:
                _walk(node, found)
    return {f: v for f, v in found.items() if f not in kb.groups and f not in kb.operators}


def fields_seen(folder: Path | None) -> dict[str, dict]:
    """confirmed_fields.json, {} when it is missing or unreadable."""
    try:
        data = json.loads((folder / SEEN_FILE).read_text(encoding="utf-8")) if folder else {}
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(f): v if isinstance(v, dict) else {} for f, v in data.items()}


def _share(coverage: float | None) -> float | None:
    """96 and 0.96 both mean 96%."""
    if not isinstance(coverage, int | float):
        return None
    return coverage / 100 if coverage > 1 else float(coverage)


def add_confirmed(kb: KnowledgeBase, store: Store) -> KnowledgeBase:
    """Tell the knowledge base what worked. A field the notes miss is added when the first part
    of its name says which dataset it is from; its own name is then all that is known of it."""
    worked = fields_that_worked(store, kb)
    seen = fields_seen(kb.knowledge_dir)
    kb.confirmed = {*worked, *seen}
    kb.group_fields = {f for f, about in seen.items() if about.get("type") == "group"}
    kb.groups |= kb.group_fields
    kb.withheld = kb.group_fields | {f for f, about in seen.items() if about.get("offer") is False}
    for name, about in seen.items():
        if about.get("dataset") and (name not in kb.fields or "coverage" in about):
            kb.fields[name] = FieldRecord(
                name,
                description=about.get("description"),
                coverage=_share(about.get("coverage")),
                priority=bool(about.get("prefer")),
                dataset=about["dataset"],
            )
    for name, vector in worked.items():
        if name in kb.fields:
            continue
        start = name.split("_")[0] + "_"
        near = Counter(r.dataset for f, r in kb.fields.items() if f.startswith(start) and r.dataset)
        if len(near) == 1:
            words = name.replace("_", " ") + (" (vector)" if vector else "")
            kb.fields[name] = FieldRecord(name, description=words, dataset=next(iter(near)))
    return kb
