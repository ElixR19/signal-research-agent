"""KnowledgeBase: fields, operators, forbidden operators and group names."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

from research_agent.knowledge.availability import Unavailable
from research_agent.knowledge.defaults import (
    DEFAULT_FORBIDDEN,
    DEFAULT_GROUPS,
    OperatorSpec,
    default_operators,
)
from research_agent.knowledge.parser import FieldRecord, ParseResult, parse_directory
from research_agent.knowledge.rejected import load_rejected


class KnowledgeBase:
    def __init__(
        self,
        knowledge_dir: Path | None = None,
        unavailable: Unavailable | None = None,
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.fields: dict[str, FieldRecord] = {}
        self.operators: dict[str, OperatorSpec] = default_operators()
        self.forbidden: dict[str, str] = dict(DEFAULT_FORBIDDEN)
        self.groups: set[str] = set(DEFAULT_GROUPS)
        # Fields BRAIN answered "invalid data field" for: {field: message}.
        self.rejected: dict[str, str] = {}
        # Fields of alphas that ran on BRAIN (knowledge/confirmed.py); None when not looked up.
        self.confirmed: set[str] | None = None
        # Group fields of the platform (also in ``groups``), and fields that are no signal.
        self.group_fields: set[str] = set()
        self.withheld: set[str] = set()
        # Coverage that the user's own runs corrected (coverage.py): {field: Learned}.
        self.learned: dict = {}
        # Prefixes and datasets this account cannot use (private/brain.toml).
        self.unavailable = unavailable or Unavailable()

    # ---- construction -------------------------------------------------------------
    @classmethod
    def empty(cls) -> KnowledgeBase:
        return cls(None)

    def load(self) -> KnowledgeBase:
        """Parse every *.md / *.txt file in knowledge_dir (missing folder = empty KB)."""
        if self.knowledge_dir is not None:
            self._apply(parse_directory(self.knowledge_dir))
            self.rejected = load_rejected(self.knowledge_dir)
        return self

    def _apply(self, parsed: ParseResult) -> None:
        for rec in parsed.fields.values():
            existing = self.fields.get(rec.id)
            self.fields[rec.id] = existing.merge(rec) if existing else rec
        for name, op in parsed.operators.items():
            spec = self.operators.get(name)
            if spec is None:
                self.operators[name] = OperatorSpec(
                    name,
                    op.arity,
                    op.arity,
                    lookback=1 if name.startswith("ts_") and op.arity >= 2 else None,
                    approved=True,
                    description=op.description,
                    offered=True,
                )
            else:
                self.operators[name] = replace(
                    spec,
                    approved=True,
                    offered=True,
                    description=spec.description or op.description,
                )
        for name, repl in parsed.forbidden.items():
            self.forbidden.setdefault(name, repl)

    # ---- queries ------------------------------------------------------------------
    @property
    def is_empty(self) -> bool:
        return not self.fields

    def has_field(self, name: str) -> bool:
        return name in self.fields

    def is_rejected(self, name: str) -> bool:
        return name in self.rejected

    def blocked_by(self, name: str) -> str | None:
        """The blocked prefix or dataset (as the notes list it) this field belongs to."""
        if prefix := self.unavailable.prefix_of(name):
            return f"{prefix}..."
        rec = self.fields.get(name)
        dataset = (rec.dataset or "").lower() if rec else ""
        return dataset if dataset in self.unavailable.datasets else None

    def can_offer(self, name: str) -> bool:
        """False for fields the generator and the fixer must not suggest."""
        if self.is_rejected(name) or name in self.withheld:
            return False
        return self.blocked_by(name) is None

    def get_field(self, name: str) -> FieldRecord | None:
        return self.fields.get(name)

    def datasets(self) -> dict[str, int]:
        counts = Counter(rec.dataset or "(unknown)" for rec in self.fields.values())
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
