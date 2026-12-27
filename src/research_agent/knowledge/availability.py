"""Data this BRAIN account cannot use, listed by the user in ``private/brain.toml``:

    [data]
    unavailable_prefixes = ["xyz1_"]   # lint error E015, never sent to BRAIN
    unavailable_datasets = ["xyz1"]    # the same for every field your notes list under it

Access differs per account and can change, so nothing is hardcoded: delete an entry to undo it.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIG_PATH = Path("private") / "brain.toml"


@dataclass(frozen=True)
class Unavailable:
    prefixes: tuple[str, ...] = ()
    datasets: frozenset[str] = frozenset()

    def prefix_of(self, field: str) -> str | None:
        """The blocked prefix this field id starts with, if any."""
        return next((p for p in self.prefixes if field.lower().startswith(p)), None)


def _names(value: Any) -> tuple[str, ...]:
    """Clean lowercase names; blanks are dropped (an empty prefix would block everything)."""
    if not isinstance(value, list):
        return ()
    return tuple(v.strip().lower() for v in value if isinstance(v, str) and v.strip())


def load_unavailable(root: Path) -> Unavailable:
    """The [data] table of root/private/brain.toml; empty when missing or unreadable."""
    try:
        with (root / CONFIG_PATH).open("rb") as fh:
            data = tomllib.load(fh).get("data")
    except (OSError, tomllib.TOMLDecodeError):
        return Unavailable()
    if not isinstance(data, dict):
        return Unavailable()
    return Unavailable(
        _names(data.get("unavailable_prefixes")),
        frozenset(_names(data.get("unavailable_datasets"))),
    )
