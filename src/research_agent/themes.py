"""Published idea themes the generator may start from: an editable list in private/.

The seeds are written in our own words from public research. The user can add lines and tick
off the ones that are used up; a theme also counts as tried once a tested alpha uses its fields.
Unticked lines are sent to Gemini, so the file says not to paste anything private into it.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from research_agent.knowledge.kb import KnowledgeBase
from research_agent.store import Store

PATH = Path("private") / "idea_themes.md"
ONLY_EXAMPLES = (
    f"{PATH.as_posix()} only holds the general examples it starts with. Add your own themes there."
)
MAX_THEMES = 80
MAX_TEXT = 400

SEED = """# Idea themes

One idea per line, in your own words: "- [ ] Name: what it says." Put an x in the box when it is
used up. "(fields: a, b)" is optional: the theme then counts as tried once a tested alpha uses
fields starting with each of those names, and it is not offered while none can be used.
"(needs: a, b)" is the same, but it never counts as tried because of a field. "(evidence: strong)",
mixed or thin says how well studies support it; it changes no slots and no hurdles. The names and texts
below are sent to Gemini when it writes ideas (the fields are not), so do not paste text from
BRAIN's documents here.

- [ ] News tone change: a change in how positive the news is says more than the level, because the level is already priced in. (evidence: mixed)
- [ ] Earnings drift: prices keep moving in the direction of an earnings surprise for some weeks. (evidence: strong)
- [ ] Asset growth: companies that expand their balance sheet quickly tend to do worse afterwards. (evidence: mixed)
"""

_EVIDENCE = re.compile(r"\s*\(evidence: (strong|mixed|thin)\)", re.IGNORECASE)
_LINE = re.compile(
    r"^\s*[-*] \[([ xX])\] ([^:\n]{1,80}): (.+?)(?:\s*\((fields|needs): ([^)]*)\))?\s*$"
)


@dataclass
class Theme:
    name: str
    text: str
    fields: list[str] = field(default_factory=list)  # name prefixes
    needs: list[str] = field(default_factory=list)  # the same, but they never mark it as tried
    ticked: bool = False
    tried: bool = False
    missing: bool = False  # none of the fields it needs can be used
    closed: bool = False  # its kinds of data had 3 dead ideas in a row (close_themes)
    single: bool = False  # gets one test with the user's own expression (hurdles.one_tests)
    evidence: str = ""  # strong, mixed or thin: only for information
    alphas: list[int] = field(default_factory=list)  # ideas that started from it

    @property
    def is_open(self) -> bool:
        return not (self.tried or self.missing or self.closed or self.single)


def parse_themes(text: str) -> list[Theme]:
    out = []
    for line in text.splitlines():
        label = _EVIDENCE.search(line)
        if m := _LINE.match(_EVIDENCE.sub("", line)):
            names = [f.strip() for f in (m[5] or "").split(",") if f.strip()]
            theme = Theme(m[2].strip(), m[3].strip()[:MAX_TEXT], ticked=m[1] != " ")
            setattr(theme, m[4] or "fields", names)
            theme.evidence = label[1].lower() if label else ""
            out.append(theme)
    return out[:MAX_THEMES]


def only_examples(root: Path) -> bool:
    """Whether the user has not written any theme yet."""
    try:
        return (root / PATH).read_text(encoding="utf-8").strip() == SEED.strip()
    except OSError:
        return True


def close_themes(
    themes: Sequence[Theme], kb: KnowledgeBase, closed: Collection[str], fields: Collection[str]
) -> None:
    """Mark the themes whose data is all in ``closed`` datasets. ``fields``: those of closed
    datasets that may be used all the same. One of them is enough for a theme: the others are what
    it is divided by or compared with."""
    may = {f for f, r in kb.fields.items() if r.dataset not in closed and kb.can_offer(f)}
    may |= set(fields)
    for t in themes:
        names = t.fields + t.needs
        t.closed = bool(names) and not any(f.startswith(p) for p in names for f in may)


def _names(code: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_]\w*", code))


def load_themes(root: Path, store: Store, kb: KnowledgeBase) -> list[Theme]:
    """The themes of private/idea_themes.md (written on first use), marked as tried or not."""
    path = root / PATH
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(SEED, encoding="utf-8")
    themes = parse_themes(path.read_text(encoding="utf-8"))
    lineage = {a.id: a.lineage_id for a in store.alphas()}
    tested = {r.alpha_id for r in store.results()}
    tested_lineages = {lineage[a] for a in tested if a in lineage}
    # every name in the code, not only the fields in the notes: a pasted alpha may use others
    used = [_names(a.code_inline) for a in store.alphas() if a.id in tested]
    started = store.idea_themes()
    for t in themes:
        t.alphas = sorted(a for a, name in started.items() if name == t.name)
        t.missing = any(
            not any(f.startswith(p) and kb.can_offer(f) for f in kb.fields)
            for p in t.fields + t.needs
        )
        t.tried = (
            t.ticked
            or any(lineage.get(a) in tested_lineages for a in t.alphas)
            or bool(t.fields)
            and any(
                all(any(name.startswith(p) for name in names) for p in t.fields) for names in used
            )
        )
    return themes
