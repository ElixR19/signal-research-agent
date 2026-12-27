"""Nothing private may end up in the repository: no field names, dataset names or descriptions from
the notes, no formulas or BRAIN ids from the log, no idea themes.

The first test runs only where the private folder is (it is never committed), and says how many
matches a file has, never which ones: the output may end up in a public log.
"""

import re
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import dataclass, field

import pytest

from research_agent.knowledge import KnowledgeBase
from research_agent.knowledge.confirmed import fields_seen
from research_agent.knowledge.rejected import load_rejected
from research_agent.themes import SEED, parse_themes
from tests.conftest import PROJECT_ROOT

SKIP = (".woff2", ".lock", ".png")
WORD = re.compile(r"[a-z][a-z0-9_]+")
MIXED = r"(?=[a-z0-9]*[A-Z])(?=[A-Z0-9]*[a-z])[A-Za-z0-9]{7,8}"
BRAIN_ID = re.compile(rf"\b{MIXED}\b")
SAVED_ID = re.compile(rf'"({MIXED})"(?!\s*:)')  # a value in BRAIN's reply, not a key
SHORT = 15  # shorter texts are too general to mean anything
SHORT_FORMULA = 30


def squeezed(text):
    return re.sub(r"\s+", "", text.lower())


@dataclass
class Private:
    """What must not be found, all in lower case except the ids."""

    names: set = field(default_factory=set)  # of fields and datasets
    texts: set = field(default_factory=set)  # descriptions and themes
    formulas: set = field(default_factory=set)  # without spaces
    ids: set = field(default_factory=set)

    def __bool__(self):
        return bool(self.names or self.texts or self.formulas)

    def matches(self, text):
        low, tight = text.lower(), squeezed(text)
        words = set(WORD.findall(low))
        return (
            len(words & self.names)
            + sum(t in low for t in self.texts)
            + sum(f in tight for f in self.formulas)
            + len(set(BRAIN_ID.findall(text)) & self.ids)
        )


def read_private(root):
    out, notes = Private(), root / "private" / "knowledge"
    if notes.is_dir():
        kb, seen = KnowledgeBase(notes).load(), fields_seen(notes)
        about = [r.description for r in kb.fields.values()]
        about += [v.get("description") for v in seen.values()]
        # fields without an underscore are plain words such as "volume"
        out.names |= {n for n in {*kb.fields, *seen, *load_rejected(notes)} if "_" in n}
        datasets = {r.dataset for r in kb.fields.values()} | {
            v.get("dataset") for v in seen.values()
        }
        out.names |= {d.lower() for d in datasets if d and re.search(r"\d", d)}
        out.texts |= {t.strip().lower() for t in about if t}
    themes = root / "private" / "idea_themes.md"
    if themes.is_file():
        public = {t.text for t in parse_themes(SEED)}
        found = parse_themes(themes.read_text(encoding="utf-8"))
        out.texts |= {t.text.lower() for t in found if t.text not in public}
    out.texts = {t for t in out.texts if len(t) >= SHORT and " " in t}
    log = root / "private" / "results" / "alphas.db"
    if log.is_file():
        with closing(sqlite3.connect(f"file:{log.as_posix()}?mode=ro", uri=True)) as db:
            for (code,) in db.execute("select code_inline from alpha"):
                if len(tight := squeezed(code or "")) >= SHORT_FORMULA:
                    out.formulas.add(tight)
            for (raw,) in db.execute("select raw_text from result"):
                out.ids |= set(SAVED_ID.findall(raw or ""))
    return out


def test_nothing_from_the_private_folder():
    private = read_private(PROJECT_ROOT)
    if not private:
        pytest.skip("no private folder here")
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if listed.returncode:
        pytest.skip("not a git checkout")
    bad = []
    for name in filter(None, listed.stdout.splitlines()):
        path = PROJECT_ROOT / name
        if path.is_file() and not name.endswith(SKIP):
            text = path.read_text(encoding="utf-8", errors="replace")
            if count := private.matches(text):
                bad.append(f"{name}: {count}")
    if bad:
        pytest.fail("matches with the private folder in " + ", ".join(bad), pytrace=False)


def test_the_check_itself_works(tmp_path):
    notes = tmp_path / "private" / "knowledge"
    notes.mkdir(parents=True)
    (notes / "notes.md").write_text(
        "## DATA (xyz1)\n| Field ID | Description |\n|---|---|\n"
        "| made_up_field | A made-up description |\n| volume | Volume |\n",
        encoding="utf-8",
    )
    (notes / "confirmed_fields.json").write_text(
        '{"seen_field": {"dataset": "abc2", "description": "Another made-up one"}}',
        encoding="utf-8",
    )
    (tmp_path / "private" / "idea_themes.md").write_text(
        SEED + "- [ ] Mine: a theme that nobody else has thought of.\n", encoding="utf-8"
    )
    log = tmp_path / "private" / "results" / "alphas.db"
    log.parent.mkdir()
    with closing(sqlite3.connect(log)) as db:
        db.execute("create table alpha (code_inline text)")
        db.execute("create table result (raw_text text)")
        db.execute("insert into alpha values ('group_neutralize(rank(-volume), sector)')")
        db.execute("""insert into result values ('{"bookSize": 1, "id": "aB3dE6gh"}')""")
        db.commit()
    private = read_private(tmp_path)
    assert private.names == {"made_up_field", "seen_field", "xyz1", "abc2"}
    assert private.matches("x = rank(made_up_field)  # A Made-Up Description") == 2
    assert private.matches("ABC2 has another made-up one") == 2
    assert private.matches("group_neutralize( rank(-volume),\n sector )  # aB3dE6gh bookSize") == 2
    assert private.matches("A theme that nobody else has thought of.") == 1
    assert private.matches("rank(volume) + made_up_field_2" + SEED) == 0
