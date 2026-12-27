"""Ideas written ahead of a round, so that a round does not have to wait for Gemini.

One click asks the strong model once. The ideas that pass every check are stored; nothing is
simulated and nothing starts by itself. A round takes stored ideas first. Each one is checked again
just before that, against the results, the used-up data and the fields of that moment, and is set
aside for good when it no longer passes. One that only has no place in the plan of the round waits.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime

from research_agent.forms import FORM_TEXT, form_name
from research_agent.generate import (
    SET_ASIDE,
    Desk,
    GeneratedIdea,
    IdeaOut,
    _find_saved,
    ask,
    check_idea,
    datasets_used,
    keep_dropped,
    measures_of,
    open_desk,
)
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import shape_of
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.knowledge.labels import UNKNOWN, label_of
from research_agent.lint import lint
from research_agent.lint.grammar import Node, parse
from research_agent.lint.inliner import resolve
from research_agent.llm import PREPARE, LLMError, QuotaExceeded
from research_agent.ranking import score, signal_fields, too_fast
from research_agent.store import FOR_STOCK, Store, StoredIdea

ENOUGH = 2  # stored ideas for every test; with fewer the round asks for new ones as well


def age_of(created: datetime, now: datetime | None = None) -> str:
    created = created if created.tzinfo else created.replace(tzinfo=UTC)
    hours = int(((now or datetime.now(UTC)) - created).total_seconds() // 3600)
    if hours < 1:
        return "less than an hour ago"
    n, unit = (hours, "hour") if hours < 48 else (hours // 24, "day")
    return f"{n} {unit}{'' if n == 1 else 's'} ago"


def _node(idea: GeneratedIdea) -> Node:
    return resolve(parse(idea.lint.inlined))[0]


def _also(idea: GeneratedIdea, kb: KnowledgeBase, hurdles: Hurdles) -> None:
    """What a round only marks down is a reason not to store an idea, or to let it go."""
    if not idea.kept or idea.duplicate_of:
        return
    if fast := too_fast(_node(idea), kb):
        idea.problems.append(f"{SET_ASIDE}: {fast}")
    known = [c for f in signal_fields(idea.fields, kb) if (c := kb.fields[f].coverage) is not None]
    if known and min(known) < hurdles.blend_min_coverage:
        idea.problems.append(f"{SET_ASIDE}: its data covers too few stocks for a blend")


def recheck(row: StoredIdea, desk: Desk, hurdles: Hurdles) -> GeneratedIdea:
    raw = IdeaOut.model_validate_json(row.raw_json)
    idea = check_idea(raw, desk.kb, desk.usage, desk.known)
    idea.theme, idea.wrote = row.theme, row.model
    idea.stock_id, idea.age = row.id, age_of(row.created_at)
    if idea.kept:
        _find_saved(idea, desk.store)
    _also(idea, desk.kb, hurdles)
    return idea


def _readable(store: Store) -> list[StoredIdea]:
    """The waiting ideas. One that cannot be read is set aside, or it would stop every round."""
    out = []
    for row in store.stock():
        try:
            IdeaOut.model_validate_json(row.raw_json), row.fields
        except ValueError:
            store.close_stock(row.id, reason="its saved text is damaged")
            continue
        out.append(row)
    return out


def fitting(desk: Desk, hurdles: Hurdles) -> list[GeneratedIdea]:
    """The stored ideas a round can use now, the best first and one for every measure."""
    good: list[tuple[float, GeneratedIdea]] = []
    for row in _readable(desk.store):
        idea = recheck(row, desk, hurdles)
        if not idea.kept or idea.duplicate_of:
            why = idea.problems or [f"the same code is already alpha #{idea.duplicate_of}"]
            keep_dropped(desk.store, desk.round_id, row.model, idea)
            desk.store.close_stock(row.id, reason="; ".join(why))
            continue
        node = _node(idea)
        if desk.plan.mix is not None:
            about = (datasets_used(idea.fields, desk.kb), form_name(node))
            if desk.plan.mix.kinds_of([about]) == [None]:
                continue
        points = score(node, idea.fields, desk.kb, desk.known.context).points
        good.append((points, idea))
    good.sort(key=lambda x: -x[0])
    out, measures = [], set()
    for _, idea in good:
        mine = measures_of(idea, desk.known)
        if not mine & measures:
            out.append(idea)
            measures |= mine
    return out


def prepare(
    client, kb: KnowledgeBase, store: Store, hurdles: Hurdles, *, model: str, **about
) -> dict:
    """Ask ``model``, or else the second strong one, for one set of ideas and store those that pass every check."""
    rows = _readable(store)
    desk = open_desk(kb, store, hurdles, in_stock=[f for r in rows for f in r.fields], **about)
    have = [recheck(r, desk, hurdles) for r in rows]
    shapes = {shape_of(_node(i), kb, desk.known.same) for i in have if i.lint.inlined}
    client.pace, client.strong_only = PREPARE, True
    ideas, wrote, _ = ask(client, desk, model, [i for i in have if i.lint.ast_hash])
    stored = 0
    for idea in ideas:
        _also(idea, kb, hurdles)
        if idea.kept and not idea.duplicate_of:
            if (shape := shape_of(_node(idea), kb, desk.known.same)) in shapes:
                idea.problems.append("nearly the same as an idea in the stock")
            shapes.add(shape)
        if not idea.kept or idea.duplicate_of:
            keep_dropped(store, desk.round_id, wrote, idea)
            continue
        raw = idea.idea
        if idea.turned_from:  # as it was written: it is turned again when it is used
            raw = raw.model_copy(update={"expression": idea.turned_from})
        store.add_stock(desk.round_id, raw.model_dump_json(), idea.fields, wrote, idea.theme)
        stored += 1
    if desk.plan.mix is not None:
        store.add_mix(FOR_STOCK + desk.round_id, desk.plan.mix.to_dict())
    reasons = Counter(p for i in ideas for p in i.problems[:1])
    return {"written": len(ideas), "stored": stored, "model": wrote, "reasons": dict(reasons)}


def shelf(store: Store, kb: KnowledgeBase) -> list[dict]:
    """The waiting ideas for the page, newest first, without those tested in the meantime."""
    out = []
    tested = {r.alpha_id for r in store.results()}
    for row in reversed(_readable(store)):
        raw = IdeaOut.model_validate_json(row.raw_json)
        same = store.find_by_hash(lint(raw.expression, kb).ast_hash or "")
        if same is not None and same.id in tested:
            continue  # tested in the meantime; the next round sets it aside
        try:
            form = FORM_TEXT[form_name(resolve(parse(raw.expression))[0])][1]
        except Exception:  # noqa: BLE001  the round sorts it out; here it is only a name
            form = ""
        names = signal_fields(row.fields, kb) or row.fields
        out.append(
            {
                "id": row.id,
                "fields": row.fields,
                "about": sorted(
                    {label_of(kb.fields[f]) for f in names if f in kb.fields} - {UNKNOWN}
                ),
                "form": form,
                "family": raw.family,
                "expression": raw.expression,
                "intuition": raw.economic_intuition,
                "theme": row.theme,
                "model": row.model,
                "age": age_of(row.created_at),
            }
        )
    return out


class Preparation:
    """The one request a click makes, away from the page so that it can show how it is going."""

    def __init__(self, background: bool = True) -> None:
        self.background = background
        self._lock = threading.Lock()
        self.busy, self.say, self.since = False, "", 0.0
        self.last: dict | None = None  # {"ok", "text"} of the last click

    def start(self, work: Callable[[Callable[[str], None]], dict]) -> bool:
        with self._lock:
            if self.busy:
                return False
            self.busy, self.say, self.since, self.last = True, "Getting ready.", time.time(), None
        if self.background:
            threading.Thread(target=self._run, args=(work,), name="stock", daemon=True).start()
        else:
            self._run(work)
        return True

    def _tell(self, text: str) -> None:
        self.say = text

    def _run(self, work) -> None:
        try:
            done = work(self._tell)
            text = (
                f"{done['stored']} of {done['written']} ideas stored, written by {done['model']}."
            )
            if done["reasons"]:
                text += f" The others: {'; '.join(done['reasons'])}."
            self.last = {"ok": True, "text": text}
        except QuotaExceeded as exc:
            self.last = {"ok": False, "text": f"Nothing was stored: {exc}."}
        except LLMError as exc:
            self.last = {"ok": False, "text": f"Nothing was stored. {exc.plain or exc}"}
        except Exception as exc:  # noqa: BLE001  say so instead of waiting for ever
            why = f"Something unexpected went wrong ({type(exc).__name__})."
            self.last = {"ok": False, "text": why}
        finally:
            self.busy, self.say = False, ""

    def status(self) -> dict:
        waited = int(time.time() - self.since) if self.busy else 0
        return {"busy": self.busy, "say": self.say, "seconds": waited, "last": self.last}
