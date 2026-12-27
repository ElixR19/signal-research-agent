"""The user's list of single tests (hurdles.one_tests): a published reason and one expression each.

A round takes at most one of them. From the page the next ones can be run together, in the order of
the list. Each is checked and saved as in a round. It runs once ever, and only this exact code counts
as the test.
"""

from __future__ import annotations

import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from research_agent.generate import (
    EXPLORING,
    GeneratedIdea,
    Known,
    field_usage,
    save_idea,
    written_test,
)
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import Families
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.lint import lint
from research_agent.store import Store
from research_agent.themes import Theme

WAITS, TESTED, BLOCKED = "waits", "tested", "blocked"


@dataclass
class SingleTest:
    name: str
    code: str
    reason: str = ""
    state: str = WAITS
    why: str = ""  # why it cannot run
    alpha_id: int | None = None  # once it was saved
    sharpe: float | None = None
    fitness: float | None = None
    grade: str | None = None
    idea: GeneratedIdea | None = None


def single_tests(
    kb: KnowledgeBase,
    store: Store,
    hurdles: Hurdles,
    *,
    themes: Sequence[Theme],
    families: Families | None = None,
    used_up: Families | None = None,
    same: Families | None = None,
) -> list[SingleTest]:
    """Every test of the list, in its order, with what came of it or whether it can run."""
    if not hurdles.one_tests:
        return []
    by_name = {t.name.casefold(): t for t in themes}
    usage = field_usage(store.alphas(), kb)
    known = Known.load(store, kb, families or {}, used_up, same)
    out, seen = [], set()
    for name, code in hurdles.one_tests:
        theme = by_name.get(name.casefold())
        test = SingleTest(name, code, theme.text if theme else "")
        out.append(test)
        ast = lint(code, kb).ast_hash
        alpha = store.find_by_hash(ast) if ast else None
        if alpha is not None:
            test.alpha_id = alpha.id
        if alpha is not None and (rows := store.results_for(alpha.id)):
            result = store.latest_result(alpha.id)
            test.state, test.grade = TESTED, rows[-1].grade
            test.sharpe, test.fitness = result.sharpe, result.fitness
            continue
        if theme is None:
            test.why = "no theme has this name"
        elif theme.tried:
            test.why = "its theme is marked as used"
        elif ast and ast in seen:
            test.why = "the same code is in the list twice"
        else:
            test.idea = written_test(theme, code, kb, usage, known)
            test.why = "; ".join(test.idea.problems)
        seen.add(ast)
        test.state = BLOCKED if test.why else WAITS
    return out


def save_tests(tests: Sequence[SingleTest], n: int, store: Store, skip: Collection[int] = ()):
    """Save the next ``n`` that wait and return their alpha numbers. One that was saved before but
    has no result keeps its number."""
    out, round_id = [], uuid.uuid4().hex[:8]
    for test in tests:
        if len(out) >= n:
            break
        if test.state != WAITS or test.alpha_id in skip:
            continue
        if test.alpha_id is None:
            test.idea.kind = EXPLORING
            save_idea(store, round_id, test.idea)
            test.alpha_id = test.idea.alpha_id
        out.append(test.alpha_id)
    return out
