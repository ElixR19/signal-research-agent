"""What the log has taught so far, as a few lines for the idea generator: which kinds of data
worked when a signal was tested alone, which did not, and why. Only our own labels and Sharpe
numbers: no field names, no code, nothing from the notes and no profit histories.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from lark.exceptions import LarkError

from research_agent.evaluate import evaluate
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import names_in
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.knowledge.labels import UNKNOWN, label_of
from research_agent.lint.grammar import Node, parse
from research_agent.lint.inliner import resolve
from research_agent.lint.linter import sign_of
from research_agent.ranking import SCALERS, against_own_past, kind_of, kinds_of, signal_fields
from research_agent.store import Store

GOOD, WEAK = 0.8, 0.5  # Sharpe of a signal tested alone, in the direction that works
MIN_COMPARED = 3
WORDS = {
    "sharpe": "Sharpe too low",
    "fitness": "fitness too low",
    "turnover_min": "hardly any trading",
    "turnover_max": "too much trading",
    "sub_universe_sharpe": "weak among the most liquid stocks",
    "self_correlation": "too close to another alpha",
    "max_weight": "too much in one stock",
}


@dataclass
class Tried:
    kind: str
    what: str  # our labels of its data
    own_past: bool
    sharpe: float
    failed: list[str]

    @property
    def strength(self) -> float:
        return abs(self.sharpe)


def tested_signals(
    store: Store, kb: KnowledgeBase, hurdles: Hurdles, single: Callable[[str], bool]
) -> list[Tried]:
    out = []
    for alpha in store.alphas():
        result = store.latest_result(alpha.id)
        if result is None or result.sharpe is None or not single(alpha.code_inline):
            continue
        try:
            node, _ = resolve(parse(alpha.code_inline))
        except (LarkError, ValueError):
            continue
        fields = {f for f in names_in(node) if f in kb.fields} if node is not None else set()
        if not fields or sign_of(node) != "?" or any(kb.unavailable.prefix_of(f) for f in fields):
            continue
        out.append(_tried(node, fields, result.sharpe, evaluate(result, hurdles), kb))
    return out


def _tried(node: Node, fields: set[str], sharpe: float, ev, kb: KnowledgeBase) -> Tried:
    main = signal_fields(fields, kb) or fields
    labels = sorted({label_of(kb.fields[f]) for f in main} - {UNKNOWN}) or ["unclear data"]
    scaled = main != fields and any(kind_of(kb.fields[f].dataset) == SCALERS for f in fields)
    failed = [h.name for h in ev.hurdles if h.status == "fail"]
    return Tried(
        kind=" + ".join(sorted(kinds_of(fields, kb))),
        what=" with ".join(labels) + (" against price or volume" if scaled else ""),
        own_past=against_own_past(node),
        sharpe=sharpe,
        failed=failed,
    )


def lessons(
    store: Store, kb: KnowledgeBase, hurdles: Hurdles, single: Callable[[str], bool]
) -> list[str]:
    """Short lines, the best kind of data first; [] before anything was tested."""
    tried = tested_signals(store, kb, hurdles, single)
    if not tried:
        return []
    kinds: dict[str, list[Tried]] = {}
    for t in tried:
        kinds.setdefault(t.kind, []).append(t)
    lines = []
    for kind, found in sorted(kinds.items(), key=lambda k: -max(t.strength for t in k[1])):
        found.sort(key=lambda t: -t.strength)
        best = found[0].strength
        word = "worked" if best >= GOOD else "modest" if best >= WEAK else "weak so far"
        lines.append(f"{kind}: {word}. " + "; ".join(dict.fromkeys(map(_told, found))) + ".")
    own = [t.strength for t in tried if t.own_past]
    others = [t.strength for t in tried if not t.own_past]
    if min(len(own), len(others)) >= MIN_COMPARED:
        a, b = sum(own) / len(own), sum(others) / len(others)
        lines.append(
            f"Signals that compare a company with its own past had an average Sharpe of {a:.2f}"
            f" ({len(own)} tested), the others {b:.2f} ({len(others)} tested)."
        )
    reasons = Counter(WORDS.get(name, name) for t in tried for name in t.failed)
    # nearly every single signal misses the hurdles for Sharpe and fitness: that teaches nothing
    told = [
        f"{why} ({n} of {len(tried)})"
        for why, n in reasons.most_common()
        if why not in {WORDS["sharpe"], WORDS["fitness"]} and n > 1
    ][:3]
    if told:
        lines.append(f"Other reasons signals failed: {', '.join(told)}.")
    return lines


def _told(t: Tried) -> str:
    way = "compared with its own past" if t.own_past else "compared between companies"
    back = ", in the opposite direction" if t.sharpe < 0 else ""
    return f"{t.what}, {way}: Sharpe {t.strength:.2f}{back}"
