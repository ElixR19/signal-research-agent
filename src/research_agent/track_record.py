"""How the assistant has done so far, counted from the log alone: numbers and reasons, never an
expression or the name of a data field."""

from __future__ import annotations

import re
from collections import Counter

from research_agent.adapt import Evidence, summarise
from research_agent.blends import SelfCheck, is_single
from research_agent.generate import TURNED, was_outranked
from research_agent.store import PASTED, Store

GEMINI, BLENDS, OTHER = "ideas", "blends", "other"
SOURCES = {
    GEMINI: "Ideas from Gemini",
    BLENDS: "Blends of tested signals",
    OTHER: "Repairs and own code",
}
STAGES = (
    ("written", "Written"),
    ("dropped", "Dropped by the checks"),
    ("set_aside", "Set aside, others were better"),
    ("tested", "Simulated"),
    ("passed_here", "Passed every hurdle"),
    ("passed_check", "Passed BRAIN's check"),
    ("submitted", "Submitted"),
)
# First match wins, on the reason saved with a dropped idea.
_KINDS = (
    (r"already uses|used up", "Uses data that a submitted alpha already uses"),
    (r"same signal as alpha|same code", "Repeats something that was tested before"),
    (r"^a blend", "Mixes signals that were not tested alone"),
    (r"the idea says it", "Trades the opposite of what the idea says"),
    (r"^the text is about", "Describes the data as something it is not"),
    (r"^W114|units", "Adds numbers in different units"),
    (r"not in the knowledge base", "Uses a data field that does not exist"),
    (r"^[EW]\d{3}", "Breaks a rule of the language"),
)
UNCLEAR = "Could not be used as written"


def kind_of_reason(reason: str) -> str:
    return next((name for pattern, name in _KINDS if re.search(pattern, reason)), UNCLEAR)


OPPOSITE = kind_of_reason("the idea says it buys high x, but the code shorts it")


def per_model(store: Store, signals: dict) -> list[dict]:
    """What came of the ideas of each model that wrote any, the newest model first."""
    counts: dict[str, Counter] = {}
    rows = {row.alpha.id: row for row in store.history()}
    last: dict[str, object] = {}
    for idea in store.ideas():
        row = rows.get(idea.alpha_id)
        if not idea.model or row is None:
            continue
        c = counts.setdefault(idea.model, Counter())
        last[idea.model] = max(last.get(idea.model, idea.created_at), idea.created_at)
        c["written"] += 1
        c["turned"] += TURNED in (row.alpha.change_note or "")
        c["tested"] += row.grade is not None
        c["usable"] += idea.alpha_id in signals and signals[idea.alpha_id].usable
    for d in store.dropped(limit=100_000):
        if d.model:
            c = counts.setdefault(d.model, Counter())
            last[d.model] = max(last.get(d.model, d.created_at), d.created_at)
            c["written"] += 1
            c["direction"] += OPPOSITE in {kind_of_reason(r) for r in d.reasons}
    keys = ("written", "direction", "turned", "tested", "usable")
    order = sorted(counts, key=lambda m: last[m], reverse=True)
    return [{"model": m, **{k: int(counts[m][k]) for k in keys}} for m in order]


def track_record(store: Store, check: SelfCheck, evidence: Evidence | None = None) -> dict:
    """``check``: the blend finder's comparison of its estimates with the real runs.
    ``evidence``: what every tested signal adds, for the ideas that filled a planned slot."""
    signals = evidence.signals if evidence else {}
    slots = [
        {"kind": kind, "value": signals[a].value}
        for a, kind in store.idea_slots().items()
        if a in signals
    ]
    from_gemini = {i.alpha_id for i in store.ideas() if i.round_id != PASTED}
    submitted = store.submitted()
    counts = {source: Counter() for source in SOURCES}
    rows = store.history()
    for row in rows:
        a = row.alpha
        source = GEMINI if a.id in from_gemini else OTHER if is_single(a.code_inline) else BLENDS
        c = counts[source]
        c["written"] += 1
        c["tested"] += row.grade is not None
        c["passed_here"] += row.grade in ("PASS", "CHECK")
        # an alpha that was submitted has passed the check, also when that was not typed in
        c["passed_check"] += row.verdict == "passed" or a.id in submitted
        c["submitted"] += a.id in submitted
    caught: Counter[str] = Counter()
    dropped = store.dropped(limit=100_000)
    for d in dropped:
        counts[GEMINI]["written"] += 1
        if was_outranked(d.reasons):
            counts[GEMINI]["set_aside"] += 1
        else:
            counts[GEMINI]["dropped"] += 1
            caught.update({kind_of_reason(r) for r in d.reasons} or {UNCLEAR})
    blends = [
        {
            "id": b["id"],
            "estimate": round(b["sharpe"], 2),
            "real": b["real_sharpe"],
            "gap": round(b["real_sharpe"] - b["sharpe"], 2),
            "moved": b["moved"],
            "reversed": b["reversed"],
        }
        for b in sorted(check.blends, key=lambda b: b["id"])
    ]
    total = sum(counts.values(), Counter())
    dates = [row.alpha.created_at for row in rows]
    return {
        "since": min(dates).isoformat() if dates else None,
        "stages": [{"key": k, "label": label, "total": total[k]} for k, label in STAGES],
        "sources": [
            {"label": label, **{k: counts[key][k] for k, _ in STAGES}}
            for key, label in SOURCES.items()
        ],
        # dropped ideas were not kept from the first day on
        "caught_since": dropped[-1].created_at.isoformat() if dropped else None,
        "caught": [{"label": k, "count": n} for k, n in caught.most_common()],
        "blends": blends,
        "average_gap": round(sum(b["gap"] for b in blends) / len(blends), 2) if blends else None,
        "slots": summarise(slots) if slots else [],
        "models": per_model(store, signals),
        "typical_error": None if check.sharpe_error is None else round(check.sharpe_error, 2),
    }
