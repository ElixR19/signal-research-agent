"""Idea generator: one Gemini call per round plans, picks fields and writes N alpha ideas.

What goes to Gemini (and nothing else):
  * field names from the local knowledge base, each with a short label from our own fixed list
    (knowledge/labels.py; names alone mislead: a field can sound like a tone and be a price). No
    description or other text from the notes is sent,
  * the operator rules (allowed / forbidden operator names),
  * the hurdles,
  * short pass/fail summaries from the results DB (family, dataset, horizon, fields, grade,
    failed hurdles), never alpha code from the history,
  * one line per signal that half works (family, dataset, horizon, direction, Sharpe), so that
    it is not repeated,
  * the names and texts of the idea themes in private/idea_themes.md (themes.py),
  * our own labels for the data that submitted alphas already use, never their code or profit.

  * lessons by kind of data from the results DB (lessons.py), in our own labels.

It asks for more ideas than it keeps (CANDIDATES): those that pass the checks are ranked by plain
rules (ranking.py) and only the best are saved. It asks for simple single signals. They are tested alone, and blends.py finds which ones go
well together.

Memory is built only from results the user recorded (``research-agent record``).

Exhaustion: a family is exhausted after 3 dead ideas in a row (lineages whose recorded results are all
FAIL). The round then switches family; when every family is exhausted it switches dataset,
then horizon. A failed idea that a blend can use is not dead, and the count starts again after it.
"""

from __future__ import annotations

import json
import re
import uuid
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from lark.exceptions import LarkError
from pydantic import BaseModel, ValidationError, field_validator

from research_agent.datasets import (
    BLACKLIST_SUFFIXES,
    DATASET_QUOTA,
    LEVEL_ONLY,
    PREFERRED_DATASETS,
    PRICE_VOLUME_DATASETS,
)
from research_agent.evaluate import evaluate
from research_agent.forms import FORM_TEXT, FORMS, MOVING, form_name
from research_agent.hurdles import Hurdles
from research_agent.idea_checks import (
    NO_FAMILIES,
    Families,
    direction,
    either_way,
    family_name,
    level_for_change,
    price_called_mood,
    reason_against_position,
    relatives,
    reversed_direction,
    shape_of,
    shapes,
    stated_direction,
    told_about,
    turned_round,
    used_up_yield,
    wrong_words,
)
from research_agent.knowledge.defaults import CONSTANTS, LOOKBACK_GRID
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.knowledge.labels import REVERSED, UNKNOWN, label_of
from research_agent.lessons import lessons
from research_agent.lint import LintResult, lint
from research_agent.lint.grammar import BinOp, Call, Node, Num, Var, children, parse
from research_agent.lint.inliner import resolve
from research_agent.lint.linter import count_mixes, is_vector, sign_of, unit_mixes
from research_agent.llm import LLMError, QuotaExceeded
from research_agent.ranking import (
    MAX_PER_FORM,
    PLACED_SMOOTH,
    Candidate,
    Context,
    form_of,
    kind_of,
    kinds_of,
    pick,
    score,
    signal_fields,
    too_fast,
)
from research_agent.store import PASTED, Alpha, Idea, LineageOutcome, Store
from research_agent.themes import close_themes

if TYPE_CHECKING:
    from research_agent.adapt import Mix
    from research_agent.themes import Theme

FAMILIES = ("momentum", "quality", "value", "sentiment", "liquidity")
HORIZONS = ("short", "medium", "long")
EXHAUSTED_AFTER = 3
MAX_IDEAS = 10
CANDIDATES = 12  # ideas asked for in one round; the best ones are kept
SIMILAR_FROM = 0.6  # share of common fields from which code looks like a new version
VECTOR_OPS = ("vec_avg", "vec_sum")
POSITION = "\nPosition: "  # separates the intuition from the buys/shorts line in Alpha.intuition
MAX_PER_DATASET = 2  # kept ideas per dataset in one round (see datasets_used)
ASKED_PER_DATASET = 3  # the same in what Gemini is asked for
OUTRANKED = "passed the checks, but others looked better"
SET_ASIDE = "passed the checks, but was set aside"
ONE_TEST = "one test of a new reason"
NOT_NOW = "the plan of this round has no place for it"
SAME_FORM = f"already {MAX_PER_FORM} ideas with the same form of formula in this round"
MAX_WINDOWS = 3  # option fields offered that differ only in the number of days
WANTED_PER_NAME = 2  # fields a theme needs that are always offered, per name
FAVOURED, EXPLORING = "favoured", "exploring"  # kinds of slot (adapt.py)
REASONS = {
    FAVOURED: "this kind of data has worked before, or was never tried",
    EXPLORING: "it tries what was tested least",
}
# Days over which a slot asks to average data that comes and goes with events
SLOT_SMOOTHING = {"news": 60, "social media": 20}
HALF_WORKING_SHARPE = 0.5  # |Sharpe| from here on is worth building on, in either direction

DEMO, DEMO_QUOTA = "_demo", 10  # how the invented datasets of the demo end, and their share
# The signal family a dataset usually stands for, by name prefix: used for pasted alphas when
# no family was chosen, and to name every family of a multi-dataset alpha.
DATASET_FAMILY = (
    ("analyst", "momentum"),
    ("fundamental", "quality"),
    ("model", "value"),
    ("news", "sentiment"),
    ("socialmedia", "sentiment"),
    ("sentiment", "sentiment"),
    ("option", "sentiment"),
    ("pv", "liquidity"),
)
# The data each family draws from, by name prefix.
FAMILY_DATA = {
    "momentum": ("analyst", "model", "option", "pv_links", "news"),
    "quality": ("fundamental", "analyst", "model"),
    "value": ("fundamental", "analyst", "model"),
    "sentiment": ("news", "socialmedia", "option", "sentiment"),
    "liquidity": ("pv",),
}
MIN_FIELDS = 3  # a dataset with fewer fields on offer gets no slot of its own
SKIP_SUFFIXES = (*BLACKLIST_SUFFIXES, "_flag")  # linter-flagged / non-numeric fields
HEAVY_USE = 3  # fields used this many times are marked "avoid"


# ---- LLM output ---------------------------------------------------------------------------
class IdeaOut(BaseModel):
    family: str
    dataset: str | None = None
    horizon: str | None = None
    fields: list[str] = []
    expression: str
    economic_intuition: str
    position: str = ""  # one line: which stocks it buys and which it shorts
    theme: str = ""  # the name of the listed theme it starts from
    main_field: str = ""
    high_values: str = ""  # buy / short: what happens to stocks with high values of main_field

    @field_validator("theme", "main_field", mode="before")
    @classmethod
    def _name(cls, v: Any) -> str:
        return " ".join(str(v or "").split())[:100]

    @field_validator("high_values", mode="before")
    @classmethod
    def _side(cls, v: Any) -> str:
        word = str(v or "").strip().lower()
        return "buy" if word.startswith("b") else "short" if word.startswith("s") else ""

    @field_validator("position", mode="before")
    @classmethod
    def _one_line(cls, v: Any) -> str:
        return " ".join(str(v or "").split())[:300]

    @field_validator("family", mode="before")
    @classmethod
    def _family(cls, v: Any) -> str:
        return str(v or "").strip().lower()

    @field_validator("expression", "economic_intuition", mode="before")
    @classmethod
    def _text(cls, v: Any) -> str:
        text = str(v or "").strip()
        if not text:
            raise ValueError("empty")
        return text


@dataclass
class GeneratedIdea:
    idea: IdeaOut
    family: str
    dataset: str | None
    horizon: str
    fields: list[str]
    lint: LintResult
    problems: list[str] = field(default_factory=list)  # reasons it was dropped
    notes: list[str] = field(default_factory=list)
    alpha_id: int | None = None
    duplicate_of: int | None = None
    version: int = 1
    theme: str | None = None
    why: list[str] = field(default_factory=list)  # what spoke for it, for the page
    against: list[str] = field(default_factory=list)
    outranked: bool = False  # passed every check, but was not among the best
    kind: str | None = None  # the kind of slot it fills, when the round had a mix (adapt.py)
    other_way: str | None = None  # the formula turned round, when only its sign is wrong
    turned_from: str | None = None  # what Gemini wrote, when the sign was turned before any test
    wrote: str | None = None  # the model
    single: bool = False  # the one test of a new reason
    stock_id: int | None = None  # its number in the stock, when it comes from there
    age: str = ""  # how long it waited there, in words

    @property
    def kept(self) -> bool:
        return not self.problems


@dataclass
class Slot:
    family: str
    dataset: str | None = None
    horizon: str | None = None
    form: str | None = None  # a key of forms.FORM_TEXT; None: by its place in the round
    kind: str | None = None  # favoured / exploring (adapt.py)

    def describe(self) -> str:
        parts = [f"family={self.family}"]
        if self.dataset:
            parts.append(f"dataset={self.dataset}")
        if self.horizon:
            parts.append(f"horizon={self.horizon}")
        return ", ".join(parts)


@dataclass
class RoundPlan:
    slots: list[Slot]
    exhausted_families: list[str]
    exhausted_datasets: list[str]
    exhausted_horizons: list[str]
    avoid_pairs: list[tuple[str, str]]  # (family, dataset) with 3+ dead ideas
    switched: str  # "family" | "dataset" | "horizon" | "fixed" | "scores"
    notes: list[str] = field(default_factory=list)
    mix: Mix | None = None  # what the slots are based on, when they follow past results
    # data with 3+ dead ideas that may still be explored -> its fields that nobody has tried
    reopened: dict[str, list[str]] = field(default_factory=dict)
    closed_themes: list[str] = field(default_factory=list)  # all their data is closed
    closing: dict[str, str] = field(default_factory=dict)  # why each kind of data is open or closed


@dataclass
class RoundResult:
    round_id: str
    model: str | None
    plan: RoundPlan
    ideas: list[GeneratedIdea]
    attempts: list[str] = field(default_factory=list)
    wrote: str = ""  # one sentence: which model wrote the ideas
    from_stock: int = 0  # ideas of the stock that fit the round
    left_in_stock: int = 0  # good ideas there without a place in the plan of this round
    no_answer: str = ""  # why there are no new ideas, when the round went on without


# ---- helpers ------------------------------------------------------------------------------
def fields_in(node: Node, kb: KnowledgeBase) -> set[str]:
    if isinstance(node, Var):
        name = node.name
        if name in kb.groups or name in kb.operators or name in CONSTANTS:
            return set()
        return {name}
    out: set[str] = set()
    for c in node.args if isinstance(node, Call) else children(node):
        out |= fields_in(c, kb)
    return out


def _lookbacks(node: Node, kb: KnowledgeBase) -> list[int]:
    out: list[int] = []
    if isinstance(node, Call):
        spec = kb.operators.get(node.name)
        if spec and spec.lookback is not None and spec.lookback < len(node.args):
            arg = node.args[spec.lookback]
            if isinstance(arg, Num) and arg.is_int:
                out.append(int(arg.value))
        for a in node.args:
            out += _lookbacks(a, kb)
        return out
    for c in children(node):
        out += _lookbacks(c, kb)
    return out


def horizon_of(node: Node | None, kb: KnowledgeBase, claimed: str | None = None) -> str:
    text = (claimed or "").lower()
    for h in HORIZONS:
        if h in text or (h == "medium" and "mid" in text):
            return h
    if node is not None:
        lbs = _lookbacks(node, kb)
        if lbs:
            longest = max(lbs)
            return "short" if longest <= 20 else "medium" if longest <= 120 else "long"
    return "medium"


def dataset_of(fields: set[str], kb: KnowledgeBase, claimed: str | None = None) -> str | None:
    counts = Counter(
        kb.fields[f].dataset for f in fields if f in kb.fields and kb.fields[f].dataset
    )
    non_pv = Counter({d: n for d, n in counts.items() if d not in PRICE_VOLUME_DATASETS})
    pick = non_pv or counts
    if pick:
        top = max(pick.values())
        tied = sorted(d for d, n in pick.items() if n == top)
        return claimed if claimed in tied else tied[0]
    return claimed or None


def datasets_used(fields: Collection[str], kb: KnowledgeBase) -> set[str]:
    """Datasets an idea counts towards for MAX_PER_DATASET: every one it uses. Price-volume
    counts only when there is nothing else (it is usually just a scaler, like adv20)."""
    used = {kb.fields[f].dataset for f in fields if f in kb.fields and kb.fields[f].dataset}
    return (used - PRICE_VOLUME_DATASETS) or used


def family_of(dataset: str | None) -> str | None:
    name = (dataset or "").lower()
    return next((fam for prefix, fam in DATASET_FAMILY if name.startswith(prefix)), None)


def describe_code(code: str, kb: KnowledgeBase) -> dict | None:
    """What an alpha uses, read from its code: fields, datasets, families, horizon. ``family``
    and ``dataset`` are the main ones (most fields). None when the code does not parse."""
    try:
        node, _ = resolve(parse(code))
    except (LarkError, ValueError):
        return None
    if node is None:
        return None
    fields = {f for f in fields_in(node, kb) if f in kb.fields}
    datasets = sorted(datasets_used(fields, kb))
    main = dataset_of(fields, kb)
    families = [f for f in FAMILIES if f in {family_of(d) for d in datasets}]
    return {
        "fields": sorted(fields),
        "dataset": main,
        "datasets": datasets,
        "family": family_of(main),
        "families": families,
        "horizon": horizon_of(node, kb),
        "one_sided": sign_of(node) != "?",
    }


def similar_alpha(code: str, alphas: Sequence[Alpha], kb: KnowledgeBase) -> Alpha | None:
    """The alpha ``code`` is most likely a new version of: it shares most data fields (price and
    volume ones aside). None when nothing is close, e.g. for a blend of two older ideas."""

    def signals(text: str) -> frozenset[str]:
        try:
            node, _ = resolve(parse(text))
        except (LarkError, ValueError):
            return frozenset()
        names = fields_in(node, kb) if node is not None else set()
        return frozenset(
            f
            for f in names
            if f not in kb.fields or kb.fields[f].dataset not in PRICE_VOLUME_DATASETS
        )

    mine = signals(code)
    scored = []
    for a in alphas if mine else ():
        other = signals(a.code_inline)
        share = len(mine & other) / len(mine | other)
        if share >= SIMILAR_FROM:
            scored.append((share, a.id, a))
    return max(scored, key=lambda s: s[:2])[2] if scored else None


def annotate(
    store: Store, kb: KnowledgeBase, outcomes: list[LineageOutcome]
) -> list[LineageOutcome]:
    """Add what each lineage really uses, from its strongest (else its first) version, and give
    pasted alphas without a saved family the one of their first version, so that it does not
    change when a later version does better. Nothing is written to the log."""
    alphas = {a.id: a for a in store.alphas()}
    for o in outcomes:
        first = next(a for a in alphas.values() if a.lineage_id == o.lineage_id)
        info = describe_code(alphas.get(o.strongest_alpha_id, first).code_inline, kb)
        base = describe_code(first.code_inline, kb) if o.idea is None else None
        if base and base["family"]:
            o.idea = Idea(
                alpha_id=first.id,
                round_id=PASTED,
                family=base["family"],
                dataset=base["dataset"],
                horizon=base["horizon"],
                fields_json=json.dumps(base["fields"]),
            )
        if info is None:
            continue
        own = [o.idea.family] if o.idea else []
        o.families = own + [f for f in info["families"] if f not in own]
        o.datasets, o.one_sided = info["datasets"], info["one_sided"]
    return outcomes


def _terms(node: Node) -> list[Node]:
    if isinstance(node, BinOp) and node.op in {"+", "-"}:
        return [*_terms(node.left), *_terms(node.right)]
    return [node]


def signal_terms(node: Node) -> list[Node]:
    """The added signals under group_neutralize(rank(...), group)."""
    for name in ("group_neutralize", "rank"):
        if isinstance(node, Call) and node.name == name and node.args:
            node = node.args[0]
    return _terms(node)


def _has_rank(node: Node) -> bool:
    if isinstance(node, Call) and node.name in {"rank", "ts_rank", "group_rank", "zscore"}:
        return True
    return any(_has_rank(c) for c in children(node))


def is_blend(node: Node) -> bool:
    """Adds up two or more ranked signals somewhere."""
    if (
        isinstance(node, BinOp)
        and node.op in {"+", "-"}
        and sum(_has_rank(t) for t in _terms(node)) >= 2
    ):
        return True
    return any(is_blend(c) for c in children(node))


def field_usage(alphas: Sequence[Alpha], kb: KnowledgeBase) -> Counter[str]:
    """How often each KB field appears in these alphas."""
    usage: Counter[str] = Counter()
    for alpha in alphas:
        try:
            node, _ = resolve(parse(alpha.code_inline))
        except (LarkError, ValueError):  # old rows may not parse: skip them
            node = None
        if node is not None:
            usage.update(f for f in fields_in(node, kb) if f in kb.fields)
    return usage


# ---- memory & exhaustion -----------------------------------------------------------------
def by_dataset(idea: Idea) -> list[str]:
    return [idea.dataset] if idea.dataset else []


def by_family(idea: Idea) -> list[str]:
    return [idea.family] if idea.family else []


@dataclass
class Streak:
    """The dead ideas of one kind since its last idea that a blend can use."""

    dead: list[int] = field(default_factory=list)
    usable: int | None = None

    def add(self, idea: int, dead: bool, usable: bool) -> None:
        if usable:
            self.usable, self.dead = idea, []
        elif dead:
            self.dead.append(idea)

    @property
    def closed(self) -> bool:
        return len(self.dead) >= EXHAUSTED_AFTER

    def why(self, untried: bool = False) -> str:
        ids = [f"#{i}" for i in self.dead]
        failed = " and ".join(filter(None, [", ".join(ids[:-1]), ids[-1] if ids else ""]))
        if self.closed:
            rest = " Only its untried fields are still explored." if untried else ""
            return f"Closed: {failed} failed in a row, and no blend can use them.{rest}"
        if self.usable is None:
            return f"Open: {failed} failed. It closes after {EXHAUSTED_AFTER} in a row."
        since = f", and only {failed} failed since" if ids else ""
        return f"Open: a blend can use #{self.usable}{since}."


@dataclass
class Memory:
    outcomes: list[LineageOutcome]
    half_working: float = HALF_WORKING_SHARPE
    usable: Collection[int] = ()  # lineages that a blend can use (adapt.Evidence.usable)

    @classmethod
    def load(
        cls, store: Store, kb: KnowledgeBase, hurdles: Hurdles, usable: Collection[int] = ()
    ) -> Memory:
        outcomes = store.lineage_outcomes(lambda r: evaluate(r, hurdles))
        return cls(annotate(store, kb, outcomes), abs(hurdles.reverse_sharpe), usable)

    def is_half_working(self, o: LineageOutcome) -> bool:
        """Failed, but with a signal worth building on in one direction or the other."""
        strong = abs(o.strongest_sharpe or 0) >= self.half_working
        return o.tested and not o.worked and not o.one_sided and strong

    def is_dead(self, o: LineageOutcome) -> bool:
        """Failed, and no use for a blend either."""
        return o.dead and not self.is_half_working(o) and o.lineage_id not in self.usable

    def _tested(self) -> list[LineageOutcome]:
        return [o for o in self.outcomes if o.tested]

    def streaks(self, keys: Callable[[Idea], Collection] = by_dataset) -> dict[Any, Streak]:
        """The one count behind everything that closes, in the order of the first results.
        ``keys``: what an idea counts for."""
        out: dict[Any, Streak] = {}
        for o in sorted(self._tested(), key=lambda o: o.first_result):
            for k in keys(o.idea) if o.idea else ():
                streak = out.setdefault(k, Streak())
                streak.add(o.lineage_id, self.is_dead(o), o.lineage_id in self.usable)
        return out

    def summaries(self, limit: int = 25) -> list[str]:
        """Short lines, no code: what was tried and how it did (most recent first)."""
        lines = []
        for o in sorted(self._tested(), key=lambda o: -o.lineage_id)[:limit]:
            i = o.idea
            what = "pasted alpha"
            if i:
                datasets = "+".join(o.datasets) or i.dataset or "?"
                what = f"{'+'.join(o.families) or i.family}/{datasets}/{i.horizon or '?'}"
                # field names only for ideas Gemini wrote itself
                what += " (pasted)" if i.round_id == PASTED else f" fields={','.join(i.fields)}"
            if o.worked:
                grade = "WORKED"
            elif self.is_half_working(o):
                grade = "HALF-WORKING"
            elif o.lineage_id in self.usable:
                grade = "USEFUL IN A BLEND"
            else:
                grade = "DEAD" if o.dead else o.grades[-1]
            sharpe = f" best_sharpe={o.best_sharpe:.2f}" if o.best_sharpe is not None else ""
            failed = f" failed={','.join(o.failed_hurdles)}" if o.failed_hurdles else ""
            lines.append(f"{what} -> {grade}{sharpe}{failed} (v{o.versions})")
        return lines


def untried_fields(
    store: Store, kb: KnowledgeBase, memory: Memory, known: Known, datasets: Collection[str]
) -> dict[str, list[str]]:
    """What is left of closed datasets: the fields that no tested alpha used, nor a close relative
    of theirs, and whose kind of field is not closed itself."""
    with_result = {r.alpha_id for r in store.results()}
    used = set(field_usage([a for a in store.alphas() if a.id in with_result], kb))
    tried = {family_name(f, known.families) for f in used} - {None}
    kinds = memory.streaks(
        lambda i: {(r.dataset, label_of(r)) for f in i.fields if (r := kb.fields.get(f))}
    )
    shut = {k for k, s in kinds.items() if s.closed}
    out: dict[str, list[str]] = {}
    for r in kb.fields.values():
        if (
            r.dataset in datasets
            and kb.can_offer(r.id)
            and not r.id.endswith(SKIP_SUFFIXES)
            and r.id not in used | known.taken
            and family_name(r.id, known.families) not in tried
            and (label := label_of(r)) != UNKNOWN
            and (r.dataset, label) not in shut
        ):
            out.setdefault(r.dataset, []).append(r.id)
    return {d: f for d, f in out.items() if len(f) >= MIN_FIELDS}


def _spread(
    slots: list[Slot],
    plan_datasets: Sequence[str],
    avoid: Collection,
    turn: int,
    relabel: bool,
) -> None:
    """Give every slot without one a dataset that suits its family: the least used first, and
    another one for the same place in the next round (``turn``). When none of those is left it
    gets other data, and with ``relabel`` the family that goes with it."""
    used = Counter(s.dataset for s in slots if s.dataset)
    paired: set[tuple[int, str]] = set()
    for i, slot in enumerate(slots):
        if slot.dataset or not plan_datasets:
            continue
        form = i % len(FORMS)
        slot.dataset = min(
            plan_datasets,
            key=lambda d: (
                used[d] >= ASKED_PER_DATASET,
                not d.startswith(FAMILY_DATA[slot.family]),
                (slot.family, d) in avoid,
                used[d],
                (form, d) in paired,
                (plan_datasets.index(d) - i - turn) % len(plan_datasets),
            ),
        )
        if relabel and not slot.dataset.startswith(FAMILY_DATA[slot.family]):
            slot.family = family_of(slot.dataset) or slot.family
        used[slot.dataset] += 1
        paired.add((form, slot.dataset))


def plan_round(
    memory: Memory,
    n: int,
    *,
    family: str | None = None,
    ideas_per_family: Counter[str] | None = None,
    datasets: Collection[str] = PREFERRED_DATASETS,
) -> RoundPlan:
    """``datasets``: the ones that have fields to offer (others are never planned)."""

    def closed(keys: Callable[[Idea], Collection]) -> set:
        return {k for k, s in memory.streaks(keys).items() if s.closed}

    shut, late = closed(by_family), closed(lambda i: [i.horizon] if i.horizon else [])
    ex_fam, ex_hz = [f for f in FAMILIES if f in shut], [h for h in HORIZONS if h in late]
    ex_ds = sorted(closed(by_dataset))
    pairs = sorted(closed(lambda i: [(i.family, d) for d in by_dataset(i)]))
    notes: list[str] = []
    used = ideas_per_family or Counter()

    if family:
        if family in ex_fam:
            notes.append(
                f"family '{family}' is exhausted ({EXHAUSTED_AFTER} or more dead ideas in a row)"
            )
        slots = [Slot(family) for _ in range(n)]
        switched = "fixed"
    else:
        open_fams = sorted(
            (f for f in FAMILIES if f not in ex_fam), key=lambda f: (used[f], FAMILIES.index(f))
        )
        if open_fams:
            slots = [Slot(open_fams[i % len(open_fams)]) for i in range(n)]
            switched = "family"
        else:
            open_ds = [d for d in PREFERRED_DATASETS if d in datasets and d not in ex_ds]
            if open_ds:
                notes.append("every family is exhausted: switching dataset")
                room = ASKED_PER_DATASET * len(open_ds)  # further slots choose their own dataset
                slots = [
                    Slot(FAMILIES[i % 5], dataset=open_ds[i % len(open_ds)] if i < room else None)
                    for i in range(n)
                ]
                switched = "dataset"
            else:
                open_hz = [h for h in HORIZONS if h not in ex_hz] or list(HORIZONS)
                notes.append("every family and dataset is exhausted: switching horizon")
                slots = [Slot(FAMILIES[i % 5], horizon=open_hz[i % len(open_hz)]) for i in range(n)]
                switched = "horizon"
    if switched in ("family", "fixed"):
        turn = len({o.idea.round_id for o in memory.outcomes if o.idea})
        open_ds = [d for d in datasets if d not in ex_ds]
        _spread(slots, open_ds, pairs, turn, relabel=switched == "family")
    return RoundPlan(slots, ex_fam, ex_ds, ex_hz, pairs, switched, notes)


# ---- prompt -------------------------------------------------------------------------------
SYSTEM = """You are a quantitative researcher writing alpha ideas for the WorldQuant BRAIN \
platform in its Fast Expression language (USA, TOP3000, delay 1). You plan the research \
direction, pick the data fields and write the expressions, all in this one reply.

Rules for every expression:
- One line. Use ONLY the field names and operators listed by the user. Never invent fields.
- Never use ts_min, ts_max, delta, decay_linear or the ternary ?: operator. Use \
ts_decay_linear, ts_delta and if_else instead.
- Smoothing and neutralization are written in the code (the settings panel has Decay 0 and \
Neutralization None): smooth with ts_decay_linear(x, d) when the signal is noisy, and END \
every expression with group_neutralize(rank(x), group) as the outermost call, where group is \
subindustry, industry or sector. Pick the group per idea: subindustry for analyst estimates \
and peer-relative signals, industry for fundamentals and ratios that differ by business \
model, sector for broad value, sentiment or macro-sensitive signals.
- Never put rank, ts_rank or group_rank outermost, e.g. rank(group_neutralize(x, sector)): \
with Neutralization None every value is >= 0, so the alpha runs long-only with no shorts. \
group_neutralize(rank(x), group) centers the ranks inside each group into a balanced \
long-short book.
- Lookback windows from: {grid}.
- Each field comes with a short label of what it is. Go by the label, never by the name, and do \
not claim that a field measures something its label does not say. Avoid fields labelled unknown; \
if you use one, say in the intuition that you are not sure what it measures.
- Never rank a raw price in dollars (any field whose label says share price or option-implied \
price): it only sorts stocks by share price. Divide it by another \
price or a per-share amount, or use its change. An idea that ranks a raw price is thrown away.
- Never mix an amount per share (a price, or any field labelled per share) with an amount of the \
whole company (market value, a company total, a balance-sheet, income or cash flow item): divide \
the first by the share price and the second by market value. An idea that mixes them is thrown away.
- A field marked as a vector holds several values a day: write vec_avg(field) or vec_sum(field) \
before any other operator.
- Favour analyst, fundamental, model and news/sentiment fields. Avoid pure price-volume mean \
reversion (e.g. -ts_delta(close, 5) alone); price-volume fields are fine as scalers or filters.
- Write ONE simple signal per idea, with a clear reason to work. Each signal is tested alone \
first, and I blend the ones that work myself later. Do not add or multiply ranked signals: an \
idea such as rank(a) + rank(b) is thrown away. A ratio, a difference or a change built from two \
fields is still one signal. To use a signal in the opposite direction write rank(-a).
- It does not have to pass the hurdles alone. A modest signal that is unlike everything I \
already have is worth more than a strong copy.
- When published themes are listed, base about half of the ideas on the ones not tried yet, in \
your own way and with fields that fit.
- Do not repeat or re-tune the signals I already have, or use the kind of data that my submitted \
alphas already use: a new alpha has to be different from them.
- Use 1 or 2 fields per signal, different fields across ideas, and prefer fields marked as \
little used (lower self-correlation with earlier work).
- Where a slot names a dataset, x (and z) must be fields of that dataset; y can come from \
anywhere. A theme goes into a slot whose dataset it needs. I keep only the best {keep}, with \
at most {per_dataset} per dataset in this reply. An idea counts towards EVERY dataset it uses (price-volume scalers are free).
- Each slot names the form its formula must have inside group_neutralize(rank(...), group): x is \
the field of your idea, y what it is divided by (write x alone when it needs no divisor), z a \
second, related field, and the numbers are examples. A minus sign in front keeps the form: when \
your reason is that LOW or falling values are the good ones, write rank(-(...)) around it. \
Choose data that suits the form. I keep at \
most {per_form} ideas of the same form, so ideas that ignore it are thrown away.
- Ideas are ranked higher when their data is unlike that of my submitted alphas, covers most \
stocks and trades at a reasonable pace: slow data (reports, estimates) needs a comparison with \
its own past, fast data needs smoothing: news over at least 40 days, social media over at least 20, option data \
compared with its own past over at least 20. A news or \
social media idea with less smoothing is set aside.
- Check the direction before you reply: rank(x) buys stocks with a HIGH x and shorts those with \
a low x, rank(-x) the reverse. State it in "position", read from the formula and not from the \
story. When the two disagree, fix the formula.
- Fill in "main_field" (the field the idea is about) and "high_values": "buy" if the formula \
buys stocks where that field is high or rising, "short" if it shorts them. An idea whose formula \
does the opposite is thrown away.
- Describe a field as what its label says: a field labelled sentiment is not buzz or attention, \
social media attention is not sentiment, and a share price or a return after news is not news \
tone, sentiment or attention. A theme without a fitting field is left alone.
- Never divide by earnings, income, cash flow or another amount that can be negative or near \
zero: divide by market value, total assets or another amount that is always above zero.
- Fields marked as close to my submitted alphas are only worth using in a clearly different way.
- An idea that differs from a failed one only in its lookback or its group is thrown away.
- "theme" is the name of the listed theme the idea starts from, exactly as listed, or "".
- The hurdles below are for the finished blend; turnover between 15% and 35% is ideal.

Reply with JSON only: {{"ideas": [{{"family": "...", "dataset": "...", "horizon": \
"short|medium|long", "fields": ["..."], "expression": "...", "economic_intuition": "1-2 \
sentences on why this predicts returns", "position": "one line: Buys stocks with ...; shorts \
stocks with ...", "main_field": "...", "high_values": "buy|short", "theme": "..."}}]}}"""


def _field_line(rec, used: int, close: bool = False) -> str:
    marks = [f"used {used}x, avoid"] if used >= HEAVY_USE else []
    if close:
        marks.append("close to my submitted alphas")
    if is_vector(rec.description):
        marks.append(f"vector: write vec_avg({rec.id})")
    return rec.id + (f" ({'; '.join(marks)})" if marks else "") + f": {label_of(rec)}"


def submitted_fields(
    store: Store, kb: KnowledgeBase, done: Collection[int] | None = None
) -> set[str]:
    """Data already used by submitted alphas and those ready to submit (price and volume
    scalers aside), or by the alphas in ``done``."""
    done = store.reserved() if done is None else done
    used = field_usage([a for a in store.alphas() if a.id in done], kb)
    return {f for f in used if kb.fields[f].dataset not in PRICE_VOLUME_DATASETS}


def select_fields(
    kb: KnowledgeBase,
    usage: Counter[str],
    taken: Collection[str] = (),
    related: Collection[str] = (),
    wanted: Collection[str] = (),
) -> dict[str, list[str]]:
    """Per dataset, one line per field to offer: name, marks and our own label. ``taken``
    fields are left out; ``related`` ones, close to submitted data, come last and marked.
    ``wanted``: names a theme needs, whose best fields always come along."""
    invented = {d for r in kb.fields.values() if (d := r.dataset or "").endswith(DEMO)}
    quotas = DATASET_QUOTA | dict.fromkeys(sorted(invented), DEMO_QUOTA)
    by_ds: dict[str, list] = {}
    for rec in kb.fields.values():
        if (
            rec.dataset in quotas
            and rec.id not in taken
            and not rec.id.endswith(SKIP_SUFFIXES)
            and kb.can_offer(rec.id)
        ):
            by_ds.setdefault(rec.dataset, []).append(rec)
    out: dict[str, list[str]] = {}
    for ds, quota in quotas.items():
        found = sorted(
            by_ds.get(ds, []),
            key=lambda r: (
                label_of(r) == UNKNOWN,
                r.id in related,
                usage[r.id],
                r.id not in (kb.confirmed or ()),
                not r.priority,
                -(r.coverage or 0),
                r.id,
            ),
        )
        needed = {
            r.id for w in wanted for r in [r for r in found if r.id.startswith(w)][:WANTED_PER_NAME]
        }
        if ds.startswith("option"):  # one measure comes in up to 12 windows
            seen: Counter[str] = Counter()
            for r in list(found):
                stem = re.sub(r"_\d+$", "", r.id)
                seen[stem] += 1
                if seen[stem] > MAX_WINDOWS and r.id not in needed:
                    found.remove(r)
        # needed ones take the place of the last others, but keep their order
        others = [r.id for r in found if r.id not in needed][: max(quota - len(needed), 0)]
        recs = [r for r in found if r.id in needed or r.id in others]
        if recs:
            out[ds] = [_field_line(r, usage[r.id], r.id in related) for r in recs]
    return out


def wanted_names(themes: Sequence[Theme]) -> list[str]:
    """The names of the fields that the themes not tried yet need."""
    return [f for t in themes if t.is_open for f in t.fields + t.needs]


def _usable_history(memory: Memory, kb: KnowledgeBase) -> Memory:
    """The history without ideas on data this account cannot use: no lesson for new ideas."""
    return Memory(
        [
            o
            for o in memory.outcomes
            if o.idea is None
            or (
                o.idea.dataset not in kb.unavailable.datasets
                and not any(kb.unavailable.prefix_of(f) for f in o.idea.fields)
            )
        ],
        memory.half_working,
    )


def building_blocks(
    store: Store,
    memory: Memory,
    kb: KnowledgeBase,
    limit: int = 8,
    skip: Collection[int] = (),
) -> list[str]:
    """One line per half-working signal, strongest first: families, datasets, horizon,
    direction and Sharpe (all of them, so a mix is never mistaken for one signal). No code and
    no field names. Skips alphas that already pass, one-sided books (they measure the market)
    and data this account cannot use. ``skip``: single tests, which get no second try."""
    crowded = {o.lineage_id for o in memory.outcomes if o.failed_hurdles == ["self_correlation"]}
    half = [o for o in memory.outcomes if memory.is_half_working(o) or o.lineage_id in crowded]
    lines = []
    for o in sorted(half, key=lambda o: -abs(o.strongest_sharpe)):
        if o.lineage_id in skip:
            continue
        alpha = store.get(o.strongest_alpha_id)
        try:
            node, _ = resolve(parse(alpha.code_inline))
        except (LarkError, ValueError):
            continue
        if node is None or sign_of(node) != "?":
            continue
        fields = fields_in(node, kb)
        if any(kb.unavailable.prefix_of(f) for f in fields):
            continue
        horizon = (o.idea.horizon if o.idea else None) or horizon_of(node, kb)
        datasets = "+".join(o.datasets) or dataset_of(fields, kb) or "?"
        what = " / ".join(filter(None, ["+".join(o.families), datasets, f"{horizon} horizon"]))
        if len(o.datasets) > 1:
            what += f" (a mix of {len(o.datasets)} datasets)"
        s = o.strongest_sharpe
        if o.lineage_id in crowded and s > 0:
            direction = "passes all but self-correlation"
        elif s > 0:
            direction = "works in the tested direction"
        elif (o.best_sharpe or 0) > 0:
            direction = f"use the OPPOSITE direction, which was tested too: {o.best_sharpe:+.2f}"
        else:
            direction = f"use the OPPOSITE of the tested direction (about {-s:+.2f})"
        lines.append(f"{what}: Sharpe {s:+.2f}, {direction}")
    return lines[:limit]


def build_prompt(
    kb: KnowledgeBase,
    hurdles: Hurdles,
    memory: Memory,
    plan: RoundPlan,
    usage: Counter[str],
    blocks: Sequence[str] = (),
    themes: Sequence[Theme] = (),
    taken: Collection[str] = (),
    related: Collection[str] = (),
    *,
    learned: Sequence[str] = (),
    used_up: Collection[str] = (),
    keep: int | None = None,
) -> tuple[str, str]:
    # with very few kinds of data on offer a mix may ask for more of each
    asked = Counter(s.dataset for s in plan.slots) if plan.mix else {}
    system = SYSTEM.format(
        grid=", ".join(str(g) for g in sorted(LOOKBACK_GRID)),
        per_dataset=max([ASKED_PER_DATASET, *asked.values()]),
        keep=keep or len(plan.slots),
        per_form=MAX_PER_FORM,
    )
    tried = {
        r.id
        for r in kb.fields.values()
        if r.dataset in plan.reopened
        and r.id not in plan.reopened[r.dataset]
        # an open theme may still divide its untried field by one that was used before
        and not any(r.id.startswith(name) for name in wanted_names(themes))
    }
    fields = select_fields(kb, usage, {*taken, *tried}, related, wanted_names(themes))
    memory = _usable_history(memory, kb)
    blocked = kb.unavailable.datasets
    ex_datasets = [d for d in plan.exhausted_datasets if d not in blocked | plan.reopened.keys()]
    ops = sorted(n for n, o in kb.operators.items() if o.offered and n not in kb.forbidden)
    if any("vector: write" in line for ds in fields.values() for line in ds):
        ops = sorted({*ops, *VECTOR_OPS})
    # an operator that an open theme spells out, such as bucket for groups of similar size
    spelled = {w for t in themes if t.is_open for w in re.findall(r"([a-z_]+)\(", t.text)}
    ops = sorted({*ops, *(spelled & kb.operators.keys() - kb.forbidden)})
    lines = [f"Write {len(plan.slots)} ideas, one per slot:"]
    forms = [f for f in FORMS if all(op in ops for op in re.findall(r"ts_\w+", f))]
    for i, slot in enumerate(plan.slots):
        named = FORM_TEXT[slot.form][0] if slot.form else ""
        text = named if named in forms else forms[i % len(forms)] if forms else ""
        form = f", form: {text}" if text else ""
        kind, placed = kind_of(slot.dataset), text.startswith("ts_rank")
        if form and (days := SLOT_SMOOTHING.get(kind) or placed and PLACED_SMOOTH.get(kind)):
            form += f", where x is ts_mean(your field, {days})"
        lines.append(f"  {i + 1}. {slot.describe()}{form}")
    lines.append(f"Signal families: {', '.join(FAMILIES)}.")
    if plan.exhausted_families:
        lines.append(
            f"Exhausted families (avoid, unless a slot names one): {', '.join(plan.exhausted_families)}."
        )
    if ex_datasets:
        lines.append(f"Exhausted datasets (avoid): {', '.join(ex_datasets)}.")
    if plan.exhausted_horizons:
        lines.append(f"Exhausted horizons (avoid): {', '.join(plan.exhausted_horizons)}.")
    for fam, ds in (p for p in plan.avoid_pairs if p[1] not in blocked | plan.reopened.keys()):
        lines.append(f"Do not combine family {fam} with dataset {ds} (3+ dead ideas in a row).")
    for ds in plan.reopened:
        lines.append(f"In {ds}, 3+ ideas failed: use only the fields listed below.")
    if new := [t for t in themes if t.is_open]:
        lines += ["", "Published themes not tried yet, with how well studies support them:"]
        for t in new:
            lines.append(
                f"  - {t.name}{f' ({t.evidence} evidence)' if t.evidence else ''}: {t.text}"
            )
    if old := [t.name for t in themes if t.tried]:
        lines.append(f"Themes already tried (do not repeat): {'; '.join(old)}.")
    labels = sorted({label_of(kb.fields[f]) for f in taken} - {UNKNOWN})
    if labels:
        lines.append(f"My submitted alphas already use (avoid): {'; '.join(labels)}.")
    lines += [
        f"Used up: {name} divided by a share price or market value. Such an idea is thrown away."
        for name in used_up
    ]
    lines.append("")
    lines.append(f"Hurdles: {hurdles.summary()}")
    lines.append("")
    lines.append(f"Operators: {', '.join(ops)}.")
    lines.append(f"Groups: {', '.join(sorted(kb.groups - kb.group_fields))}.")
    lines.append(f"Forbidden: {', '.join(sorted(kb.forbidden))}.")
    lines.append("")
    lines.append("Fields by dataset (least used by me first):")
    for ds, names in fields.items():
        lines.append(f"[{ds}]")
        lines += [f"  {name}" for name in names]
    if learned:
        lines += ["", "What my tests taught me, by kind of data (each signal tested alone):"]
        lines += [f"  - {line}" for line in learned]
    if history := memory.summaries():
        lines += ["", "My recorded results so far (summaries only):"]
        lines += [f"  - {h}" for h in history]
    if blocks:
        lines.append("")
        lines.append("Signals I already have for blending (do not repeat them):")
        lines += [f"  - {b}" for b in blocks]
    return system, "\n".join(lines)


# ---- checking & saving -------------------------------------------------------------------
@dataclass
class Known:
    """What new ideas are compared with: the log's submitted data and failed signals."""

    taken: set[str] = field(default_factory=set)  # fields of submitted alphas
    related: dict[str, str] = field(default_factory=dict)  # close relatives -> their family
    families: Families = field(default_factory=dict)
    submitted: set[str] = field(default_factory=set)  # shapes of submitted signals
    failed: dict[str, int] = field(default_factory=dict)  # shape of a failed signal -> alpha
    used_up: Families = field(default_factory=dict)  # yields to stay away from
    same: Families = field(default_factory=dict)  # fields that hold the same measure
    tested: dict[str, int] = field(default_factory=dict)  # shape by measure -> tested alpha
    ready: dict[str, int] = field(default_factory=dict)  # data only a ready alpha uses -> alpha
    context: Context = field(default_factory=Context)  # for the ranking
    once: dict[str, str] = field(default_factory=dict)  # shape of a listed test -> its theme

    @classmethod
    def load(
        cls,
        store: Store,
        kb: KnowledgeBase,
        families: Families,
        used_up: Families | None = None,
        same: Families | None = None,
    ) -> Known:
        done = store.reserved()
        taken = submitted_fields(store, kb, done)
        sent = submitted_fields(store, kb, store.submitted())
        ready = {
            f: a for a in sorted(store.ready()) for f in submitted_fields(store, kb, {a}) - sent
        }
        failed: dict[str, int] = {}
        failed_data: list[tuple[frozenset[str], int]] = []
        for row in store.history():
            if row.grade == "FAIL" and is_single_signal(row.alpha.code_inline):
                for shape in shapes([row.alpha.code_inline], kb):
                    failed.setdefault(shape, row.alpha.id)
                names = field_usage([row.alpha], kb)
                failed_data.append((signal_fields(names, kb), row.alpha.id))
        codes = [a.code_inline for a in store.alphas() if a.id in done]
        tested: dict[str, int] = {}
        with_result = {r.alpha_id for r in store.results()} if same else set()
        for a in store.alphas():
            if a.id in with_result and any(family_name(f, same) for f in field_usage([a], kb)):
                for shape in shapes([a.code_inline], kb, same):
                    tested.setdefault(shape, a.id)
        return cls(
            taken,
            relatives(taken, kb, families),
            families,
            shapes(codes, kb, families),
            failed,
            used_up or {},
            same or {},
            tested,
            ready,
            Context(kinds_of(taken, kb), failed_data),
        )

    def user_of(self, fields: Collection[str]) -> str:
        """Whose data this is, in words: a submitted alpha, or one that is ready to submit."""
        names = {n for f in fields if (n := family_name(f, self.families))}
        mine = {f for f in self.taken if f in fields or family_name(f, self.families) in names}
        if mine and mine <= set(self.ready):
            return f"#{self.ready[min(mine)]}, which is ready to submit,"
        return "a submitted alpha"


def is_single_signal(code: str) -> bool:
    try:
        node, _ = resolve(parse(code))
    except (LarkError, ValueError):
        return False
    return node is not None and not is_blend(node)


def _compare(idea: GeneratedIdea, node: Node, kb: KnowledgeBase, known: Known) -> None:
    """Problems and notes that depend on the idea's own words or on the log."""
    raw = idea.idea
    if name := used_up_yield(node, known.used_up, kb):
        idea.problems.append(f"{name} over price or market value is used up (you can allow it)")
    if idea.fields and (shape := shape_of(node, kb)) in known.failed:
        idea.problems.append(
            f"the same signal as alpha #{known.failed[shape]}, which failed: only the lookback or"
            " the group differs"
        )
    if (other := known.tested.get(shape_of(node, kb, known.same))) and not idea.problems:
        idea.problems.append(f"the same measure in the same way as #{other}, which was tested")
    if theme := known.once.get(either_way(node, kb)):
        idea.problems.append(f"'{theme}' gets one test, as you wrote it, and no other version")
    signal = signal_fields(idea.fields, kb)
    if signal and {kb.fields[f].dataset for f in signal} <= LEVEL_ONLY:
        form = form_name(node)
        if form not in ("level", "steady") or form == "steady" and signal == set(idea.fields):
            idea.problems.append("what a change in market risk means is not known, only its level")
    near = {f: known.related[f] for f in idea.fields if f in known.related}
    if near:
        family = " and ".join(sorted(set(near.values())))
        if shape_of(node, kb, known.families) in known.submitted:
            idea.problems.append(
                f"{known.user_of(near)} already uses {family} data in the same way"
            )
        else:
            idea.notes.append(
                f"{', '.join(sorted(near))}: {known.user_of(near)} already uses {family} data"
                " (self-correlation risk)"
            )
    words = {1: "buys", -1: "shorts"}
    stated = {"buy": 1, "short": -1}.get(raw.high_values)
    real = direction(node, raw.main_field) if raw.main_field in idea.fields else None
    argues = reason_against_position(raw.economic_intuition, raw.position)
    if stated and real and stated != real:
        label = label_of(kb.fields[raw.main_field])
        told = None if label in REVERSED else told_about(raw.position, raw.main_field, label)
        if told == real:
            idea.notes.append(
                "its text and its formula agree, so a wrong answer about high values was ignored"
            )
        else:
            idea.problems.append(
                f"the idea says it {words[stated]} high {raw.main_field}, but the code"
                f" {words[real]} it"
            )
            if told == stated and not argues:
                idea.other_way = turned_round(node)
    else:
        for f in idea.fields:
            told, does, label = (
                stated_direction(raw.position, f),
                direction(node, f),
                label_of(kb.fields[f]),
            )
            if label in REVERSED:
                told = reversed_direction(raw.position, label)
                if told and does and told != does:
                    idea.problems.append(
                        f"the idea says it {words[told]} high {f}, but the code {words[does]} it"
                        " (the sign of this field is turned)"
                    )
                continue
            if told and does and told != does:
                idea.notes.append(
                    f"check the direction: the text {words[told]} high {f}, but the code"
                    f" {words[does]} it"
                )
    if argues:
        idea.problems.append(argues)
    if form_name(node) in MOVING and (wrong := level_for_change(raw.position)):
        idea.problems.append(wrong)
    if wrong := wrong_words(f"{raw.economic_intuition} {raw.position}", idea.fields, kb):
        idea.problems.append(wrong)
    if wrong := price_called_mood(raw.economic_intuition, raw.position, idea.fields, kb):
        idea.problems.append(wrong)
    if count_mixes(node, kb) or any(a.sure and b.sure for a, b in unit_mixes(node, kb)):
        idea.problems += [f"{w.code}: {w.message}" for w in idea.lint.warnings if w.code == "W114"]


def check_idea(
    raw: IdeaOut, kb: KnowledgeBase, usage: Counter[str], known: Known | None = None
) -> GeneratedIdea:
    """Checks one idea. When its text plainly says one direction, twice, and only the sign of the
    formula says the other, the formula is turned round and checked again. This happens before any
    test, and a signal that was tested the other way round stays dropped."""
    known = known or Known()
    idea = _checked(raw, kb, usage, known)
    if idea.other_way and len(idea.problems) == 1:
        again = _checked(raw.model_copy(update={"expression": idea.other_way}), kb, usage, known)
        if again.kept:
            again.turned_from = raw.expression
            again.notes.insert(0, TURNED)
            return again
    return idea


def _checked(raw: IdeaOut, kb: KnowledgeBase, usage: Counter[str], known: Known) -> GeneratedIdea:
    result = lint(raw.expression, kb)
    node = None
    if result.inlined:
        try:
            node, _ = resolve(parse(result.inlined))
        except (LarkError, ValueError):  # lint already reported the syntax error
            node = None
    used = fields_in(node, kb) if node is not None else set()
    kb_fields = sorted(f for f in used if f in kb.fields)
    idea = GeneratedIdea(
        idea=raw,
        family=raw.family,
        dataset=dataset_of(set(kb_fields), kb, raw.dataset),
        horizon=horizon_of(node, kb, raw.horizon),
        fields=kb_fields,
        lint=result,
    )
    if raw.family not in FAMILIES:
        idea.problems.append(f"unknown family '{raw.family}'")
    idea.problems += [f"{e.code}: {e.message}" for e in result.errors]
    invented = sorted(used - set(kb.fields))
    if invented:
        idea.problems.append(f"fields not in the knowledge base: {', '.join(invented)}")
    # known to be worthless, so not worth one of the day's simulations
    idea.problems += [f"{w.code}: {w.message}" for w in result.warnings if w.code == "W110"]
    repeated = sorted(set(kb_fields) & known.taken)
    if repeated:
        idea.problems.append(f"{known.user_of(repeated)} already uses {', '.join(repeated)}")
    if node is not None and is_blend(node):
        idea.problems.append("a blend: each signal is tested alone first, then blended")
    if node is not None:
        _compare(idea, node, kb, known)
    if not raw.position:
        idea.notes.append("does not say which stocks it buys and which it shorts")
    if node is not None:
        if not (
            isinstance(node, Call)
            and node.name == "group_neutralize"
            and node.args
            and isinstance(node.args[0], Call)
            and node.args[0].name in {"rank", "group_rank"}
        ):
            idea.notes.append("does not end in group_neutralize(rank(x), group)")
        terms = signal_terms(node)
        if any(
            isinstance(t, BinOp) and t.op == "*" and _has_rank(t.left) and _has_rank(t.right)
            for t in terms
        ):
            idea.notes.append("multiplies ranked signals: test each one alone instead")
        if not re.search(r"group_neutralize\(", result.inlined or ""):
            idea.notes.append("no group_neutralize: neutralization must be in the code")
        if kb_fields and all(kb.fields[f].dataset in PRICE_VOLUME_DATASETS for f in kb_fields):
            idea.notes.append("price-volume only: check it is not plain mean reversion")
    heavy = [f for f in kb_fields if usage[f] >= HEAVY_USE]
    if heavy:
        idea.notes.append(f"uses heavily used fields: {', '.join(heavy)} (self-correlation risk)")
    return idea


TURNED = "the formula was turned round before the test, because it did the opposite of its text"


def _parse_ideas(data: Any) -> tuple[list[IdeaOut], list[str], list[Any]]:
    """(ideas, error lines, the items the errors are about)."""
    items = data.get("ideas", []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        return [], ["reply has no list of ideas"], []
    ideas, errors, broken = [], [], []
    for i, item in enumerate(items, 1):
        try:
            ideas.append(IdeaOut.model_validate(item))
        except ValidationError as exc:
            what = ", ".join(sorted({str(e["loc"][0]) for e in exc.errors() if e["loc"]}))
            errors.append(f"idea {i}: invalid ({what or 'the item'} missing or wrong)")
            broken.append(item)
    return ideas, errors, broken


def saved_intuition(raw: IdeaOut) -> str:
    return raw.economic_intuition + (POSITION + raw.position if raw.position else "")


def keep_dropped(store: Store, round_id: str, model: str | None, idea: GeneratedIdea) -> None:
    reasons = idea.problems
    if idea.duplicate_of:
        reasons = [f"the same code is already alpha #{idea.duplicate_of}"]
    store.add_dropped(
        round_id=round_id,
        model=model,
        family=idea.family,
        dataset=idea.dataset,
        expression=idea.lint.inlined or idea.idea.expression,
        intuition=saved_intuition(idea.idea),
        reasons=reasons,
    )


def was_outranked(reasons: Sequence[str]) -> bool:
    """A dropped idea that had passed every check."""
    marks = (OUTRANKED, SET_ASIDE, SAME_FORM, f"already {MAX_PER_DATASET} ideas")
    return any(r.startswith(marks) for r in reasons)


def _choose(
    ideas: list[GeneratedIdea],
    n: int,
    kb: KnowledgeBase,
    known: Known,
    mix: Mix | None = None,
) -> list[GeneratedIdea]:
    """The best ``n`` of the ideas that passed the checks, best first; the others are marked.
    With a ``mix`` at least one of them explores, if one that explores passed."""
    fit: list[Candidate] = []
    asked: list[tuple[set[str], str]] = []
    for i, idea in enumerate(ideas):
        if idea.kept and not idea.duplicate_of:
            node, _ = resolve(parse(idea.lint.inlined))
            points = score(node, idea.fields, kb, known.context)
            idea.why, idea.against = points.good, [*idea.against, *points.bad]
            if fast := too_fast(node, kb):
                idea.problems.append(f"{SET_ASIDE}: {fast}")
                idea.outranked = True
                continue
            kinds, datasets = kinds_of(idea.fields, kb), datasets_used(idea.fields, kb)
            fit.append(Candidate(i, points, kinds, datasets, form_of(node)))
            asked.append((datasets, form_name(node)))

    def full(i: int, datasets: list[str]) -> None:
        ideas[i].problems.append(
            f"already {MAX_PER_DATASET} ideas on dataset {', '.join(datasets)} in this round"
            if datasets
            else SAME_FORM
        )
        ideas[i].outranked = True

    first = None
    if mix is not None:
        order = [k for k, c in enumerate(fit) if not ideas[c.index].single]
        if any(i.stock_id for i in ideas):  # more ideas than slots: the best ones fill them
            order.sort(key=lambda k: -fit[k].score.points)
        for k, kind in zip(order, mix.kinds_of([asked[k] for k in order]), strict=True):
            ideas[fit[k].index].kind = kind
        for c in [c for c in fit if ideas[c.index].stock_id and not ideas[c.index].kind]:
            ideas[c.index].problems.append(NOT_NOW)
            fit.remove(c)
        if single := [c.index for c in fit if ideas[c.index].single]:
            first = single[0]
            ideas[first].kind = EXPLORING
        new = [c for c in fit if ideas[c.index].kind == EXPLORING]
        if (
            first is None
            and new
            and not {c.index for c in new} & set(pick(fit, n, MAX_PER_DATASET))
        ):
            first = pick(new, 1, MAX_PER_DATASET)[0]
    chosen = pick(fit, n, MAX_PER_DATASET, full, first)
    for c in fit:
        if c.index not in chosen and ideas[c.index].kept:
            about = ideas[c.index].against
            ideas[c.index].problems.append(OUTRANKED + (f": {'; '.join(about)}" if about else ""))
            ideas[c.index].outranked = True
    for i in chosen:
        about = [REASONS[ideas[i].kind]] if ideas[i].kind else []
        if ideas[i].single:
            about = [f"{ONE_TEST}: {ideas[i].theme}"]
        if ideas[i].stock_id:
            about.append(f"from the stock, written by {ideas[i].wrote} {ideas[i].age}")
        ideas[i].why = [*about, *ideas[i].why]
    return [ideas[i] for i in chosen]


@dataclass
class Desk:
    """All that a round of ideas is planned, written and checked with."""

    kb: KnowledgeBase
    store: Store
    plan: RoundPlan
    known: Known
    usage: Counter[str]
    names: dict[str, str]  # the themes, by their name in small letters
    asked: int
    system: str
    prompt: str
    single: GeneratedIdea | None = None  # the one test of a new reason in this round
    round_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])


def open_desk(
    kb: KnowledgeBase,
    store: Store,
    hurdles: Hurdles,
    *,
    n: int = 5,
    family: str | None = None,
    themes: Sequence[Theme] = (),
    families: Families | None = None,
    used_up: Families | None = None,
    same: Families | None = None,
    mix: Callable[[RoundPlan, list[str]], Mix] | None = None,
    in_stock: Collection[str] = (),
    one_tests: Sequence[tuple[str, str]] = (),
    usable: Collection[int] = (),
) -> Desk:
    """``in_stock``: the fields of ideas that wait in the stock; they count as used once more.
    ``one_tests``: (theme, expression) of themes that are tested once, as written, and never given
    to a model.
    ``usable``: failed ideas that a blend can use, which do not count as dead."""
    if family is not None and family not in FAMILIES:
        raise ValueError(f"unknown family '{family}': choose from {', '.join(FAMILIES)}")
    once = run_once(store, kb, hurdles.one_tests)
    done = {name.casefold() for name in once.values()}
    listed = {name.casefold() for name, _ in [*hurdles.one_tests, *one_tests]}
    for t in themes:
        t.tried = t.tried or t.name.casefold() in done
        t.single = t.name.casefold() in listed
    memory = Memory.load(store, kb, hurdles, usable)
    usage = field_usage(store.alphas(), kb)
    usage.update(in_stock)
    known = Known.load(store, kb, families or {}, used_up, same)
    for name, code in [*hurdles.one_tests, *one_tests]:
        if lint(code, kb).ast_hash:
            known.once[either_way(resolve(parse(code))[0], kb)] = name
    taken, related = known.taken, known.related
    names = {t.name.casefold(): t.name for t in themes}
    per_family = Counter(o.idea.family for o in memory.outcomes if o.idea)
    asked = max(n, CANDIDATES)
    offered = select_fields(kb, usage, taken)
    datasets = [d for d, f in offered.items() if len(f) >= MIN_FIELDS] or list(offered)
    plan = plan_round(memory, asked, family=family, ideas_per_family=per_family, datasets=datasets)
    fresh, single = [d for d in datasets if d not in plan.exhausted_datasets], None
    if mix is not None and family is None and fresh:
        plan.reopened = untried_fields(store, kb, memory, known, plan.exhausted_datasets)
        plan.mix, plan.switched = mix(plan, fresh), "scores"
        plan.slots = plan.mix.to_slots()
        plan.notes += plan.mix.notes
        close_themes(
            themes, kb, plan.exhausted_datasets, [f for fs in plan.reopened.values() for f in fs]
        )
        plan.closed_themes = [t.name for t in themes if t.closed and not t.tried]
        single = _single_test(one_tests, themes, plan, kb, usage, known)
        asked_for = {s.dataset for s in plan.slots}
        plan.reopened = {d: f for d, f in plan.reopened.items() if d in asked_for}
    plan.closing = {
        d: s.why(untried=d in plan.reopened)
        for d, s in sorted(memory.streaks().items())
        if s.dead or s.usable is not None
    }
    if ready := sorted(store.ready()):
        who = " and ".join(f"#{a}" for a in ready)
        plan.notes.append(
            f"{who} passed BRAIN's check and is ready to submit, so its data is avoided too"
            if len(ready) == 1
            else f"{who} passed BRAIN's check and are ready to submit, so their data is avoided"
        )
    if taken and not known.families:
        plan.notes.append(NO_FAMILIES)
    blocks = building_blocks(store, memory, kb, skip=once)
    system, prompt = build_prompt(
        kb,
        hurdles,
        memory,
        plan,
        usage,
        blocks,
        themes,
        taken,
        related,
        learned=lessons(store, kb, hurdles, is_single_signal),
        used_up=known.used_up,
        keep=n,
    )
    return Desk(kb, store, plan, known, usage, names, asked, system, prompt, single)


def run_once(
    store: Store, kb: KnowledgeBase, one_tests: Sequence[tuple[str, str]]
) -> dict[int, str]:
    """{alpha: theme} for the single tests that were run, by a round or by hand. Whatever came of
    one, its theme gets no other idea and the alpha no other version."""
    ran, out = {r.alpha_id for r in store.results()}, {}
    for name, code in one_tests:
        alpha = store.find_by_hash(lint(code, kb).ast_hash or "")
        if alpha is not None and alpha.id in ran:
            out[alpha.id] = name
    return out


def written_test(
    theme: Theme, code: str, kb: KnowledgeBase, usage: Counter[str], known: Known
) -> GeneratedIdea:
    """The user's own expression for a theme, with every check. For a round and for the page."""
    # one that cannot be read is told on the page by check_idea and must not stop the round
    mine = fields_in(resolve(parse(code))[0], kb) if lint(code, kb).ast_hash else set()
    found = dataset_of(mine, kb, None) if mine else None
    raw = IdeaOut(
        family=family_of(found or "") or "quality",
        expression=code,
        economic_intuition=theme.text,
        theme=theme.name,
    )
    # the same field in another measure is allowed here; BRAIN's own test decides if it is close
    idea = check_idea(raw, kb, usage, replace(known, taken=known.taken - mine, once={}))
    if used := sorted(mine & known.taken):
        idea.against.append(f"{known.user_of(used)} uses {', '.join(used)} in another way")
    idea.theme, idea.single = theme.name, True
    if idea.kept and (fast := too_fast(resolve(parse(idea.lint.inlined))[0], kb)):
        idea.problems.append(fast)
    return idea


def _single_test(
    one_tests: Sequence[tuple[str, str]],
    themes: Sequence[Theme],
    plan: RoundPlan,
    kb: KnowledgeBase,
    usage: Counter[str],
    known: Known,
) -> GeneratedIdea | None:
    """The first theme of the user's list that was never started, with the expression written down
    for it, whether its data is open or closed. It takes the place of the last idea that explores."""
    by_name = {t.name.casefold(): t for t in themes}
    places = [i for i, s in enumerate(plan.mix.slots) if s["kind"] == EXPLORING]
    for name, code in one_tests:
        theme = by_name.get(name.casefold())
        if theme is None:
            plan.mix.notes.append(f"No single test of '{name}': no theme has this name.")
            continue
        if not places or theme.tried or theme.alphas:
            continue
        idea = written_test(theme, code, kb, usage, known)
        if not idea.kept:
            why = "; ".join(idea.problems)
            plan.mix.notes.append(f"No single test of '{theme.name}': {why}.")
            continue
        form = form_name(resolve(parse(idea.lint.inlined))[0])
        given_up = plan.mix.slots[places[-1]]
        for rows, key, new in (
            (plan.mix.datasets, "dataset", idea.dataset),
            (plan.mix.forms, "form", form),
        ):
            for row in rows:
                change = (row["name"] == new) - (row["name"] == given_up[key])
                row["slots"] += change
                row["exploring"] += change
        plan.mix.slots[places[-1]] = {
            "dataset": idea.dataset,
            "form": form,
            "kind": EXPLORING,
            "family": idea.family,
            "theme": theme.name,
        }
        plan.slots = plan.mix.to_slots()
        plan.mix.notes.append(
            f"One of the exploring ideas is {ONE_TEST}: {theme.name}. It is never tested again."
        )
        return idea
    return None


def ask(
    client, desk: Desk, model: str | None, have: Sequence[GeneratedIdea] = ()
) -> tuple[list[GeneratedIdea], str, list[str]]:
    """(checked ideas, the model that wrote them, what happened). ``have``: ideas that are in the
    round already, which new ones may not repeat."""
    store, kb, known = desk.store, desk.kb, desk.known
    resp = client.generate_json(desk.prompt, system=desk.system, model=model, purpose="generate")
    raw_ideas, errors, broken = _parse_ideas(resp.data)
    for item, why in zip(broken, errors, strict=False):  # no items when there was no list
        code = item.get("expression") if isinstance(item, dict) else item
        store.add_dropped(
            round_id=desk.round_id, model=resp.model, expression=str(code or ""), reasons=[why]
        )
    for raw in raw_ideas[desk.asked :]:
        extra = check_idea(raw, kb, desk.usage, known)
        extra.problems.insert(0, f"the reply had more than the {desk.asked} ideas asked for")
        keep_dropped(store, desk.round_id, resp.model, extra)
    ideas = []
    seen = {i.lint.ast_hash for i in have}
    # one idea a round on fields that hold the same
    measures = {m for i in have for m in measures_of(i, known)}
    for raw in raw_ideas[: desk.asked]:
        idea = check_idea(raw, kb, desk.usage, known)
        idea.theme, idea.wrote = desk.names.get(raw.theme.casefold()), resp.model
        if idea.kept:
            if idea.lint.ast_hash in seen:
                idea.problems.append("the same code as another idea in this round")
            else:
                _find_saved(idea, store)
            seen.add(idea.lint.ast_hash)
            mine = measures_of(idea, known)
            if idea.kept and mine & measures:
                idea.problems.append(f"another idea in this round uses {min(mine & measures)} too")
            elif idea.kept:
                measures |= mine
        ideas.append(idea)
    return ideas, resp.model, [*resp.attempts, *errors]


def _find_saved(idea: GeneratedIdea, store: Store) -> None:
    if same := store.find_by_hash(idea.lint.ast_hash):
        idea.alpha_id = idea.duplicate_of = same.id
        idea.version = same.version


def measures_of(idea: GeneratedIdea, known: Known) -> set[str]:
    return {m for f in idea.fields if (m := family_name(f, known.same))}


def save_idea(store: Store, round_id: str, idea: GeneratedIdea) -> None:
    """Make it an alpha of the log."""
    alpha, _ = store.add_alpha(
        code_original=idea.turned_from or idea.idea.expression,
        code_inline=idea.lint.inlined,
        ast_hash=idea.lint.ast_hash,
        intuition=saved_intuition(idea.idea),
        change_note=f"generated ({idea.family}, round {round_id})"
        + (f"; {TURNED}" if idea.turned_from else "")
        + (f"; {ONE_TEST}: {idea.theme}" if idea.single else ""),
    )
    idea.alpha_id, idea.version = alpha.id, alpha.version
    store.add_idea(
        alpha.id,
        round_id=round_id,
        family=idea.family,
        dataset=idea.dataset,
        horizon=idea.horizon,
        fields=idea.fields,
        model=idea.wrote,
        theme=idea.theme,
        slot=idea.kind,
    )


def generate_round(
    client,
    kb: KnowledgeBase,
    store: Store,
    hurdles: Hurdles,
    *,
    n: int = 5,
    model: str | None = None,
    dry_run: bool = False,
    stock: Callable[[Desk], list[GeneratedIdea]] | None = None,
    enough: int = 0,
    **about,
) -> tuple[RoundResult, str, str]:
    """Run one round: ask for CANDIDATES ideas, check them and save the best ``n``. ``mix``
    chooses the slots from past results (adapt.py); without it, or for one family, all kinds of
    data get equal shares. ``about``: the rest of what open_desk takes. ``stock``: gives the
    stored ideas that fit this round (stock.py). With ``enough`` of them nobody is asked, and
    when no model answers, the round goes on with what is there.
    Returns (result, system prompt, user prompt)."""
    n = max(1, min(n, MAX_IDEAS))
    desk = open_desk(kb, store, hurdles, n=n, **about)
    plan, round_id = desk.plan, desk.round_id
    result = RoundResult(round_id, None, plan, [])
    if dry_run:
        return result, desk.system, desk.prompt

    single = [desk.single] if desk.single else []
    listed = {i.lint.ast_hash for i in single}
    waiting = [i for i in stock(desk) if i.lint.ast_hash not in listed] if stock else []
    result.from_stock = len(waiting)
    result.left_in_stock = len(store.stock()) - len(waiting) if stock else 0
    if not waiting or len(waiting) < enough:
        try:
            fresh, result.model, result.attempts = ask(client, desk, model, [*waiting, *single])
        except (LLMError, QuotaExceeded) as exc:
            if not waiting:
                raise
            result.no_answer = getattr(exc, "plain", None) or str(exc)
            fresh = []
        result.ideas = [*waiting, *fresh]
    else:
        result.ideas = waiting
    if desk.single:
        _find_saved(desk.single, store)
        result.ideas = [desk.single, *result.ideas]
    if plan.mix is not None:
        store.add_mix(round_id, plan.mix.to_dict())
    for idea in _choose(result.ideas, n, kb, desk.known, plan.mix):
        save_idea(store, round_id, idea)
        if idea.stock_id:
            store.close_stock(idea.stock_id, alpha_id=idea.alpha_id)
    # what was not chosen from the stock stays there
    result.ideas = [i for i in result.ideas if i.kept or not i.stock_id]
    for idea in result.ideas:
        if not idea.kept or idea.duplicate_of:
            keep_dropped(store, round_id, idea.wrote, idea)
    return result, desk.system, desk.prompt
