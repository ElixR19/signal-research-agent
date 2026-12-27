"""How many stocks a field really covers, learned from the user's own runs.

The notes give a coverage per field, some of it rough or missing. BRAIN's reply to a run says how
many stocks the signal held, and that says two things about its fields:

- each of them covers at least that many, because a stock without one of the values drops out;
- when every other field of the signal held clearly more stocks in another run, the one that is
  left is what kept it down, so it covers about that many.

So a figure goes up after one run, but comes down only when a field is clearly to blame. The way a
formula uses a field matters too: a figure from the notes is only lowered after two different forms
of formula held too few. What the runs cannot tell apart stays as the notes have it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from research_agent.blends import logged_alphas
from research_agent.datasets import PRICE_VOLUME_DATASETS
from research_agent.forms import form_name
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.lint.grammar import BinOp, Call, Node, Unary, Var, children
from research_agent.ranking import GOOD_COVERAGE, too_fast
from research_agent.store import Store

MARGIN = 0.05  # differences below this say nothing
FORMS_TO_LOWER = 2
# Operators that give no value for a stock when their input has none. The others may fill the gap,
# so a signal can hold a stock that the field inside them does not cover.
PASS_GAPS_ON = frozenset(
    [
        "rank",
        "zscore",
        "scale",
        "group_rank",
        "group_neutralize",
        "group_zscore",
        "group_scale",
        "ts_rank",
        "ts_decay_linear",
        "ts_corr",
        "ts_std_dev",
        "ts_mean",
        "ts_sum",
        "ts_delta",
        "ts_arg_max",
        "ts_arg_min",
        "ts_zscore",
        "ts_scale",
        "ts_av_diff",
        "ts_regression",
        "ts_delay",
        "ts_product",
        "ts_quantile",
        "ts_covariance",
        "ts_backfill",
        "signed_power",
        "power",
        "log",
        "sqrt",
        "abs",
        "sign",
        "reverse",
        "inverse",
        "divide",
        "winsorize",
        "truncate",
        "hump",
        "vec_avg",
        "vec_sum",
        "bucket",
        "normalize",
        "quantile",
    ]
)


@dataclass(frozen=True)
class Learned:
    share: float  # of the universe
    noted: float | None  # what the notes say
    alpha: int  # the run that showed it


@dataclass(frozen=True)
class _Run:
    alpha: int
    share: float
    form: str
    fields: frozenset[str]  # a stock without a value for one of these is not held
    clear: bool  # nothing but its fields can have kept it down


def _needed(node: Node, kb: KnowledgeBase, sure: bool = True) -> dict[str, bool]:
    """{field: does a stock need a value for it?}"""
    if isinstance(node, Var):
        return {node.name: sure} if node.name in kb.fields else {}
    if isinstance(node, Call):
        inner, sure = node.args, sure and node.name in PASS_GAPS_ON
    else:
        inner = children(node)
        sure = sure and (isinstance(node, Unary) or isinstance(node, BinOp) and node.op in "+-*/^")
    out: dict[str, bool] = {}
    for child in inner:
        for name, needed in _needed(child, kb, sure).items():
            out[name] = out.get(name, False) or needed
    return out


def _runs(kb: KnowledgeBase, store: Store, universe: int) -> list[_Run]:
    out = []
    for a in logged_alphas(store).values():
        if a.single and a.usable and a.stocks:
            needed = _needed(a.core, kb)
            sure = frozenset(f for f, yes in needed.items() if yes)
            # news that is hardly smoothed holds few stocks because it comes and goes
            clear = len(sure) == len(needed) and too_fast(a.core, kb) is None
            share = min(a.stocks / universe, 1.0)
            out.append(_Run(a.id, share, form_name(a.core), sure, clear))
    return out


def learned_coverage(kb: KnowledgeBase, store: Store, universe: int) -> dict[str, Learned]:
    """{field: what the runs say}, only where that differs from the notes."""
    runs = _runs(kb, store, universe)
    best: dict[str, _Run] = {}
    for r in runs:
        for f in r.fields:
            if f not in best or r.share > best[f].share:
                best[f] = r

    def holds(f: str) -> float:
        return 1.0 if kb.fields[f].dataset in PRICE_VOLUME_DATASETS else best[f].share

    def to_blame(f: str, r: _Run) -> bool:
        return r.clear and all(holds(g) >= r.share + MARGIN for g in r.fields - {f})

    out = {}
    for f, r in best.items():
        noted = kb.fields[f].coverage
        if kb.fields[f].dataset in PRICE_VOLUME_DATASETS:
            continue
        if noted is None:
            # at least this many, which is only news when it is enough for every use
            told = r.share >= GOOD_COVERAGE or to_blame(f, r)
        elif r.share >= noted + MARGIN:
            told = True
        else:
            forms = {x.form for x in runs if f in x.fields and to_blame(f, x)}
            low = r.share <= noted - MARGIN and to_blame(f, r)
            told = low and len(forms) >= FORMS_TO_LOWER
        if told:
            out[f] = Learned(round(r.share, 2), noted, r.alpha)
    return out


def add_learned(kb: KnowledgeBase, store: Store, universe: int) -> KnowledgeBase:
    """Put what the runs say in the place of the notes, for everything that asks for a coverage."""
    kb.learned = learned_coverage(kb, store, universe)
    for f, x in kb.learned.items():
        kb.fields[f] = replace(kb.fields[f], coverage=x.share)
    return kb
