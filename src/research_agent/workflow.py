"""Steps shared by the CLI and the local UI: record results, diagnose, read the log.

Nothing here talks to BRAIN; it only reads and writes the local SQLite log.
"""

from __future__ import annotations

from dataclasses import dataclass

from research_agent.datasets import PRICE_VOLUME_DATASETS
from research_agent.evaluate import Evaluation, evaluate
from research_agent.fixer import (
    FixPlan,
    fail_streaks,
    fields_of,
    propose_fixes,
    signal_of,
    written_by_fixer,
)
from research_agent.hurdles import Hurdles
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.lint import LintResult
from research_agent.lint.inliner import to_source
from research_agent.results import SimResult
from research_agent.store import PASTED, Alpha, Store

UNRELATED_SHARPE = 0.4  # a second signal worth blending in
UNRELATED_CORRELATION = 0.35  # and far enough from the alphas BRAIN compared it with


def lineage_evaluations(store: Store, alpha_id: int, hurdles: Hurdles) -> list[Evaluation]:
    """Evaluations of the latest result of every ancestor, v1 first."""
    out = []
    for parent in store.ancestors(alpha_id):
        past = store.latest_result(parent.id)
        if past is not None:
            out.append(evaluate(past, hurdles))
    return out


def origin_code(store: Store, alpha: Alpha) -> str | None:
    """Code of the newest version, up to ``alpha``, that the fixer did not write."""
    for a in reversed([*store.ancestors(alpha.id), alpha]):
        if not written_by_fixer(a.change_note):
            return a.code_inline
    return None


def unrelated_signal(store: Store, kb: KnowledgeBase, code: str) -> str | None:
    """The best tested signal in the log to blend in when ``code`` is too close to other alphas:
    from other datasets, positive on its own, and itself far from the alphas BRAIN compared it with."""

    def datasets(node) -> set[str] | None:
        records = [kb.get_field(f) for f in fields_of(node, kb)]
        if not records or any(r is None or not kb.can_offer(r.id) for r in records):
            return None
        return {r.dataset or "?" for r in records} - PRICE_VOLUME_DATASETS

    mine = datasets(signal_of(code)[0]) or set()
    best: tuple[float, str] | None = None
    for alpha in store.alphas():
        result = store.latest_result(alpha.id)
        if result is None or None in (result.sharpe, result.self_correlation):
            continue
        if result.sharpe < UNRELATED_SHARPE or result.self_correlation > UNRELATED_CORRELATION:
            continue
        core, balanced = signal_of(alpha.code_inline)
        other = datasets(core) if core is not None and balanced else None
        if other and not other & mine and (best is None or result.sharpe > best[0]):
            best = (result.sharpe, to_source(core))
    return best[1] if best else None


def diagnose(
    store: Store,
    kb: KnowledgeBase,
    lint_result: LintResult,
    evaluation: Evaluation,
    hurdles: Hurdles,
    *,
    version: int | None = None,
) -> tuple[int, FixPlan]:
    """Fix plan for linted code; earlier versions in its lineage pick the repair rung.

    Returns (version of the code, plan).
    """
    known = store.find_by_hash(lint_result.ast_hash) if lint_result.ast_hash else None
    if version is None:
        version = known.version if known else 1
    history = lineage_evaluations(store, known.id, hurdles) if known is not None else []
    streaks = fail_streaks([*history, evaluation])
    plan = propose_fixes(
        lint_result.inlined,
        evaluation,
        kb,
        version=version,
        hurdles=hurdles,
        streaks=streaks,
        unrelated=unrelated_signal(store, kb, lint_result.inlined)
        if evaluation.by_name("self_correlation").status == "fail"
        else None,
        origin=origin_code(store, known) if known is not None else None,
    )
    return version, plan


def save_pasted(
    store: Store,
    kb: KnowledgeBase,
    code: str,
    lint_result: LintResult,
    *,
    family: str | None = None,
    parent_id: int | None = None,
    change_note: str | None = None,
) -> tuple[Alpha, bool]:
    """Store code the user typed in, with its family (chosen, or inferred from its datasets) so
    that its results count for the generator. A next version keeps the family of its idea
    unless another one is chosen. Returns (alpha, already_existed)."""
    from research_agent.generate import describe_code

    alpha, existed = store.add_alpha(
        code_original=code,
        code_inline=lint_result.inlined,
        ast_hash=lint_result.ast_hash,
        parent_id=parent_id,
        change_note=change_note,
    )
    members = {a.id: a for a in store.alphas() if a.lineage_id == alpha.lineage_id}
    saved = [i for i in store.ideas() if i.alpha_id in members]
    if saved and (existed or not family or family == saved[-1].family):
        return alpha, existed  # the lineage already has this family
    first = members[min(members)]
    if not family and first.id != alpha.id:
        base = describe_code(first.code_inline, kb)
        if base and base["family"]:
            return alpha, existed  # inferred from the first version, see generate.annotate
    info = describe_code(lint_result.inlined, kb) or {}
    family = family or info.get("family")
    if family:
        store.add_idea(
            alpha.id,
            round_id=PASTED,
            family=family,
            dataset=info.get("dataset"),
            horizon=info.get("horizon"),
            fields=info.get("fields", []),
            model=None,
        )
    return alpha, existed


@dataclass
class Recorded:
    alpha: Alpha
    evaluation: Evaluation
    saved: bool


def record_result(
    store: Store,
    alpha_id: int,
    result: SimResult,
    hurdles: Hurdles,
    *,
    raw_text: str | None = None,
    save: bool = True,
) -> Recorded:
    """Grade a result against the hurdles and (optionally) attach it to an alpha."""
    alpha = store.get(alpha_id)
    if alpha is None:
        raise ValueError(f"alpha #{alpha_id} not found")
    ev = evaluate(result, hurdles)
    if save:
        store.add_result(alpha_id, result, ev.grade, raw_text=raw_text)
    return Recorded(alpha, ev, save)
