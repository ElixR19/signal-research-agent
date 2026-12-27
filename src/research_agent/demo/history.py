"""A made-up past for the demo: two rounds of ideas, their results, and a few blends."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from sqlalchemy import text

from research_agent.brain.mapping import result_from_alpha
from research_agent.demo.world import BY_NAME, KNOWLEDGE, DemoBrain, blend, expression
from research_agent.evaluate import evaluate
from research_agent.hurdles import Hurdles
from research_agent.knowledge import KnowledgeBase
from research_agent.lint import lint
from research_agent.profit import ProfitCache
from research_agent.store import Store

ROUNDS = {
    "demo-r1": (
        "demo_forecast_lift",
        "demo_cash_yield",
        "demo_target_gap",
        "demo_put_ratio",
        "demo_asset_yield",
    ),
    "demo-r2": (
        "demo_option_fear",
        "demo_lending_fee",
        "demo_headline_count",
        "demo_partner_count",
        "demo_review_score",
    ),
}
# (weight, field), and what happened after the run
BLENDS = (
    (((0.5, "demo_cash_yield"), (0.5, "demo_lending_fee")), "submitted"),
    (((0.5, "demo_lending_fee"), (0.5, "demo_review_score")), None),
    (((0.4, "demo_cash_yield"), (0.3, "demo_option_fear"), (0.3, "demo_forecast_lift")), None),
)
# only in the demo: these passed and wait; the first two are close to each other
WAITING = (
    (
        ((0.35, "demo_forecast_lift"), (0.4, "demo_cash_yield"), (0.25, "demo_review_score")),
        "ready",
    ),
    (((0.5, "demo_forecast_lift"), (0.3, "demo_review_score"), (0.2, "demo_lending_fee")), "ready"),
    (((0.3, "demo_forecast_lift"), (0.4, "demo_option_fear"), (0.3, "demo_lending_fee")), "ready"),
)
SCORES = ((3, 1000.0), (0, 1450.0))  # days ago, score; the submission lies in between
BETTER = "passed the checks, but others looked better"
DROPPED = (
    ("demo-r1", "demo_dividend_yield", "E001: forbidden operator 'ts_min'"),
    ("demo-r1", "demo_store_rent", "fields not in the knowledge base: demo_store_rent"),
    ("demo-r1", "demo_store_sound", "fields not in the knowledge base: demo_store_sound"),
    ("demo-r1", "demo_partner_count", f"{BETTER}: it would probably hardly trade"),
    ("demo-r2", "demo_review_count", "a blend: each signal is tested alone first, then blended"),
    ("demo-r2", "demo_asset_yield", "a submitted alpha already uses demo_cash_yield"),
    (
        "demo-r2",
        "demo_put_ratio",
        "the idea says it shorts high demo_put_ratio, but the code buys it",
    ),
    ("demo-r2", "demo_forecast_count", f"{BETTER}: its data covers fewer than half of the stocks"),
)
DAYS_AGO = {"demo-r1": 9, "demo-r2": 4}  # when the rounds were run; the blends came after them


def write_knowledge(root: Path) -> KnowledgeBase:
    folder = root / "private" / "knowledge"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "demo_fields.md").write_text(KNOWLEDGE, encoding="utf-8")
    return KnowledgeBase(folder).load()


def write_log(
    store: Store,
    cache: ProfitCache,
    kb: KnowledgeBase,
    brain: DemoBrain,
    waiting: bool = False,
) -> None:
    """Fill an empty log with results from the invented market. ``waiting``: also with alphas that
    wait to be submitted, and two scores."""

    def run(code: str, note: str, why: str) -> int:
        lr = lint(code, kb)
        alpha, _ = store.add_alpha(
            code_original=code,
            code_inline=lr.inlined,
            ast_hash=lr.ast_hash,
            intuition=why,
            change_note=note,
        )
        brain_id = brain.add(lr.inlined)
        data = brain.alpha(lr.inlined, brain_id)
        result = result_from_alpha(
            data,
            yearly=brain.yearly(lr.inlined),
            correlations=brain.correlations(lr.inlined),
        )
        raw = {"source": "BRAIN API", "brain_alpha_id": brain_id, "is": data["is"]}
        saved = json.dumps(raw, separators=(",", ":"))
        store.add_result(alpha.id, result, evaluate(result, Hurdles()).grade, raw_text=saved)
        cache.save(alpha.id, brain_id, brain.points(lr.inlined))
        return alpha.id

    for round_id, names in ROUNDS.items():
        for name in names:
            f = BY_NAME[name]
            why = f"{f.why}\nPosition: Buys {f.buys}; shorts {f.shorts}."
            alpha_id = run(expression(name), f"generated ({f.family}, round {round_id})", why)
            store.add_idea(
                alpha_id,
                round_id=round_id,
                family=f.family,
                dataset=f.dataset,
                horizon="medium",
                fields=[name],
                model="demo-model",
            )
    for round_id, name, reason in DROPPED:
        store.add_dropped(
            round_id=round_id,
            model="demo-model",
            family="quality",
            dataset=None,
            expression=expression(name, "ts_rank({}, 60)"),
            intuition="",
            reasons=[reason],
        )
    ids = {store.get(i.alpha_id).code_inline: i.alpha_id for i in store.ideas()}
    for parts, outcome in BLENDS + WAITING * waiting:
        single = [ids[lint(expression(name), kb).inlined] for _, name in parts]
        mix = ", ".join(f"{w:.0%} #{i}" for (w, _), i in zip(parts, single, strict=True))
        alpha_id = run(blend(*parts), f"blend: {mix}", "Two signals that move independently.")
        if outcome:
            store.add_submission(alpha_id, "passed")
        if outcome == "submitted":
            store.mark_submitted(alpha_id)
            brain.submitted.append(store.get(alpha_id).code_inline)
    for days, score in SCORES * waiting:
        store.note_score(date.today() - timedelta(days=days), score)
    _spread_over_days(store)


def _spread_over_days(store: Store) -> None:
    """Move the rows, all written a moment ago, to the days when they would have happened."""
    generated = {i.alpha_id: DAYS_AGO[i.round_id] for i in store.ideas()}
    with store.engine.begin() as db:

        def move(table: str, row_id: int, days: float) -> None:
            db.execute(
                text(f"UPDATE {table} SET created_at = datetime(created_at, :by) WHERE id = :id"),
                {"by": f"-{days} days", "id": row_id},
            )

        for alpha in store.alphas():
            days = generated.get(alpha.id, 2)
            move("alpha", alpha.id, days)
            for result in store.results_for(alpha.id):
                move("result", result.id, days)
        for (mark,) in db.execute(text("SELECT id FROM submittedmark")).all():
            move("submittedmark", mark, 2)
        for idea in store.ideas():
            move("idea", idea.id, generated[idea.alpha_id])
        for dropped in store.dropped(limit=1000):
            move("dropped", dropped.id, DAYS_AGO[dropped.round_id])
