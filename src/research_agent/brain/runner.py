"""Run one stored alpha on BRAIN and file the result, shared by the CLI and the control panel.

Order of a run: lint (refuse errors) -> sign in if needed -> claim the single slot and one
unit of the daily cap in the ledger -> POST the simulation -> poll -> read the alpha ->
map, grade and store the result -> diagnose the next version. BRAIN's error messages are
surfaced unchanged; fields it calls invalid are added to the rejected list.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from research_agent.brain.client import (
    AuthError,
    BrainClient,
    BrainError,
    SimulationFailed,
)
from research_agent.brain.ledger import Ledger
from research_agent.brain.mapping import result_from_alpha
from research_agent.evaluate import Evaluation
from research_agent.fixer import FixPlan
from research_agent.hurdles import Hurdles
from research_agent.knowledge.kb import KnowledgeBase
from research_agent.knowledge.rejected import add_rejected, fields_in_error
from research_agent.lint import LintResult, lint
from research_agent.results import SimResult
from research_agent.settings import SimulationSettings
from research_agent.store import Store
from research_agent.workflow import diagnose, record_result

Progress = Callable[[str, float], None]  # (phase text, seconds since the run started)


class LintRefused(BrainError):
    def __init__(self, lint_result: LintResult) -> None:
        issues = "; ".join(f"{i.code}: {i.message}" for i in lint_result.errors)
        super().__init__(f"lint errors, not sent to BRAIN: {issues}")
        self.lint = lint_result


@dataclass
class RunOutcome:
    alpha_id: int
    ok: bool
    brain_alpha_id: str | None = None
    error: str | None = None
    result: SimResult | None = None
    evaluation: Evaluation | None = None
    plan: FixPlan | None = None
    rejected_fields: list[str] = field(default_factory=list)
    elapsed: float = 0.0
    run_id: int | None = None
    transient: bool = False  # a connection / server problem, not the expression's fault
    problem: str | None = None  # auth / rate / brain: what a research round stops on


def simulate_alpha(
    *,
    client: BrainClient,
    ledger: Ledger,
    store: Store,
    kb: KnowledgeBase,
    hurdles: Hurdles,
    alpha_id: int,
    cap: int,
    knowledge_dir: Path | None = None,
    settings: SimulationSettings | None = None,
    round_id: str | None = None,
    on_progress: Progress | None = None,
    clock: Callable[[], float] = time.time,
) -> RunOutcome:
    """Simulate one stored alpha. Raises LintRefused, CapReached, Busy, NotLoggedIn and
    AuthError before anything is sent; other problems come back as a failed RunOutcome."""
    alpha = store.get(alpha_id)
    if alpha is None:
        raise ValueError(f"alpha #{alpha_id} not found")
    lr = lint(alpha.code_inline, kb)
    if not lr.ok or not lr.inlined:
        raise LintRefused(lr)

    t0 = clock()

    def phase(text: str) -> None:
        if on_progress is not None:
            on_progress(text, clock() - t0)

    phase("signing in")
    client.rate_limited = False
    client.ensure_session()  # NotLoggedIn / AuthError / BiometricsRequired propagate
    run_id = ledger.start(cap, alpha_id=alpha_id, ast_hash=lr.ast_hash, round_id=round_id)
    out = RunOutcome(alpha_id=alpha_id, ok=False, run_id=run_id)
    try:
        phase("sending to BRAIN")
        payload = (settings or SimulationSettings()).to_payload(lr.inlined)
        url = client.start_simulation(payload)
        ledger.set_sim_url(run_id, url)

        def poll_progress(progress: float | None, _elapsed: float) -> None:
            phase("simulating" + (f" {progress:.0%}" if progress is not None else ""))

        phase("simulating")
        brain_id = client.wait_for_simulation(url, poll_progress)
        out.brain_alpha_id = brain_id
        phase("reading results")
        data = client.get_alpha(brain_id)
        yearly = client.yearly_stats(brain_id) if client.limits.fetch_yearly else None
        corr = None
        if client.limits.fetch_self_correlation:
            phase("checking self-correlation")
            corr = client.self_correlation(brain_id)
        result = result_from_alpha(data, yearly=yearly, correlations=corr)
        raw = json.dumps(
            {"source": "BRAIN API", "brain_alpha_id": brain_id, "is": data.get("is")},
            separators=(",", ":"),
        )
        rec = record_result(store, alpha_id, result, hurdles, raw_text=raw)
        out.result, out.evaluation, out.ok = result, rec.evaluation, True
        _, out.plan = diagnose(store, kb, lr, rec.evaluation, hurdles)
        ledger.finish(run_id, ok=True, brain_alpha_id=brain_id)
    except SimulationFailed as exc:
        out.error = exc.message
        if knowledge_dir is not None:
            fields = fields_in_error(exc.message)
            out.rejected_fields = fields
            if fields:
                add_rejected(knowledge_dir, fields, exc.message)
        out.problem = None if out.rejected_fields else "brain"
        ledger.finish(run_id, ok=False, brain_alpha_id=out.brain_alpha_id, error=out.error)
    except AuthError as exc:  # session lost mid-run and could not be renewed
        out.error, out.transient, out.problem = str(exc), True, "auth"
        ledger.finish(run_id, ok=False, error=out.error)
    except BrainError as exc:
        out.error, out.transient, out.problem = str(exc), True, "brain"
        ledger.finish(run_id, ok=False, brain_alpha_id=out.brain_alpha_id, error=out.error)
    except BaseException as exc:  # never leave the slot claimed
        ledger.finish(run_id, ok=False, error=f"interrupted: {type(exc).__name__}")
        raise
    if client.rate_limited and out.problem != "auth":  # also when only the extras were refused
        out.problem = "rate"
    out.elapsed = clock() - t0
    phase("done" if out.ok else "failed")
    return out
