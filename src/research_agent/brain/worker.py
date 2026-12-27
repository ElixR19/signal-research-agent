"""In-process queue for the control panel: jobs run strictly one after another on a single
background thread (the ledger also blocks a second simulation from any other process)."""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from research_agent.brain.runner import RunOutcome

ACTIVE = ("queued", "running")
KEEP = 50  # finished jobs kept for the queue view


@dataclass
class Job:
    id: int
    alpha_id: int
    status: str = "queued"  # queued / running / done / error / cancelled
    phase: str = "waiting"
    started_at: float | None = None
    finished_at: float | None = None
    brain_alpha_id: str | None = None
    error: str | None = None
    grade: str | None = None
    sharpe: float | None = None
    fitness: float | None = None
    turnover: float | None = None
    rejected_fields: list[str] = field(default_factory=list)
    round_id: str | None = None  # the research round it belongs to
    problem: str | None = None  # auth / rate / brain / limit / busy / refused / other

    def to_dict(self, now: float) -> dict:
        d = asdict(self)
        end = self.finished_at or now
        d["elapsed"] = None if self.started_at is None else round(end - self.started_at, 1)
        return d


RunJob = Callable[[Job, Callable[[str, float], None]], RunOutcome]


class SimulationQueue:
    def __init__(
        self,
        run_job: RunJob,
        *,
        clock: Callable[[], float] = time.time,
        autostart: bool = True,
        stop_after: int = 3,
    ) -> None:
        self.run_job = run_job
        self.stop_after = stop_after  # failed runs in a row before the rest is cancelled
        self._failures = 0
        self.clock = clock
        self.autostart = autostart
        self.jobs: list[Job] = []
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    # ---- queue ---------------------------------------------------------------------
    def enqueue(self, alpha_id: int, round_id: str | None = None) -> tuple[Job, bool]:
        """Queue an alpha; returns (job, created). An alpha already queued or running is
        not queued twice."""
        with self._lock:
            for job in self.jobs:
                if job.alpha_id == alpha_id and job.status in ACTIVE:
                    return job, False
            job = Job(id=next(self._ids), alpha_id=alpha_id, round_id=round_id)
            self.jobs.append(job)
            self._trim()
        if self.autostart:
            self._ensure_thread()
        return job, True

    def cancel(self, job_id: int) -> bool:
        """Cancel a job that has not started (a running simulation is left to finish)."""
        with self._lock:
            for job in self.jobs:
                if job.id == job_id and job.status == "queued":
                    job.status, job.phase, job.finished_at = "cancelled", "cancelled", self.clock()
                    return True
        return False

    def cancel_waiting(self) -> int:
        """Cancel every job that has not started; returns how many."""
        with self._lock:
            ids = [j.id for j in self.jobs if j.status == "queued"]
        return sum(self.cancel(i) for i in ids)

    def waiting(self) -> int:
        with self._lock:
            return sum(1 for j in self.jobs if j.status == "queued")

    def active_alphas(self) -> set[int]:
        with self._lock:
            return {j.alpha_id for j in self.jobs if j.status in ACTIVE}

    def pending(self) -> int:
        with self._lock:
            return sum(1 for j in self.jobs if j.status in ACTIVE)

    def snapshot(self) -> list[dict]:
        now = self.clock()
        with self._lock:
            return [j.to_dict(now) for j in reversed(self.jobs)]

    def _trim(self) -> None:
        done = [j for j in self.jobs if j.status not in ACTIVE]
        for j in done[: max(len(done) - KEEP, 0)]:
            self.jobs.remove(j)

    def _next(self) -> Job | None:
        with self._lock:
            for job in self.jobs:
                if job.status == "queued":
                    job.status, job.started_at, job.phase = "running", self.clock(), "starting"
                    return job
        return None

    # ---- running -------------------------------------------------------------------
    def run_pending(self) -> None:
        """Run every queued job, one after another, on the calling thread."""
        while (job := self._next()) is not None:
            self._run(job)

    def _run(self, job: Job) -> None:
        def progress(phase: str, _elapsed: float) -> None:
            job.phase = phase

        try:
            out = self.run_job(job, progress)
        except Exception as exc:  # noqa: BLE001  refused before sending: lint, cap, login...
            job.problem = _problem_of(exc)
            job.status, job.error, job.phase = "error", str(exc), "not sent"
            if _stops_queue(exc):
                self._cancel_rest(f"not run: {exc}")
        else:
            job.brain_alpha_id = out.brain_alpha_id
            job.rejected_fields, job.problem = out.rejected_fields, out.problem
            if out.ok:
                job.status, job.phase = "done", "done"
                job.grade = out.evaluation.grade if out.evaluation else None
                if out.result is not None:
                    job.sharpe = out.result.sharpe
                    job.fitness = out.result.fitness
                    job.turnover = out.result.turnover
                self._failures = 0
            else:
                job.status, job.error, job.phase = "error", out.error, "failed"
                if out.transient:
                    self._failures += 1
                    if self._failures >= self.stop_after:
                        self._failures = 0
                        self._cancel_rest(
                            f"not run: {self.stop_after} failed runs in a row, try again later"
                        )
        job.finished_at = self.clock()

    def _cancel_rest(self, reason: str) -> None:
        with self._lock:
            for j in self.jobs:
                if j.status == "queued":
                    j.status, j.phase, j.error = "cancelled", "cancelled", reason
                    j.finished_at = self.clock()

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, name="brain-sim", daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while True:
            job = self._next()
            if job is None:
                with self._lock:
                    if not any(j.status == "queued" for j in self.jobs):
                        self._thread = None
                        return
                continue
            self._run(job)


def _problem_of(exc: Exception) -> str:
    """Why a run was not sent, for a research round."""
    from research_agent.brain.client import AuthError, BrainError, NotLoggedIn, TooManyErrors
    from research_agent.brain.ledger import Busy, CapReached, RoundOver
    from research_agent.brain.runner import LintRefused

    for kind, name in (
        (AuthError | NotLoggedIn, "auth"),
        (CapReached | RoundOver, "limit"),
        (Busy, "busy"),
        (LintRefused, "refused"),
    ):
        if isinstance(exc, kind):
            return name
    if isinstance(exc, TooManyErrors) and exc.rate_limited:
        return "rate"
    return "brain" if isinstance(exc, BrainError) else "other"


def _stops_queue(exc: Exception) -> bool:
    """Errors that would hit every later job too (cap, login), unlike a lint refusal."""
    from research_agent.brain.client import AuthError, NotLoggedIn
    from research_agent.brain.ledger import CapReached

    return isinstance(exc, CapReached | AuthError | NotLoggedIn)
