"""Profit history: the daily profit of the user's OWN logged alphas, read from BRAIN once and
kept under private/ for good. Blends are estimated from it (see blends.py).

Only alphas in the local log are ever asked for: callers pass alpha numbers, never BRAIN ids.
The reply's shape comes from community clients, not from official documentation, so anything
unexpected stops the download with a clear message instead of being guessed at.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from research_agent.brain.client import (
    AuthError,
    BrainClient,
    BrainError,
    NotLoggedIn,
    TooManyErrors,
)
from research_agent.brain.mapping import records
from research_agent.store import Store

FOLDER = "pnl"
MIN_SPACING = 5.0  # seconds between two requests
MIN_DAYS = 250
TRADING_DAYS = 252
SHARPE_TOLERANCE = 0.15  # the saved history must reproduce BRAIN's own Sharpe this closely


class HistoryError(ValueError):
    """The reply is not a daily profit table we understand."""


def sharpe_of(values: list[float]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean / math.sqrt(var) * math.sqrt(TRADING_DAYS) if var > 0 else None


# ---- which alphas --------------------------------------------------------------------------
def own_runs(store: Store) -> dict[int, tuple[str, float | None]]:
    """{alpha number: (its own BRAIN id, that run's Sharpe)}, latest run through BRAIN's API."""
    out: dict[int, tuple[str, float | None]] = {}
    for row in store.results():
        if (row.raw_text or "").startswith('{"source":"BRAIN API"'):
            brain_id = json.loads(row.raw_text).get("brain_alpha_id")
            if brain_id and re.fullmatch(r"[A-Za-z0-9_\-]+", str(brain_id)):
                out[row.alpha_id] = str(brain_id), json.loads(row.parsed).get("sharpe")
    return out


def brain_ids(store: Store) -> dict[int, str]:
    return {alpha_id: run[0] for alpha_id, run in own_runs(store).items()}


# ---- reading the reply ---------------------------------------------------------------------
def parse_pnl(data: Any) -> list[tuple[str, float]]:
    """[(day, value)] sorted by day, or HistoryError saying what was different."""
    rows = records(data)
    if not rows:
        shape = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise HistoryError(f"BRAIN's profit reply has no table we can read (it has: {shape})")
    if "date" not in rows[0] or "pnl" not in rows[0]:
        raise HistoryError(
            "BRAIN's profit table should have the columns date and pnl, but it has: "
            + ", ".join(sorted(rows[0]))
        )
    points: dict[str, float] = {}
    for row in rows:
        if row.get("pnl") is None:
            continue
        try:
            day, value = date.fromisoformat(str(row["date"])[:10]), float(row["pnl"])
        except (TypeError, ValueError):
            raise HistoryError(
                f"BRAIN's profit table has a row we cannot read: {str(row)[:80]}"
            ) from None
        if math.isfinite(value):
            points[day.isoformat()] = value
    if len(points) < MIN_DAYS:
        raise HistoryError(f"BRAIN's profit table is too short: {len(points)} days")
    return sorted(points.items())


@dataclass
class DailyProfit:
    days: dict[str, float]  # day -> that day's profit
    kind: str  # cumulative / daily: what BRAIN sent
    sharpe: float  # from the history itself


def to_daily(points: list[tuple[str, float]], known_sharpe: float | None) -> DailyProfit:
    """Daily profits from a running total or from daily numbers, whichever gives BRAIN's own
    Sharpe. If neither does, the numbers are not what we think, and are not used."""
    values = [v for _, v in points]
    steps = {points[i][0]: values[i] - values[i - 1] for i in range(1, len(points))}
    options = [("cumulative", steps), ("daily", dict(points))]
    found = [
        DailyProfit(days, kind, s)
        for kind, days in options
        if (s := sharpe_of(list(days.values()))) is not None
    ]
    if known_sharpe is None or not found:
        raise HistoryError("cannot be checked against a Sharpe from BRAIN")
    best = min(found, key=lambda d: abs(d.sharpe - known_sharpe))
    if abs(best.sharpe - known_sharpe) > SHARPE_TOLERANCE:
        raise HistoryError(
            f"gives Sharpe {best.sharpe:.2f}, but BRAIN says {known_sharpe:.2f}, so it is not used"
        )
    return best


# ---- the cache -----------------------------------------------------------------------------
class ProfitCache:
    """One file per alpha; a saved history is never asked for again."""

    def __init__(self, data_dir: Path) -> None:
        self.folder = data_dir / FOLDER

    def _path(self, alpha_id: int, brain_id: str) -> Path:
        return self.folder / f"{int(alpha_id)}-{brain_id}.json"

    def has(self, alpha_id: int, brain_id: str) -> bool:
        return self._path(alpha_id, brain_id).is_file()

    def save(self, alpha_id: int, brain_id: str, points: list[tuple[str, float]]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(alpha_id, brain_id)
        tmp = path.with_suffix(".tmp")
        saved = {"brain_alpha_id": brain_id, "fetched": datetime.now(UTC).isoformat()}
        tmp.write_text(json.dumps({**saved, "points": points}), encoding="utf-8")
        os.replace(tmp, path)

    def points(self, alpha_id: int, brain_id: str) -> list[tuple[str, float]] | None:
        try:
            data = json.loads(self._path(alpha_id, brain_id).read_text(encoding="utf-8"))
            return [(str(d), float(v)) for d, v in data["points"]]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def stamp(self) -> tuple[int, float]:
        """Changes when a history is added (for callers that keep results)."""
        files = list(self.folder.glob("*.json")) if self.folder.is_dir() else []
        return len(files), max((f.stat().st_mtime for f in files), default=0.0)


def daily_profits(
    store: Store, cache: ProfitCache
) -> tuple[dict[int, DailyProfit], dict[int, str]]:
    """({alpha number: daily profit}, {alpha number: why its saved history is not used})."""
    good: dict[int, DailyProfit] = {}
    bad: dict[int, str] = {}
    for alpha_id, (brain_id, sharpe) in own_runs(store).items():
        if not cache.has(alpha_id, brain_id):
            continue
        points = cache.points(alpha_id, brain_id)
        if points is None:
            bad[alpha_id] = "the saved file cannot be read"
            continue
        try:
            good[alpha_id] = to_daily(points, sharpe)
        except HistoryError as exc:
            bad[alpha_id] = str(exc)
    return good, bad


def _problem_of(exc: Exception) -> str:
    if isinstance(exc, HistoryError):
        return "format"
    if isinstance(exc, AuthError | NotLoggedIn):
        return "auth"
    if isinstance(exc, TooManyErrors) and exc.rate_limited:
        return "rate"
    return "brain" if isinstance(exc, BrainError) else "other"


# ---- downloading ---------------------------------------------------------------------------
@dataclass
class HistoryDownload:
    """Fetches the missing histories one after another. Started by the user's click only."""

    make_client: Callable[[], BrainClient]
    busy: Callable[[], bool] = lambda: False  # a simulation is running somewhere else
    lock: threading.Lock = field(default_factory=threading.Lock)  # shared with simulations
    status: str = "idle"  # idle / running / done / stopped / error
    message: str = ""
    total: int = 0
    done: int = 0
    problem: str | None = None  # auth / rate / brain / format / other, with status "error"
    started: float | None = None
    failed: set[int] = field(default_factory=set)  # tried last next time
    _stop: bool = False

    def missing(self, store: Store, cache: ProfitCache) -> list[tuple[int, str]]:
        todo = [(a, b) for a, b in brain_ids(store).items() if not cache.has(a, b)]
        return sorted(todo, key=lambda x: (x[0] in self.failed, x[0]))

    def begin(
        self,
        store: Store,
        cache: ProfitCache,
        *,
        only: set[int] | None = None,
        background: bool = True,
    ) -> bool:
        """False when BRAIN is already being used or nothing is missing. ``only``: just these."""
        todo = [x for x in self.missing(store, cache) if only is None or x[0] in only]
        if not todo or not self.lock.acquire(blocking=False):
            return False
        self.status, self.message, self.problem = "running", "", None
        self.total, self.done, self._stop = len(todo), 0, False
        self.started = time.time()
        if background:
            args = (todo, cache)
            threading.Thread(target=self._run, args=args, name="profit", daemon=True).start()
        else:
            self._run(todo, cache)
        return True

    def stop(self) -> None:
        self._stop = True

    def _run(self, todo: list[tuple[int, str]], cache: ProfitCache) -> None:
        client, alpha_id = None, None
        try:
            client = self.make_client()
            client.prompt = None
            client.ensure_session()
            for i, (alpha_id, brain_id) in enumerate(todo):
                if i:
                    client.sleep(max(MIN_SPACING, client.limits.poll_seconds))
                if self._stop:
                    self.status = "stopped"
                    self.message = f"Stopped. {self.done} of {self.total} saved."
                    return
                if self.busy():
                    raise BrainError("a simulation started somewhere else")
                cache.save(alpha_id, brain_id, parse_pnl(client.pnl(brain_id)))
                self.failed.discard(alpha_id)
                self.done += 1
            self.status, self.message = "done", f"All {self.total} saved."
        except Exception as exc:  # noqa: BLE001  stop at the first problem, keep what is saved
            if alpha_id is not None:
                self.failed.add(alpha_id)
            where = f" at alpha #{alpha_id}" if alpha_id is not None else ""
            known = isinstance(exc, BrainError | HistoryError)
            why = str(exc) if known else f"unexpected problem ({type(exc).__name__})"
            self.status, self.problem = "error", _problem_of(exc)
            self.message = f"Stopped{where}: {why}. {self.done} of {self.total} saved."
        finally:
            if client is not None:
                client.close()
            self.lock.release()

    def snapshot(self) -> dict:
        return {k: getattr(self, k) for k in ("status", "message", "total", "done")}
