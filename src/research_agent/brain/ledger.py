"""Local log of BRAIN simulations: SQLite at private/results/brain.db (gitignored).

It enforces two limits across every process on this machine (CLI and control panel):

* one simulation in flight at a time (a ``running`` row blocks a second start), and
* the daily cap: every started simulation counts, failed ones included, and the day
  resets at midnight UTC.

A research round (research.py) has two more: only one round is active at a time, and its own
cap of at most MAX_ROUND_SIMULATIONS. They are checked in the same transaction, so nothing on the
page can get past them.

Starting is one ``BEGIN IMMEDIATE`` transaction, so two processes cannot both pass the
check. A ``running`` row older than the stale limit (a crashed run) no longer blocks.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from research_agent.brain.limits import MAX_ROUND_SIMULATIONS

DB_NAME = "brain.db"
ROUND_STALE = 30.0  # seconds without a sign of life after which a round counts as cut off


class LedgerError(RuntimeError):
    pass


class CapReached(LedgerError):
    """The daily simulation cap is used up."""


class Busy(LedgerError):
    """Another simulation is already running."""


class RoundOver(LedgerError):
    """This research round is not active any more, or has used all of its runs."""


def utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).date().isoformat()


def next_utc_midnight(ts: float) -> datetime:
    tomorrow = datetime.fromtimestamp(ts, UTC).date() + timedelta(days=1)
    return datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=UTC)


@dataclass(frozen=True)
class Run:
    id: int
    day: str
    started: float
    finished: float | None
    alpha_id: int | None
    ast_hash: str | None
    status: str  # running / done / error
    brain_alpha_id: str | None
    sim_url: str | None
    error: str | None

    @property
    def elapsed(self) -> float | None:
        return None if self.finished is None else self.finished - self.started


class Ledger:
    def __init__(
        self,
        path: Path,
        *,
        clock: Callable[[], float] = time.time,
        stale_after: float = 75 * 60,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.clock = clock
        self.stale_after = stale_after
        with self._db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS runs ("
                " id INTEGER PRIMARY KEY, day TEXT NOT NULL, started REAL NOT NULL,"
                " finished REAL, alpha_id INTEGER, ast_hash TEXT, status TEXT NOT NULL,"
                " brain_alpha_id TEXT, sim_url TEXT, error TEXT)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS runs_day ON runs(day)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS rounds ("
                " id TEXT PRIMARY KEY, started REAL NOT NULL, beat REAL NOT NULL,"
                " status TEXT NOT NULL, max_runs INTEGER NOT NULL, state TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS round_runs ("
                " run_id INTEGER PRIMARY KEY, round_id TEXT NOT NULL)"
            )

    @classmethod
    def in_dir(cls, data_dir: Path, **kw) -> Ledger:
        return cls(data_dir / DB_NAME, **kw)

    @contextmanager
    def _db(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    # ---- limits -------------------------------------------------------------------
    def start(
        self, cap: int, *, alpha_id: int | None, ast_hash: str | None, round_id: str | None = None
    ) -> int:
        """Claim the single simulation slot and one unit of today's cap (and of the round's, for
        a run of a research round); returns the run id."""
        now = self.clock()
        day = utc_day(now)
        with self._db(immediate=True) as db:
            running = db.execute(
                "SELECT id, alpha_id FROM runs WHERE status = 'running' AND started > ?",
                (now - self.stale_after,),
            ).fetchone()
            if running:
                raise Busy(
                    f"simulation run {running[0]} (alpha #{running[1]}) is still running;"
                    " only one runs at a time"
                )
            (used,) = db.execute("SELECT COUNT(*) FROM runs WHERE day = ?", (day,)).fetchone()
            if used >= cap:
                raise CapReached(
                    f"daily cap reached: {used} of {cap} simulations used today (UTC); "
                    f"it resets at {next_utc_midnight(now):%Y-%m-%d %H:%M} UTC"
                )
            if round_id is not None:
                self._check_round(db, round_id)
            cur = db.execute(
                "INSERT INTO runs (day, started, alpha_id, ast_hash, status)"
                " VALUES (?, ?, ?, ?, 'running')",
                (day, now, alpha_id, ast_hash),
            )
            if round_id is not None:
                db.execute("INSERT INTO round_runs VALUES (?, ?)", (cur.lastrowid, round_id))
            return int(cur.lastrowid)

    @staticmethod
    def _check_round(db: sqlite3.Connection, round_id: str) -> None:
        row = db.execute("SELECT status, max_runs FROM rounds WHERE id = ?", (round_id,)).fetchone()
        if row is None or row[0] != "running":
            raise RoundOver("this research round is not active any more")
        (used,) = db.execute(
            "SELECT COUNT(*) FROM round_runs WHERE round_id = ?", (round_id,)
        ).fetchone()
        if used >= min(row[1], MAX_ROUND_SIMULATIONS):
            raise RoundOver(f"this research round has used all of its {used} runs")

    # ---- research rounds ----------------------------------------------------------
    def begin_round(self, round_id: str, max_runs: int, state: str = "{}") -> None:
        """Make this the one active round. Raises Busy while another one is active."""
        now = self.clock()
        with self._db(immediate=True) as db:
            row = db.execute(
                "SELECT id FROM rounds WHERE status = 'running' AND beat > ?", (now - ROUND_STALE,)
            ).fetchone()
            if row:
                raise Busy("a research round is already running")
            db.execute("UPDATE rounds SET status = 'interrupted' WHERE status = 'running'")
            db.execute(
                "INSERT INTO rounds VALUES (?, ?, ?, 'running', ?, ?)",
                (round_id, now, now, min(max(max_runs, 0), MAX_ROUND_SIMULATIONS), state),
            )

    def save_round(self, round_id: str, state: str, status: str = "running") -> bool:
        """Keep how far a round is; False when it was ended by someone else. A round that ended
        never becomes active again."""
        with self._db(immediate=True) as db:
            cur = db.execute(
                "UPDATE rounds SET state = ?, status = ?, beat = ?"
                " WHERE id = ? AND status = 'running'",
                (state, status, self.clock(), round_id),
            )
            return cur.rowcount == 1

    def beat_round(self, round_id: str) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE rounds SET beat = ? WHERE id = ? AND status = 'running'",
                (self.clock(), round_id),
            )

    def last_round(self) -> tuple[str, str, str] | None:
        """(id, status, state) of the newest round; without a sign of life it was cut off."""
        with self._db() as db:
            row = db.execute(
                "SELECT id, status, state, beat FROM rounds ORDER BY started DESC, rowid DESC"
            ).fetchone()
        if row is None:
            return None
        cut_off = row[1] == "running" and row[3] <= self.clock() - ROUND_STALE
        return row[0], "interrupted" if cut_off else row[1], row[2]

    def round_used(self, round_id: str) -> int:
        with self._db() as db:
            (n,) = db.execute(
                "SELECT COUNT(*) FROM round_runs WHERE round_id = ?", (round_id,)
            ).fetchone()
        return int(n)

    def set_sim_url(self, run_id: int, url: str) -> None:
        with self._db() as db:
            db.execute("UPDATE runs SET sim_url = ? WHERE id = ?", (url, run_id))

    def finish(
        self,
        run_id: int,
        *,
        ok: bool,
        brain_alpha_id: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE runs SET status = ?, finished = ?, brain_alpha_id = ?, error = ?"
                " WHERE id = ?",
                ("done" if ok else "error", self.clock(), brain_alpha_id, error, run_id),
            )

    # ---- queries ------------------------------------------------------------------
    def used_today(self) -> int:
        with self._db() as db:
            (n,) = db.execute(
                "SELECT COUNT(*) FROM runs WHERE day = ?", (utc_day(self.clock()),)
            ).fetchone()
        return int(n)

    def remaining(self, cap: int) -> int:
        return max(cap - self.used_today(), 0)

    def running(self) -> Run | None:
        with self._db() as db:
            row = db.execute(
                "SELECT * FROM runs WHERE status = 'running' AND started > ? ORDER BY id DESC",
                (self.clock() - self.stale_after,),
            ).fetchone()
        return Run(*row) if row else None

    def recent(self, limit: int = 20) -> list[Run]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [Run(*r) for r in rows]

    def next_reset(self) -> datetime:
        return next_utc_midnight(self.clock())
