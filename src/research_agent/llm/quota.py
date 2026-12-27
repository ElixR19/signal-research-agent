"""Per-model LLM call log and limits: SQLite under private/ (gitignored).

* Daily budget per model; the day resets at midnight US Pacific, like the Gemini free tier.
* Requests per minute: ``wait_for_slot`` sleeps until a slot is free.
* Every request that is sent is counted, failed ones included: Google does not say whether an
  overload counts towards its limit.
* A model that Google does not offer, or that has no free requests left, is skipped that day.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")
DB_NAME = "llm_usage.db"
WINDOW = 60.0  # seconds
NONE_LEFT = "has no free requests left at Google today"
NOT_OFFERED = "is not offered by Google under this name"
LATER_COLUMNS = {"ended": "REAL", "error": "TEXT", "tokens_thought": "INTEGER"}


class QuotaExceeded(RuntimeError):
    """The local daily budget for a model is spent."""


@dataclass(frozen=True)
class Limits:
    daily: int
    rpm: int


@dataclass(frozen=True)
class UsageRow:
    model: str
    used: int
    budget: int
    remaining: int
    last_minute: int
    rpm: int
    errors: int
    skipped: str | None = None  # why it is not asked again today


def pacific_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, PACIFIC).date().isoformat()


def next_reset(ts: float) -> datetime:
    now = datetime.fromtimestamp(ts, PACIFIC)
    tomorrow = (now + timedelta(days=1)).date()
    return datetime(tomorrow.year, tomorrow.month, tomorrow.day, tzinfo=PACIFIC)


class QuotaTracker:
    def __init__(
        self,
        path: Path,
        limits: dict[str, Limits],
        *,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.limits = limits
        self.clock = clock
        self.sleep = sleep
        with self._db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS calls ("
                " id INTEGER PRIMARY KEY, model TEXT NOT NULL, day TEXT NOT NULL,"
                " ts REAL NOT NULL, status INTEGER, ok INTEGER NOT NULL,"
                " tokens_in INTEGER, tokens_out INTEGER, purpose TEXT)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS calls_model_day ON calls(model, day)")
            have = {row[1] for row in db.execute("PRAGMA table_info(calls)")}
            for name, kind in LATER_COLUMNS.items():
                if name not in have:
                    db.execute(f"ALTER TABLE calls ADD COLUMN {name} {kind}")

    @classmethod
    def in_dir(cls, data_dir: Path, limits: dict[str, Limits], **kw) -> QuotaTracker:
        return cls(data_dir / DB_NAME, limits, **kw)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        try:
            with conn:  # commit on success, roll back on error
                yield conn
        finally:
            conn.close()

    # ---- queries ------------------------------------------------------------------
    def limits_for(self, model: str) -> Limits:
        return self.limits.get(model, Limits(daily=0, rpm=1))

    def used_today(self, model: str) -> int:
        day = pacific_day(self.clock())
        with self._db() as db:
            (n,) = db.execute(
                "SELECT COUNT(*) FROM calls WHERE model = ? AND day = ?", (model, day)
            ).fetchone()
        return int(n)

    def remaining(self, model: str) -> int:
        return max(self.limits_for(model).daily - self.used_today(model), 0)

    def skipped(self, model: str) -> str | None:
        """Why Google will not answer for this model until the daily reset, if it said so."""
        day = pacific_day(self.clock())
        with self._db() as db:
            row = db.execute(
                "SELECT status FROM calls WHERE model = ? AND day = ?"
                " AND (status = 404 OR error LIKE ?) ORDER BY id DESC LIMIT 1",
                (model, day, f"{NONE_LEFT}%"),
            ).fetchone()
        return None if row is None else NOT_OFFERED if row[0] == 404 else NONE_LEFT

    def latest(self, count: int = 12) -> list[dict]:
        """Today's last requests, newest first."""
        names = ("model", "ts", "ended", "status", "ok", "error")
        with self._db() as db:
            rows = db.execute(
                f"SELECT {', '.join(names)} FROM calls WHERE day = ? ORDER BY id DESC LIMIT ?",
                (pacific_day(self.clock()), count),
            ).fetchall()
        return [dict(zip(names, row, strict=True)) for row in rows]

    def _recent(self, model: str) -> list[float]:
        since = self.clock() - WINDOW
        with self._db() as db:
            rows = db.execute(
                "SELECT ts FROM calls WHERE model = ? AND ts > ? ORDER BY ts", (model, since)
            ).fetchall()
        return [r[0] for r in rows]

    # ---- limits -------------------------------------------------------------------
    def check_budget(self, model: str) -> None:
        if self.remaining(model) <= 0:
            raise QuotaExceeded(
                f"daily budget for {model} is spent ({self.limits_for(model).daily}); "
                f"it resets at {next_reset(self.clock()):%Y-%m-%d %H:%M %Z}"
            )

    def wait_for_slot(self, model: str) -> float:
        """Sleep until another request fits in the model's RPM window; returns seconds waited."""
        rpm = max(self.limits_for(model).rpm, 1)
        waited = 0.0
        while True:
            recent = self._recent(model)
            if len(recent) < rpm:
                return waited
            delay = recent[len(recent) - rpm] + WINDOW - self.clock() + 0.05
            if delay <= 0:
                return waited
            self.sleep(delay)
            waited += delay

    def claim(self, model: str, purpose: str | None = None) -> int:
        """Count a request before it is sent, so that two at the same time, or one that is cut off
        when the program closes, never go past the limit. Returns its number for ``finish``."""
        ts, day = self.clock(), pacific_day(self.clock())
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            (used,) = db.execute(
                "SELECT COUNT(*) FROM calls WHERE model = ? AND day = ?", (model, day)
            ).fetchone()
            if used < self.limits_for(model).daily:
                return db.execute(
                    "INSERT INTO calls (model, day, ts, ok, purpose) VALUES (?, ?, ?, 1, ?)",
                    (model, day, ts, purpose),
                ).lastrowid
        self.check_budget(model)
        raise QuotaExceeded(f"daily budget for {model} is spent")

    def finish(
        self,
        call: int,
        *,
        status: int | None,
        ok: bool,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        tokens_thought: int | None = None,
        error: str | None = None,
    ) -> None:
        """What came of a claimed request."""
        with self._db() as db:
            db.execute(
                "UPDATE calls SET status = ?, ok = ?, tokens_in = ?, tokens_out = ?,"
                " tokens_thought = ?, error = ?, ended = ? WHERE id = ?",
                (status, int(ok), tokens_in, tokens_out, tokens_thought, error, self.clock(), call),
            )

    def record(
        self,
        model: str,
        *,
        status: int | None,
        ok: bool,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        purpose: str | None = None,
    ) -> None:
        ts = self.clock()
        with self._db() as db:
            db.execute(
                "INSERT INTO calls (model, day, ts, status, ok, tokens_in, tokens_out, purpose)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (model, pacific_day(ts), ts, status, int(ok), tokens_in, tokens_out, purpose),
            )

    def summary(self) -> list[UsageRow]:
        day = pacific_day(self.clock())
        since = self.clock() - WINDOW
        rows = []
        with self._db() as db:
            models = list(self.limits)
            extra = db.execute("SELECT DISTINCT model FROM calls WHERE day = ?", (day,)).fetchall()
            models += [m for (m,) in extra if m not in models]
            for model in models:
                used, errors = db.execute(
                    "SELECT COUNT(*), COALESCE(SUM(1 - ok), 0) FROM calls"
                    " WHERE model = ? AND day = ?",
                    (model, day),
                ).fetchone()
                (minute,) = db.execute(
                    "SELECT COUNT(*) FROM calls WHERE model = ? AND ts > ?", (model, since)
                ).fetchone()
                lim = self.limits_for(model)
                rows.append(
                    UsageRow(
                        model, used, lim.daily, max(lim.daily - used, 0), minute, lim.rpm, errors
                    )
                )
        return [replace(row, skipped=self.skipped(row.model)) for row in rows]
