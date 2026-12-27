"""Hard limits for talking to BRAIN, and the private file that may only tighten them.

No published limit for programs is known, so the ceilings below are this project's own and meant to
keep the load on the server low. ``private/brain.toml`` can lower them (fewer
simulations, slower polling, fewer retries) but never raise them: a value past a ceiling
is clamped back to it.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict

PRIVATE_PATH = Path("private") / "brain.toml"

# Ceilings (the most the code will ever do).
MAX_IN_FLIGHT = 1  # simulations running at once; not configurable
MAX_DAILY_SIMULATIONS = 50  # per UTC day
MIN_POLL_SECONDS = 5.0  # never poll a simulation faster than this
MAX_RETRIES = 3  # per request, on 429 / 5xx / network errors
MAX_ROUND_SIMULATIONS = 10  # per research round (one click), never more
MAX_CONSECUTIVE_ERRORS = 3  # a round stops after this many failed runs in a row
MAX_SIMULATION_MINUTES = 60  # give up waiting for one simulation after this
MIN_BACKOFF_SECONDS = 10.0  # first wait after a 429 / 5xx (doubles each retry)
MAX_BACKOFF_SECONDS = 300.0


class BrainLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    daily_cap: int = MAX_DAILY_SIMULATIONS
    poll_seconds: float = MIN_POLL_SECONDS
    max_retries: int = MAX_RETRIES
    max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS
    simulation_timeout_minutes: int = 45
    backoff_seconds: float = MIN_BACKOFF_SECONDS
    fetch_yearly: bool = True  # one extra GET per simulation (yearly Sharpe table)
    fetch_self_correlation: bool = True  # one extra GET (polled) per simulation

    @property
    def in_flight(self) -> int:
        return MAX_IN_FLIGHT

    def clamped(self) -> BrainLimits:
        """The same limits with every value pulled back inside the ceilings."""
        return BrainLimits(
            daily_cap=max(0, min(self.daily_cap, MAX_DAILY_SIMULATIONS)),
            poll_seconds=max(self.poll_seconds, MIN_POLL_SECONDS),
            max_retries=max(0, min(self.max_retries, MAX_RETRIES)),
            max_consecutive_errors=max(1, min(self.max_consecutive_errors, MAX_CONSECUTIVE_ERRORS)),
            simulation_timeout_minutes=max(
                1, min(self.simulation_timeout_minutes, MAX_SIMULATION_MINUTES)
            ),
            backoff_seconds=min(
                max(self.backoff_seconds, MIN_BACKOFF_SECONDS), MAX_BACKOFF_SECONDS
            ),
            fetch_yearly=self.fetch_yearly,
            fetch_self_correlation=self.fetch_self_correlation,
        )


def load_limits(root: Path) -> BrainLimits:
    """Limits from root/private/brain.toml ([brain] table or top level), clamped."""
    path = root / PRIVATE_PATH
    data: dict = {}
    if path.is_file():
        try:
            with path.open("rb") as fh:
                raw = tomllib.load(fh)
            data = raw.get("brain", raw) if isinstance(raw.get("brain"), dict) else raw
        except (OSError, tomllib.TOMLDecodeError):
            data = {}
    try:
        limits = BrainLimits(**data)
    except ValueError:
        limits = BrainLimits()
    return limits.clamped()
