"""Careful connection to WorldQuant BRAIN: one simulation at a time, a daily cap, polite
polling, credentials in the OS keyring, and no way to submit alphas (submission stays
manual on the website). See :mod:`research_agent.brain.client`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from research_agent.brain.client import (
    AuthError,
    BiometricsRequired,
    BrainClient,
    BrainError,
    EndpointRefused,
    NotLoggedIn,
    Pace,
    SimulationFailed,
    TooManyErrors,
)
from research_agent.brain.credentials import CredentialStore
from research_agent.brain.ledger import Busy, CapReached, Ledger, RoundOver
from research_agent.brain.limits import BrainLimits, load_limits
from research_agent.config import AppConfig

SESSION_FILE = Path("private") / "brain_session.json"

__all__ = [
    "AuthError",
    "BiometricsRequired",
    "BrainClient",
    "BrainError",
    "BrainLimits",
    "Busy",
    "CapReached",
    "CredentialStore",
    "EndpointRefused",
    "Ledger",
    "NotLoggedIn",
    "Pace",
    "RoundOver",
    "SimulationFailed",
    "TooManyErrors",
    "client_from_config",
    "load_limits",
    "session_path",
]


def session_path(cfg: AppConfig) -> Path:
    return cfg.root / SESSION_FILE


def client_from_config(
    cfg: AppConfig,
    *,
    credentials: CredentialStore | None = None,
    prompt: Callable[[str], None] | None = None,
    log: Callable[[str], None] | None = None,
    **kw,
) -> BrainClient:
    return BrainClient(
        credentials or CredentialStore(),
        load_limits(cfg.root),
        session_path=session_path(cfg),
        prompt=prompt,
        log=log,
        **kw,
    )
