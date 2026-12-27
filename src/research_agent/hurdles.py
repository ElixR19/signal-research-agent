"""Submission hurdles, loaded from ``private/hurdles.toml`` (gitignored).

``hurdles.example.toml`` in the project root is tracked and holds the defaults. When the
private file is missing it is created from the example; when both are missing (or the
private file cannot be read) the built-in defaults below are used.
"""

from __future__ import annotations

import math
import shutil
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE_NAME = "hurdles.example.toml"
PRIVATE_PATH = Path("private") / "hurdles.toml"


class Hurdles(BaseModel):
    """BRAIN pre-submission hurdles (delay 1). Override any value when constructing."""

    model_config = ConfigDict(extra="ignore")

    delay: int = 1
    sharpe_min: float = 1.25
    fitness_min: float = 1.0
    turnover_min: float = 0.01
    turnover_max: float = 0.70
    turnover_preferred: tuple[float, float] = (0.15, 0.35)
    max_weight_max: float = 0.10
    self_correlation_max: float = 0.70
    self_corr_sharpe_ratio: float = 1.10
    sub_universe_coef: float = 0.75
    sub_universe_size: int = 1000
    universe_size: int = 3000
    # repair limits
    max_version: int = 5
    max_same_fail: int = 3
    reverse_sharpe: float = -0.5  # at or below this, suggest the sign-reversed alpha first
    drop_sharpe: float = 0.3  # |Sharpe| below this: no edge, drop the idea
    # blends: a signal holding under this share of the stocks the widest signal holds is left out
    blend_min_coverage: float = 0.60
    # blends: at least this is taken off an estimated sub-universe Sharpe; more when the blends
    # that were really run came out further below their estimates
    blend_sub_universe_discount: float = Field(0.10, ge=0)
    # blends: at least this is also taken off the Sharpe of a blend with a part that leans towards
    # the most traded stocks
    blend_tilted_discount: float = Field(0.40, ge=0)

    # rounds: ask for more of the data and forms that worked; false gives all equal shares
    adjust_plan: bool = True
    # (theme, expression): one test ever for a new reason, whether its data is open or closed
    one_tests: list[tuple[str, str]] = Field(default_factory=list)

    def sub_universe_threshold(self, sharpe: float | None) -> float | None:
        """Minimum sub-universe Sharpe for a given full-universe Sharpe."""
        if sharpe is None:
            return None
        scale = math.sqrt(self.sub_universe_size / self.universe_size)
        return round(self.sub_universe_coef * scale * sharpe, 4)

    def summary(self) -> str:
        """One-paragraph plain-text summary (used in LLM prompts)."""
        lo, hi = self.turnover_preferred
        return (
            f"Sharpe > {self.sharpe_min}; Fitness > {self.fitness_min}; "
            f"{self.turnover_min:.0%} < Turnover < {self.turnover_max:.0%} "
            f"(ideal {lo:.0%}-{hi:.0%}); max single-stock weight < {self.max_weight_max:.0%}; "
            f"self-correlation < {self.self_correlation_max} (unless Sharpe >= "
            f"{self.self_corr_sharpe_ratio} x the correlated alpha's Sharpe); "
            f"sub-universe Sharpe >= {self.sub_universe_coef} * "
            f"sqrt({self.sub_universe_size}/{self.universe_size}) * Sharpe; delay {self.delay}."
        )


def _flatten(data: dict) -> dict:
    out: dict = {}
    for key, value in data.items():
        if isinstance(value, dict):
            out.update(value)
        else:
            out[key] = value
    return out


def read_hurdles_file(path: Path) -> Hurdles:
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return Hurdles(**_flatten(data))


def load_hurdles(root: Path) -> Hurdles:
    """Hurdles from root/private/hurdles.toml, else the example file, else defaults."""
    private = root / PRIVATE_PATH
    example = root / EXAMPLE_NAME
    if not private.is_file() and example.is_file():
        private.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(example, private)
    for path in (private, example):
        if path.is_file():
            try:
                return read_hurdles_file(path)
            except (OSError, tomllib.TOMLDecodeError, ValueError):
                continue
    return Hurdles()
