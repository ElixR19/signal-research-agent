"""Built-in operator registry, used even when no knowledge files are present.

Arity is ``(min_positional, max_positional)``; ``None`` as max means variadic.
Keyword arguments (``name=value``) are never counted towards arity.
``lookback`` is the index of the positional argument that must be an integer day count.

Approved operators are the ones the ideas may use (:data:`USER_APPROVED`) plus the other base
operators of the language (:data:`BASE`); the linter warns (W106) about any other one.
Only the first list is offered to the idea generator.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    min_arity: int
    max_arity: int | None
    lookback: int | None = None
    approved: bool = False
    description: str = ""
    offered: bool = False  # named to the idea generator

    def accepts(self, n_positional: int) -> bool:
        if n_positional < self.min_arity:
            return False
        return self.max_arity is None or n_positional <= self.max_arity

    def arity_text(self) -> str:
        if self.max_arity == self.min_arity:
            return str(self.min_arity)
        if self.max_arity is None:
            return f"{self.min_arity}+"
        return f"{self.min_arity}-{self.max_arity}"


# name: (min, max, lookback index)
_BUILTIN: dict[str, tuple[int, int | None, int | None]] = {
    "rank": (1, 1, None),
    "zscore": (1, 1, None),
    "scale": (1, 1, None),
    "group_rank": (2, 2, None),
    "group_mean": (2, 3, None),  # (x, group), or (x, weight, group)
    "group_neutralize": (2, 2, None),
    "group_zscore": (2, 2, None),
    "ts_rank": (2, 2, 1),
    "ts_decay_linear": (2, 2, 1),
    "ts_corr": (3, 3, 2),
    "ts_std_dev": (2, 2, 1),
    "ts_mean": (2, 2, 1),
    "ts_sum": (2, 2, 1),
    "ts_delta": (2, 2, 1),
    "ts_arg_max": (2, 2, 1),
    "ts_arg_min": (2, 2, 1),
    "ts_zscore": (2, 2, 1),
    "ts_scale": (2, 2, 1),
    "ts_av_diff": (2, 2, 1),
    "ts_regression": (3, 3, 2),
    "if_else": (3, 3, None),
    "signed_power": (2, 2, None),
    "power": (2, 2, None),
    "log": (1, 1, None),
    "sqrt": (1, 1, None),
    "abs": (1, 1, None),
    "sign": (1, 1, None),
    "reverse": (1, 1, None),
    "min": (2, None, None),
    "max": (2, None, None),
    "hump": (1, 2, None),
    "truncate": (1, 2, None),
    "winsorize": (1, 1, None),
    "regression_residual": (3, 3, None),
    "vec_avg": (1, 1, None),
    "vec_sum": (1, 1, None),
    "trade_when": (3, 3, None),
    # the other base operators (optional arguments are often given by name)
    "add": (2, None, None),
    "subtract": (2, 3, None),
    "multiply": (2, None, None),
    "divide": (2, 2, None),
    "inverse": (1, 1, None),
    "densify": (1, 1, None),
    "and": (2, 2, None),
    "or": (2, 2, None),
    "not": (1, 1, None),
    "is_nan": (1, 1, None),
    "days_from_last_change": (1, 1, None),
    "last_diff_value": (2, 2, 1),
    "kth_element": (2, 3, 1),
    "ts_backfill": (1, 3, 1),
    "ts_count_nans": (2, 2, 1),
    "ts_covariance": (3, 3, 2),
    "ts_delay": (2, 2, 1),
    "ts_product": (2, 2, 1),
    "ts_quantile": (2, 3, 1),
    "ts_step": (1, 1, None),
    "normalize": (1, 3, None),
    "quantile": (1, 3, None),
    "bucket": (1, 2, None),
    "group_backfill": (3, 4, 2),
    "group_scale": (2, 2, None),
}

# The operators that ideas may use.
USER_APPROVED: frozenset[str] = frozenset(
    {
        "ts_rank",
        "ts_decay_linear",
        "ts_corr",
        "ts_std_dev",
        "ts_mean",
        "ts_sum",
        "ts_delta",
        "ts_arg_max",
        "ts_arg_min",
        "rank",
        "zscore",
        "scale",
        "group_rank",
        "group_mean",
        "group_neutralize",
        "if_else",
        "signed_power",
        "log",
        "abs",
        "min",
        "max",
        "hump",
        "truncate",
        "regression_residual",
    }
)

# The base operators of the language.
BASE: frozenset[str] = frozenset(
    [
        "abs",
        "add",
        "densify",
        "divide",
        "inverse",
        "log",
        "max",
        "min",
        "multiply",
        "power",
        "reverse",
        "sign",
        "signed_power",
        "sqrt",
        "subtract",
        "and",
        "or",
        "not",
        "if_else",
        "is_nan",
        "days_from_last_change",
        "hump",
        "kth_element",
        "last_diff_value",
        "ts_arg_max",
        "ts_arg_min",
        "ts_av_diff",
        "ts_backfill",
        "ts_corr",
        "ts_count_nans",
        "ts_covariance",
        "ts_decay_linear",
        "ts_delay",
        "ts_delta",
        "ts_mean",
        "ts_product",
        "ts_quantile",
        "ts_rank",
        "ts_regression",
        "ts_scale",
        "ts_std_dev",
        "ts_step",
        "ts_sum",
        "ts_zscore",
        "normalize",
        "quantile",
        "rank",
        "scale",
        "winsorize",
        "zscore",
        "vec_avg",
        "vec_sum",
        "bucket",
        "trade_when",
        "group_backfill",
        "group_mean",
        "group_neutralize",
        "group_rank",
        "group_scale",
        "group_zscore",
    ]
)

DEFAULT_GROUPS: frozenset[str] = frozenset(
    {"sector", "industry", "subindustry", "market", "country", "exchange"}
)

# forbidden name -> replacement advice
DEFAULT_FORBIDDEN: dict[str, str] = {
    "ts_min": "use ts_arg_min(x, d) or ts_mean(x, d)",
    "ts_max": "use ts_arg_max(x, d) or ts_mean(x, d)",
    "delta": "use ts_delta(x, d)",
    "decay_linear": "use ts_decay_linear(x, d)",
    "adv": "use ts_mean(volume, N)",
    "indneutralize": "use group_neutralize(x, subindustry)",
    "stddev": "use ts_std_dev(x, d)",
    "correlation": "use ts_corr(x, y, d)",
    "ts_argmin": "use ts_arg_min(x, d)",
    "ts_argmax": "use ts_arg_max(x, d)",
}

CONSTANTS: frozenset[str] = frozenset({"true", "false", "nan", "inf"})
RESERVED: frozenset[str] = frozenset({"filter", "alpha"})
# 63 / 126 / 252 = trading days in a quarter / half-year / year.
LOOKBACK_GRID: frozenset[int] = frozenset({5, 10, 20, 60, 63, 120, 126, 250, 252})


def default_operators() -> dict[str, OperatorSpec]:
    return {
        name: OperatorSpec(
            name,
            lo,
            hi,
            lookback,
            approved=name in USER_APPROVED or name in BASE,
            offered=name in USER_APPROVED,
        )
        for name, (lo, hi, lookback) in _BUILTIN.items()
    }
