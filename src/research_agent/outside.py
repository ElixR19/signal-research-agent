"""How close a blend will probably come to other people's alphas, before it is run.

BRAIN lists the closest alphas of others with every result. Their profits are not known, only how
strongly they move with the user's alphas. That is enough for a guess: each one is described as a
mix of the user's alphas that has the listed correlations, and the blend is compared with that mix.
Parts that offset each other are allowed for. What no list shows cannot be seen, so the guess is
usually a little low; ``blends.self_check`` measures by how much on blends that were really run.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from research_agent.profit import own_runs

if TYPE_CHECKING:
    from research_agent.blends import Stats
    from research_agent.store import Store

RIDGE = 0.1  # keeps a few similar alphas from being given large, opposite shares
Lists = dict[int, dict[str, tuple[float, float | None]]]


def solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination, for a handful of alphas."""
    n, m = len(b), [[*row, y] for row, y in zip(a, b, strict=True)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(i + 1, n):
            f = m[r][i] / m[i][i]
            m[r] = [x - f * y for x, y in zip(m[r], m[i], strict=True)]
    out = [0.0] * n
    for i in reversed(range(n)):
        out[i] = (m[i][n] - sum(m[i][j] * out[j] for j in range(i + 1, n))) / m[i][i]
    return out


def outside_lists(store: Store) -> Lists:
    """{alpha: {someone else's alpha: (correlation, its Sharpe)}}, from the latest results."""
    own = {brain_id for brain_id, _ in own_runs(store).values()}
    out: Lists = {}
    for alpha in store.alphas():
        result = store.latest_result(alpha.id)
        rows = result.correlated if result else []
        if found := {c.id: (c.correlation, c.sharpe) for c in rows if c.id not in own}:
            out[alpha.id] = found
    return out


class Outside:
    """The alphas of others, each as a mix of the user's. ``before``: only what was known before
    this alpha was tested."""

    def __init__(self, lists: Lists, stats: Stats, before: int | None = None) -> None:
        self.stats = stats
        self.sharpe: dict[str, float | None] = {}
        self.mixes: dict[str, dict[int, float]] = {}
        self._pull: dict[int, dict[str, float]] = {}
        seen: dict[str, dict[int, float]] = {}
        for i, rows in lists.items():
            if i in stats.index and (before is None or i < before):
                for other, (correlation, sharpe) in rows.items():
                    seen.setdefault(other, {})[i] = correlation
                    self.sharpe[other] = sharpe
        for other, known in seen.items():
            ids: Sequence[int] = list(known)
            table = [[self._corr(i, j) + (RIDGE if i == j else 0.0) for j in ids] for i in ids]
            self.mixes[other] = dict(zip(ids, solve(table, list(known.values())), strict=True))

    def _corr(self, i: int, j: int) -> float:
        _, cov = self.stats.moments["all"]
        a, b = self.stats.index[i], self.stats.index[j]
        size = math.sqrt(cov[a][a] * cov[b][b])
        return cov[a][b] / size if size else 0.0

    def _pulls(self, i: int) -> dict[str, float]:
        """How strongly one of the user's alphas moves with each of them."""
        if i not in self._pull:
            self._pull[i] = {
                other: sum(share * self._corr(i, j) for j, share in mix.items())
                for other, mix in self.mixes.items()
            }
        return self._pull[i]

    def nearest(self, w: dict[int, float], beaten: float | None = None) -> tuple[float, str] | None:
        """(correlation, alpha) of the closest one. ``beaten``: those with a Sharpe up to this do
        not count, as BRAIN allows a high correlation with a clearly weaker alpha."""
        risk = self.stats.risk(w)
        if not risk:
            return None
        parts = [(x * self.stats.risk({i: 1.0}) / risk, self._pulls(i)) for i, x in w.items()]
        return max(
            (
                (sum(share * pull[other] for share, pull in parts), other)
                for other in self.mixes
                if beaten is None or (s := self.sharpe[other]) is None or s > beaten
            ),
            default=None,
        )
