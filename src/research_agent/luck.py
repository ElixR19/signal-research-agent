"""How much of a good Sharpe can be luck, because the best of many was picked.

The finder tests signals, turns some round, compares every pair and triple of the best ones with
several weights, and shows the winner. Even if no signal were worth anything, that winner would
look good. ``Null`` replays the whole choice on signals that are worth nothing but move together
exactly as the real ones do, so near-copies count as one try by themselves. The idea is the
deflated Sharpe ratio (Bailey and Lopez de Prado, 2014); the counting of tries is done by replay.

The cautious Sharpe is what a single alpha, tried once, would need to be as hard to reach by luck.
It is information: no hurdle and no order of blends uses it. BRAIN's result for a blend comes from
the same years as the estimate, so it holds the same luck, and only new data can show the rest.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist, fmean, stdev

from research_agent.blends import (
    MAX_PART_CORRELATION,
    MAX_PARTS,
    PAIR_WEIGHTS,
    SAME_SIGNAL,
    TRIPLE_WEIGHTS,
    Stats,
    logged_alphas,
)
from research_agent.hurdles import Hurdles
from research_agent.profit import TRADING_DAYS, ProfitCache, daily_profits
from research_agent.store import Store

DRAWS = 200
EULER = 0.5772156649
UNIT = NormalDist()
MIX = [
    *(((0, 1), w) for w in PAIR_WEIGHTS),
    *(((0, 1, 2), w) for w in TRIPLE_WEIGHTS),
]


@dataclass
class Level:
    """What pure luck gives: the usual best Sharpe, its spread, and how many unrelated tries
    would give the same."""

    typical: float
    spread: float
    tries: int
    error: float  # of the Sharpe of one alpha over this many days

    def chance(self, sharpe: float) -> float:
        """How often luck alone reaches this Sharpe (Gumbel, the law of the largest of many)."""
        scale = max(self.spread, 1e-9) * math.sqrt(6) / math.pi
        x = (sharpe - (self.typical - EULER * scale)) / scale
        return -math.expm1(-math.exp(min(-x, 700)))

    def cautious(self, sharpe: float) -> float:
        p = min(max(self.chance(sharpe), 1e-12), 1 - 1e-12)
        return self.error * -UNIT.inv_cdf(p)

    def to_dict(self, sharpe: float | None = None) -> dict:
        out = {"typical": round(self.typical, 2), "tries": self.tries}
        if sharpe is not None:
            low = max(self.cautious(sharpe), 0.0)
            out |= {"chance": self.chance(sharpe), "cautious": round(low, 2)}
        return out


def tries_for(best: float) -> int:
    """How many unrelated tries have this as their usual best, in standard errors."""

    def usual(n: float) -> float:
        first, second = UNIT.inv_cdf(1 - 1 / n), UNIT.inv_cdf(1 - 1 / (n * math.e))
        return (1 - EULER) * first + EULER * second

    low, high = 1.01, 1e9
    if best <= usual(2):
        return 1
    for _ in range(80):
        mid = math.sqrt(low * high)
        low, high = (mid, high) if usual(mid) < best else (low, mid)
    return round(low)


def _root(m: list[list[float]]) -> list[list[float]]:
    """Cholesky with a little added to the diagonal, for signals that nearly repeat each other."""
    n, out = len(m), []
    for i in range(n):
        row = [0.0] * n
        for j in range(i):
            row[j] = (m[i][j] - math.sumprod(row[:j], out[j][:j])) / out[j][j]
        row[i] = math.sqrt(max(m[i][i] + 1e-6 - math.sumprod(row[:i], row[:i]), 1e-9))
        out.append(row)
    return out


class Null:
    """The finder's choice, replayed on signals without any worth."""

    def __init__(
        self, stats: Stats, singles: Sequence[int], *, drop: float = 0.3, turn: float = -0.5
    ) -> None:
        _, cov = stats.moments["all"]
        self.ids = [i for i in singles if i in stats.index and cov[stats.index[i]][stats.index[i]]]
        ix = [stats.index[i] for i in self.ids]
        self.sd = [math.sqrt(cov[i][i]) for i in ix]
        self.corr = [
            [cov[i][j] / self.sd[a] / self.sd[b] for b, j in enumerate(ix)]
            for a, i in enumerate(ix)
        ]
        self.root = _root(self.corr)
        self.error = math.sqrt(TRADING_DAYS / max(len(stats.days), 1))
        self.drop, self.turn = drop, turn

    def draw(self, rng: random.Random) -> list[float]:
        """A Sharpe for every signal, by luck alone."""
        z = [rng.gauss(0, 1) for _ in self.ids]
        return [
            self.error * math.sumprod(row[: i + 1], z[: i + 1]) for i, row in enumerate(self.root)
        ]

    def best_blend(self, sharpes: Sequence[float]) -> tuple[float, dict[int, float]]:
        """(Sharpe, weights by place) of the blend the finder would like most: the same signals,
        limits and weights as in blends.py, without the rules on data and submitted alphas."""
        s, c, sd = sharpes, self.corr, self.sd
        side = {
            i: 1.0 if x >= self.drop else -1.0
            for i, x in enumerate(s)
            if x >= self.drop or x <= self.turn
        }
        pool: list[int] = []
        for i in sorted(side, key=lambda i: -abs(s[i])):
            if len(pool) < MAX_PARTS and all(abs(c[i][j]) < SAME_SIGNAL for j in pool):
                pool.append(i)
        r = {(a, b): c[a][b] * side[a] * side[b] for k, a in enumerate(pool) for b in pool[k + 1 :]}
        best, mix = 0.0, {}
        for places, w in MIX:
            for ids in itertools.combinations(pool, len(places)):
                if any(r[p] > MAX_PART_CORRELATION for p in itertools.combinations(ids, 2)):
                    continue
                v = [x * sd[i] for x, i in zip(w, ids, strict=True)]
                top = sum(x * abs(s[i]) for x, i in zip(v, ids, strict=True))
                risk = v[0] * v[0] + v[1] * v[1] + 2 * v[0] * v[1] * r[ids[0], ids[1]]
                if len(ids) == 3:
                    risk += v[2] * v[2] + 2 * v[2] * (
                        v[0] * r[ids[0], ids[2]] + v[1] * r[ids[1], ids[2]]
                    )
                if risk > 0 and top > best * math.sqrt(risk):
                    best = top / math.sqrt(risk)
                    mix = {i: x * side[i] for x, i in zip(w, ids, strict=True)}
        return best, mix

    def _level(self, values: list[float]) -> Level:
        typical = fmean(values)
        return Level(typical, stdev(values), tries_for(typical / self.error), self.error)

    def levels(self, draws: int = DRAWS, seed: int = 1) -> tuple[Level, Level]:
        """(for the best single signal, for the best blend). The same log gives the same numbers."""
        rng = random.Random(seed)
        one, many = [], []
        for _ in range(draws):
            s = self.draw(rng)
            one.append(max(map(abs, s)))
            many.append(self.best_blend(s)[0])
        return self._level(one), self._level(many)


def luck_levels(store: Store, cache: ProfitCache, hurdles: Hurdles) -> dict | None:
    """For the page: what luck alone would show with the signals tested so far. None with fewer
    than 5 of them, or with histories that share too few days."""
    alphas = logged_alphas(store)
    profits, _ = daily_profits(store, cache)
    singles = [a.id for a in alphas.values() if a.single and a.usable and a.id in profits]
    stats = Stats({i: profits[i].days for i in singles}) if len(singles) >= 5 else None
    if stats is None or not stats.enough:
        return None
    null = Null(stats, singles, drop=hurdles.drop_sharpe, turn=hurdles.reverse_sharpe)
    one, blend = null.levels()
    best = max(null.ids, key=lambda i: abs(alphas[i].sharpe))
    return {
        "signals": len(null.ids),
        "best_id": best,
        "best_sharpe": abs(alphas[best].sharpe),
        "single": one,
        "blend": blend,
    }
