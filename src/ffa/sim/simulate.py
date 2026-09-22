"""Monte Carlo matchup simulation over ffa.sim.distributions' bootstrapped player outcomes."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ffa.sim.distributions import PlayerOutcome, sample_totals

DEFAULT_PERCENTILES: tuple[int, ...] = (5, 10, 25, 50, 75, 90, 95)


@dataclass(frozen=True)
class PointsAlreadyScored:
    """A flat amount already locked in for each side this week, on top of whatever individual
    players' own ``actual_points`` already account for — for example a defense/special-teams
    score, which this package doesn't model per player (``sim.scoring``'s ``StatLine`` doesn't
    cover DEF/K; see its docstring)."""

    mine: float = 0.0
    opponent: float = 0.0


@dataclass(frozen=True)
class MatchupResult:
    n: int
    win_probability: float
    tie_probability: float
    lose_probability: float
    my_mean: float
    opponent_mean: float
    my_percentiles: Mapping[int, float]
    opponent_percentiles: Mapping[int, float]


def simulate_matchup(
    my_lineup: Sequence[PlayerOutcome],
    opp_lineup: Sequence[PlayerOutcome],
    *,
    n: int = 10_000,
    points_already_scored: PointsAlreadyScored | None = None,
    percentiles: Sequence[int] = DEFAULT_PERCENTILES,
    rng: np.random.Generator | None = None,
) -> MatchupResult:
    """Simulate ``n`` versions of this week's outcome and report a win probability and the
    spread of each side's score.

    **Live conditioning** is these two things together, not a separate mode: pass only the
    players still left to play in each lineup (a starter who has already finished belongs in
    ``points_already_scored``, or stays in the lineup with ``actual_points`` set on their
    :class:`~ffa.sim.distributions.PlayerOutcome` instead of a projection to sample). The same
    function serves a Tuesday-morning full-week projection (empty lineup remaining, full
    ``points_already_scored`` — or just as easily a full lineup, nothing scored yet) and a
    Sunday-afternoon in-progress one (a mix of both).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    rng = rng if rng is not None else np.random.default_rng()
    scored = points_already_scored if points_already_scored is not None else PointsAlreadyScored()

    my_totals = sample_totals(my_lineup, n, rng) + scored.mine
    opp_totals = sample_totals(opp_lineup, n, rng) + scored.opponent

    wins = int(np.count_nonzero(my_totals > opp_totals))
    ties = int(np.count_nonzero(my_totals == opp_totals))
    losses = n - wins - ties

    my_pcts = np.percentile(my_totals, percentiles)
    opp_pcts = np.percentile(opp_totals, percentiles)

    return MatchupResult(
        n=n,
        win_probability=wins / n,
        tie_probability=ties / n,
        lose_probability=losses / n,
        my_mean=float(my_totals.mean()),
        opponent_mean=float(opp_totals.mean()),
        my_percentiles=dict(zip(percentiles, (float(p) for p in my_pcts), strict=True)),
        opponent_percentiles=dict(zip(percentiles, (float(p) for p in opp_pcts), strict=True)),
    )
