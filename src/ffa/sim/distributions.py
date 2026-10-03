"""Sampling each player as a distribution, not a point estimate.

Every player's *mean* always comes from an external projection (CLAUDE.md rule 2). What this
module adds is how far a single week's real outcome might land from that mean, by resampling
(with replacement — a bootstrap) from ``ffa.sim.variance``'s pooled empirical residuals for
players like them (same position, scoring-based tier, and RB role).

**Why an empirical bootstrap, not a parametric family.** Fantasy scoring is right-skewed — a
huge game is more likely than an equally-large bust, since the floor sits near zero while the
ceiling is open-ended — and how skewed varies by position, tier, and role, which is exactly
what ``sim.variance`` already pools separately rather than assuming one shape fits everyone. A
Normal distribution would let a simulated score go arbitrarily negative with the same
probability it goes arbitrarily high, which real weekly fantasy scores do not do; a Log-Normal
fixes the floor but imposes a specific multiplicative shape nobody has checked these residuals
against. Resampling directly from the pooled residuals — each one a *real player's own
historical deviation from his own recent average*, for players like the one being simulated —
keeps whatever shape those residuals actually have without asserting a family that was never
validated. The honest cost of that choice: the sampled distribution is only as smooth as the
pool it's drawn from, and a thin pool (few historical player-weeks) gives a lumpy, low-
resolution result. ``sim.variance``'s own minimum-sample-size fallback (drop role, then tier,
then skip the bucket) already keeps this from running on too little data; a player with no
matching bucket at all degenerates to a zero-variance point estimate here (see
:class:`PlayerOutcome`), which is a safe fallback, not a claim of certainty.

**Correlation, deliberately not modeled here.** Every player is sampled independently — a QB
throwing for three touchdowns and his WR1 catching two of them are treated as unrelated events,
when in reality they are positively correlated (a "stack"), and a bell-cow RB's workload is
often negatively correlated with his own team's other skill players' game script. Adding this
later means sampling jointly rather than column-by-column, and the cleanest path given what's
already stored is a *block bootstrap*: instead of drawing a residual independently per player,
draw one historical week (by season and week) at a time for a group of teammates, so whatever
correlation actually existed in a real shared game travels together into the sample. That needs
``sim.variance``'s pooled residuals to keep each entry's season/week label rather than only the
flat pooled list stored today (see ``sim/variance.py``'s ``_distribution_payload``) — a storage
change for whenever that's picked up, not one made here.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlayerOutcome:
    """One player's modeled outcome for a single week.

    ``mean`` is the externally-sourced projection's scored point total (rule 2: never computed
    or adjusted here). ``residuals`` is the empirical pool to bootstrap around it — typically a
    matching :class:`~ffa.sim.variance.BucketDistribution`'s ``payload["residuals"]``; empty
    means no dispersion data was available, and the player is simulated as a zero-variance
    point estimate rather than guessing at a spread. ``actual_points``, when set, means this
    player has already played: it is used exactly, with no sampling, for live/in-progress
    conditioning (see :func:`ffa.sim.simulate.simulate_matchup`).
    """

    player_id: str
    mean: float
    residuals: Sequence[float] = ()
    actual_points: float | None = None


def sample_totals(players: Sequence[PlayerOutcome], n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` simulated totals for a group of players: one bootstrap draw per player per
    simulation, summed across the group.

    Vectorized per player — each player's ``n`` draws come from a single ``rng.choice`` call —
    so the only Python-level loop is over players (a handful, for a lineup), never over ``n``.
    """
    return sample_columns(players, n, rng).sum(axis=1)


def sample_columns(
    players: Sequence[PlayerOutcome], n: int, rng: np.random.Generator
) -> np.ndarray:
    """``n`` simulated outcomes per player, unsummed: shape ``(n, len(players))``, one column
    per player in order. Summing any subset of columns gives that subset's totals over the
    *same* simulated weeks — what lets :mod:`ffa.sim.scout` compare many lineups on common
    random numbers instead of re-sampling each one."""
    if n <= 0:
        raise ValueError("n must be positive")
    columns = np.empty((n, len(players)), dtype=np.float64)
    for i, player in enumerate(players):
        if player.actual_points is not None:
            columns[:, i] = player.actual_points
        elif player.residuals:
            pool = np.asarray(player.residuals, dtype=np.float64)
            columns[:, i] = player.mean + rng.choice(pool, size=n, replace=True)
        else:
            columns[:, i] = player.mean
    return columns
