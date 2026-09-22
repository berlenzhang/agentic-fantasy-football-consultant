"""Spread of outcomes around an externally-sourced projection's mean.

This module estimates the SPREAD of outcomes around an externally-sourced projection's mean,
built entirely from nflverse's historical ACTUAL weekly fantasy points, dispersed around each
player's own recent average. nflverse has no historical projections, so this is a proxy for
projection error, not a measurement of it. It never estimates, adjusts, or replaces a
projection's mean — it only informs how wide a range a simulator should sample around a mean
that always comes from an external projection source (CLAUDE.md rule 2). Nothing here predicts
player performance.

Pure functions, no I/O: everything here takes already-fetched
:class:`ffa.data.nflverse_stats.WeeklyActual` rows and a league's real ``scoring_settings``.

Tier and role bucketing is a documented heuristic, not a derived fact — the rank cutoffs
(WR1/WR2/WR3 at 12/24/36, etc.) and the RB pass-catching threshold (25% of touches as
receptions) are reasonable starting points, not something tuned against real outcomes. Expect
to revisit them once real output is in hand.
"""

import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ffa.data.nflverse_stats import WeeklyActual
from ffa.sim.scoring import score

# Rank cutoffs within a position, league-wide, by trailing-average fantasy points. The last
# entry's limit is exclusive: anyone ranked below it falls into an unbounded "N+" tier.
_TIER_CUTOFFS: Mapping[str, list[tuple[int, str]]] = {
    "QB": [(12, "QB1"), (24, "QB2")],
    "RB": [(12, "RB1"), (24, "RB2"), (36, "RB3")],
    "WR": [(12, "WR1"), (24, "WR2"), (36, "WR3")],
    "TE": [(8, "TE1"), (16, "TE2")],
}

# An RB whose receptions are at least this share of his total touches (carries + receptions,
# over the trailing window) is bucketed as "receiving" rather than "early_down".
REC_SHARE_THRESHOLD = 0.25

# A bucket needs at least this many pooled player-weeks before its spread is trusted. Below
# it, the role split is dropped first, then the tier split; below that even fully pooled by
# position, the bucket is skipped rather than published on too little data.
DEFAULT_MIN_SAMPLE = 20

# Sentinel tier for "pooled across every tier at this position" — the last fallback rung.
POSITION_POOLED_TIER = "ALL"


@dataclass(frozen=True)
class BucketDistribution:
    """The spread estimated for one (position, tier, role) bucket."""

    position: str
    tier: str
    role: str | None  # RB pass-catching/early-down split only; None everywhere else
    sample_size: int
    payload: Mapping[str, Any]  # family, mean_residual, std, quantiles


@dataclass(frozen=True)
class _PlayerWindow:
    position: str
    scores: list[float]  # this player's actual fantasy points, one per week in the window
    trailing_avg: float
    role: str | None


def compute_distribution_params(
    weekly_actuals: Sequence[WeeklyActual],
    scoring_settings: Mapping[str, float],
    *,
    trailing_weeks: int = 6,
    min_sample: int = DEFAULT_MIN_SAMPLE,
) -> list[BucketDistribution]:
    """Pool residuals (actual minus each player's own trailing average) by position/tier/role,
    under ``scoring_settings``, and return one :class:`BucketDistribution` per bucket that
    cleared ``min_sample`` — at the finest granularity the data supports, per the fallback
    cascade documented on :data:`DEFAULT_MIN_SAMPLE`."""
    by_player = _group_by_player(weekly_actuals)

    windows: dict[str, _PlayerWindow] = {}
    ranking_input: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for player_id, weeks in by_player.items():
        window = weeks[-trailing_weeks:]
        if not window:
            continue
        position = window[-1].position
        scores = [
            score(w.stats.model_dump(), scoring_settings, position=position).total for w in window
        ]
        trailing_avg = statistics.fmean(scores)
        role = _rb_role(window) if position == "RB" else None
        windows[player_id] = _PlayerWindow(position, scores, trailing_avg, role)
        ranking_input[position].append((player_id, trailing_avg))

    tier_of: dict[str, str] = {}
    for position, entries in ranking_input.items():
        ranked = sorted(entries, key=lambda entry: entry[1], reverse=True)
        for rank, (player_id, _) in enumerate(ranked, start=1):
            tier_of[player_id] = tier_for(position, rank)

    buckets: dict[tuple[str, str, str | None], list[float]] = defaultdict(list)
    for player_id, info in windows.items():
        key = (info.position, tier_of[player_id], info.role)
        buckets[key].extend(actual - info.trailing_avg for actual in info.scores)

    return _finalize_buckets(buckets, min_sample)


def _group_by_player(weekly_actuals: Sequence[WeeklyActual]) -> dict[str, list[WeeklyActual]]:
    grouped: dict[str, list[WeeklyActual]] = defaultdict(list)
    for actual in weekly_actuals:
        grouped[actual.player_id].append(actual)
    for weeks in grouped.values():
        weeks.sort(key=lambda w: w.week)
    return grouped


def _rb_role(window: Sequence[WeeklyActual]) -> str:
    total_rec = sum(w.stats.rec for w in window)
    total_touches = total_rec + sum(w.stats.rush_att for w in window)
    if total_touches == 0:
        return "early_down"
    return "receiving" if (total_rec / total_touches) >= REC_SHARE_THRESHOLD else "early_down"


def tier_for(position: str, rank: int) -> str:
    """The tier label for the ``rank``-th best player at ``position`` (1 = best)."""
    cutoffs = _TIER_CUTOFFS.get(position, [])
    for limit, label in cutoffs:
        if rank <= limit:
            return label
    return f"{position}{len(cutoffs) + 1}+"


def _finalize_buckets(
    buckets: Mapping[tuple[str, str, str | None], list[float]], min_sample: int
) -> list[BucketDistribution]:
    results: list[BucketDistribution] = []
    positions = {key[0] for key in buckets}
    for position in sorted(positions):
        position_keys = [key for key in buckets if key[0] == position]
        leftover: list[float] = []
        for tier in sorted({key[1] for key in position_keys}):
            tier_keys = [key for key in position_keys if key[1] == tier]
            if all(len(buckets[key]) >= min_sample for key in tier_keys):
                results.extend(_bucket(key, buckets[key]) for key in tier_keys)
                continue
            merged = [residual for key in tier_keys for residual in buckets[key]]
            if len(merged) >= min_sample:
                results.append(_bucket((position, tier, None), merged))
            else:
                leftover.extend(merged)
        if len(leftover) >= min_sample:
            results.append(_bucket((position, POSITION_POOLED_TIER, None), leftover))
    return results


def _bucket(key: tuple[str, str, str | None], residuals: list[float]) -> BucketDistribution:
    position, tier, role = key
    return BucketDistribution(
        position=position,
        tier=tier,
        role=role,
        sample_size=len(residuals),
        payload=_distribution_payload(residuals),
    )


def _distribution_payload(residuals: Sequence[float]) -> dict[str, Any]:
    return {
        "family": "empirical",
        "mean_residual": statistics.fmean(residuals),
        "std": statistics.pstdev(residuals),
        # Nonparametric alongside the normal-family summary: fantasy points are right-skewed
        # (a big game is more likely than an equally-large negative one; the floor is near
        # zero), so a simulator can sample these deciles instead of assuming symmetric noise.
        "quantiles": statistics.quantiles(residuals, n=10) if len(residuals) >= 2 else [],
        # The pool itself, for ffa.sim.distributions to bootstrap from directly rather than
        # reconstructing an approximate shape from the decile summary above. Typical bucket
        # sizes here are small (a season's worth of pooled player-weeks, well under a few
        # thousand), so storing the raw pool costs little and preserves whatever shape it
        # actually has.
        "residuals": list(residuals),
    }
