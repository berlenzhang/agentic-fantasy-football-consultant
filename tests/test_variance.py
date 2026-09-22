"""sim.variance: tier/role bucketing on synthetic data, and the min-sample fallback cascade
(role dropped first, then tier, then the whole bucket) documented on DEFAULT_MIN_SAMPLE."""

import statistics

import pytest

from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import StatLine
from ffa.sim.variance import (
    POSITION_POOLED_TIER,
    _finalize_buckets,
    _rb_role,
    _tier_for,
    compute_distribution_params,
)


def actual(player_id: str, week: int, position: str, **stats: float) -> WeeklyActual:
    return WeeklyActual(
        player_id=player_id, season=2026, week=week, position=position, stats=StatLine(**stats)
    )


# -- tier cutoffs ------------------------------------------------------------------------------


def test_tier_for_applies_the_documented_rank_cutoffs() -> None:
    assert _tier_for("WR", 1) == "WR1"
    assert _tier_for("WR", 12) == "WR1"
    assert _tier_for("WR", 13) == "WR2"
    assert _tier_for("WR", 36) == "WR3"
    assert _tier_for("WR", 37) == "WR4+"
    assert _tier_for("QB", 24) == "QB2"
    assert _tier_for("QB", 25) == "QB3+"
    assert _tier_for("TE", 8) == "TE1"
    assert _tier_for("TE", 9) == "TE2"
    assert _tier_for("TE", 17) == "TE3+"


# -- RB role split -----------------------------------------------------------------------------


def test_rb_role_is_receiving_when_reception_share_meets_the_threshold() -> None:
    window = [actual("1", 1, "RB", rec=3, rush_att=6), actual("1", 2, "RB", rec=2, rush_att=9)]
    assert sum(w.stats.rec for w in window) / (
        sum(w.stats.rec for w in window) + sum(w.stats.rush_att for w in window)
    ) == pytest.approx(0.25)
    assert _rb_role(window) == "receiving"


def test_rb_role_is_early_down_below_the_threshold() -> None:
    window = [actual("1", 1, "RB", rec=1, rush_att=20)]
    assert _rb_role(window) == "early_down"


def test_rb_role_defaults_to_early_down_with_no_touches_at_all() -> None:
    window = [actual("1", 1, "RB")]
    assert _rb_role(window) == "early_down"


# -- the min-sample fallback cascade -----------------------------------------------------------


Buckets = dict[tuple[str, str, str | None], list[float]]


def test_fine_buckets_are_kept_when_every_role_clears_min_sample() -> None:
    buckets: Buckets = {
        ("RB", "RB1", "receiving"): [1.0] * 20,
        ("RB", "RB1", "early_down"): [2.0] * 20,
    }
    results = _finalize_buckets(buckets, min_sample=20)
    keys = {(b.position, b.tier, b.role) for b in results}
    assert keys == {("RB", "RB1", "receiving"), ("RB", "RB1", "early_down")}


def test_role_is_dropped_first_when_one_side_is_thin() -> None:
    buckets: Buckets = {
        ("RB", "RB1", "receiving"): [1.0] * 10,
        ("RB", "RB1", "early_down"): [2.0] * 10,
    }
    results = _finalize_buckets(buckets, min_sample=15)
    assert len(results) == 1
    merged = results[0]
    assert (merged.position, merged.tier, merged.role) == ("RB", "RB1", None)
    assert merged.sample_size == 20


def test_falls_back_to_position_pooled_when_every_tier_is_thin() -> None:
    buckets: Buckets = {
        ("WR", "WR1", None): [1.0] * 5,
        ("WR", "WR2", None): [2.0] * 5,
        ("WR", "WR3", None): [3.0] * 12,
    }
    results = _finalize_buckets(buckets, min_sample=20)
    assert len(results) == 1
    pooled = results[0]
    assert (pooled.position, pooled.tier, pooled.role) == ("WR", POSITION_POOLED_TIER, None)
    assert pooled.sample_size == 22


def test_a_tier_with_enough_data_is_kept_while_a_thin_one_still_falls_back() -> None:
    buckets: Buckets = {
        ("WR", "WR1", None): [1.0] * 25,  # clears on its own
        ("WR", "WR2", None): [2.0] * 5,  # too thin, falls back
    }
    results = _finalize_buckets(buckets, min_sample=20)
    keys = {(b.position, b.tier, b.role) for b in results}
    # WR1 stands on its own; WR2's 5 samples alone still don't clear min_sample even pooled
    # to "ALL" (only 5 < 20), so it is dropped rather than published on too little data.
    assert keys == {("WR", "WR1", None)}


def test_a_position_with_not_enough_data_even_fully_pooled_is_dropped() -> None:
    buckets: Buckets = {("QB", "QB1", None): [1.0] * 3}
    assert _finalize_buckets(buckets, min_sample=20) == []


# -- end to end: compute_distribution_params ----------------------------------------------------


def test_end_to_end_tiers_players_and_pools_a_known_spread() -> None:
    scoring_settings = {"rec_yd": 1.0}  # fantasy points equal receiving yards, for easy checking

    def weeks(player_id: str, values: list[float]) -> list[WeeklyActual]:
        return [actual(player_id, i + 1, "WR", rec_yd=v) for i, v in enumerate(values)]

    weekly_actuals = [
        *weeks("A", [90, 100, 110, 100, 100, 100]),  # mean 100, deviations -10,0,10,0,0,0
        *weeks("B", [100, 100, 100, 100, 100, 100]),  # mean 100, deviations all 0
        *weeks("C", [80, 120, 80, 120, 80, 120]),  # mean 100, deviations -20,20,-20,20,-20,20
    ]
    results = compute_distribution_params(
        weekly_actuals, scoring_settings, trailing_weeks=6, min_sample=15
    )

    assert len(results) == 1
    bucket = results[0]
    assert bucket.position == "WR"
    assert bucket.tier == "WR1"  # only 3 WRs at all, so all 3 rank into the top tier
    assert bucket.role is None
    assert bucket.sample_size == 18

    expected_residuals = [-10, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, -20, 20, -20, 20, -20, 20]
    assert bucket.payload["family"] == "empirical"
    assert bucket.payload["mean_residual"] == pytest.approx(statistics.fmean(expected_residuals))
    assert bucket.payload["std"] == pytest.approx(statistics.pstdev(expected_residuals))
    assert len(bucket.payload["quantiles"]) == 9  # deciles: n=10 cuts into 9 boundaries


def test_a_shorter_history_than_trailing_weeks_still_uses_whats_available() -> None:
    scoring_settings = {"rec_yd": 1.0}
    weekly_actuals = [actual("A", 1, "WR", rec_yd=50.0), actual("A", 2, "WR", rec_yd=70.0)]
    results = compute_distribution_params(
        weekly_actuals, scoring_settings, trailing_weeks=6, min_sample=1
    )
    assert len(results) == 1
    assert results[0].sample_size == 2
