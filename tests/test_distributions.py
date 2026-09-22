"""sim.distributions: bootstrap sampling, and its two degenerate fallbacks (locked actuals,
no residual pool)."""

import numpy as np
import pytest

from ffa.sim.distributions import PlayerOutcome, sample_columns, sample_totals


def test_a_locked_player_contributes_exactly_their_actual_points_every_draw() -> None:
    rng = np.random.default_rng(0)
    outcome = PlayerOutcome("1", mean=20.0, residuals=[-50.0, 50.0], actual_points=17.3)
    totals = sample_totals([outcome], n=1000, rng=rng)
    assert np.all(totals == 17.3)  # residuals are ignored entirely once actual_points is set


def test_a_player_with_no_residual_pool_is_a_zero_variance_point_estimate() -> None:
    rng = np.random.default_rng(0)
    outcome = PlayerOutcome("1", mean=12.5, residuals=[])
    totals = sample_totals([outcome], n=1000, rng=rng)
    assert np.all(totals == 12.5)


def test_bootstrapped_totals_are_drawn_from_mean_plus_the_residual_pool() -> None:
    rng = np.random.default_rng(0)
    outcome = PlayerOutcome("1", mean=10.0, residuals=[-2.0, 0.0, 2.0])
    totals = sample_totals([outcome], n=5000, rng=rng)
    assert set(np.unique(totals)) == {8.0, 10.0, 12.0}  # only these three values are possible
    # Roughly a third of draws land on each of the three residuals, given enough samples.
    for value in (8.0, 10.0, 12.0):
        assert 0.28 < np.mean(totals == value) < 0.38


def test_totals_sum_across_players_independently() -> None:
    rng = np.random.default_rng(0)
    players = [
        PlayerOutcome("1", mean=10.0, residuals=[]),
        PlayerOutcome("2", mean=5.0, actual_points=7.0),
        PlayerOutcome("3", mean=3.0, residuals=[1.0, -1.0]),
    ]
    totals = sample_totals(players, n=2000, rng=rng)
    # 10.0 (fixed) + 7.0 (locked) + (3.0 +/- 1.0) => either 19.0 or 21.0
    assert set(np.unique(totals)) == {19.0, 21.0}


def test_an_empty_lineup_totals_zero() -> None:
    rng = np.random.default_rng(0)
    assert np.all(sample_totals([], n=100, rng=rng) == 0.0)


def test_n_must_be_positive() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="n must be positive"):
        sample_totals([PlayerOutcome("1", mean=1.0)], n=0, rng=rng)


def test_large_n_bootstrap_mean_converges_to_mean_plus_residual_mean() -> None:
    rng = np.random.default_rng(42)
    residuals = [-10.0, -5.0, 0.0, 5.0, 20.0]  # mean = 2.0, skewed right, on purpose
    outcome = PlayerOutcome("1", mean=15.0, residuals=residuals)
    totals = sample_totals([outcome], n=200_000, rng=rng)
    assert totals.mean() == pytest.approx(15.0 + np.mean(residuals), abs=0.1)


def test_columns_are_the_same_draws_totals_sum() -> None:
    players = [
        PlayerOutcome("a", mean=10.0, residuals=[-3.0, 0.0, 3.0]),
        PlayerOutcome("b", mean=5.0),
    ]
    columns = sample_columns(players, n=500, rng=np.random.default_rng(4))
    assert columns.shape == (500, 2)
    assert np.all(columns[:, 1] == 5.0)
    totals = sample_totals(players, n=500, rng=np.random.default_rng(4))
    assert np.array_equal(columns.sum(axis=1), totals)
    assert sample_columns([], n=3, rng=np.random.default_rng(0)).shape == (3, 0)
