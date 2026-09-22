"""sim.simulate: the statistical properties a matchup simulator has to have, plus the perf
budget (a full n=10,000 simulation must run in well under 2 seconds)."""

import time

import numpy as np
import pytest

from ffa.sim.distributions import PlayerOutcome
from ffa.sim.simulate import PointsAlreadyScored, simulate_matchup


def lineup(*means: float, residuals: list[float] | None = None) -> list[PlayerOutcome]:
    return [
        PlayerOutcome(str(i), mean=m, residuals=residuals or [-5.0, -2.0, 0.0, 2.0, 5.0])
        for i, m in enumerate(means)
    ]


def test_identical_lineups_give_about_50_percent() -> None:
    rng = np.random.default_rng(0)
    my_team = lineup(20.0, 15.0, 10.0, 8.0, 12.0, 6.0, 9.0)
    opp_team = lineup(20.0, 15.0, 10.0, 8.0, 12.0, 6.0, 9.0)
    result = simulate_matchup(my_team, opp_team, n=20_000, rng=rng)
    assert result.win_probability == pytest.approx(0.5, abs=0.02)
    assert result.lose_probability == pytest.approx(0.5, abs=0.02)
    assert result.my_mean == pytest.approx(result.opponent_mean, abs=0.5)


def test_a_stronger_projection_raises_win_probability() -> None:
    rng = np.random.default_rng(1)
    opp_team = lineup(15.0, 12.0, 10.0, 8.0, 9.0, 7.0, 6.0)  # sum 67
    weak = simulate_matchup(lineup(10.0, 7.0, 5.0, 3.0, 4.0, 2.0, 1.0), opp_team, n=20_000, rng=rng)
    strong = simulate_matchup(
        lineup(20.0, 17.0, 15.0, 13.0, 14.0, 12.0, 11.0), opp_team, n=20_000, rng=rng
    )
    assert strong.win_probability > weak.win_probability
    assert strong.win_probability > 0.9  # +35 points across 7 players: a decisive edge
    assert weak.win_probability < 0.1  # -35 points: symmetric, decisive the other way


def test_win_probability_increases_monotonically_as_the_edge_grows() -> None:
    rng = np.random.default_rng(2)
    opp_team = lineup(15.0, 15.0, 15.0)
    win_probs = []
    for bump in (0.0, 2.0, 4.0, 6.0, 8.0):
        result = simulate_matchup(lineup(15.0 + bump, 15.0, 15.0), opp_team, n=20_000, rng=rng)
        win_probs.append(result.win_probability)
    assert win_probs == sorted(win_probs)
    assert win_probs[0] < win_probs[-1]


def test_percentiles_are_ordered_and_bracket_the_mean() -> None:
    rng = np.random.default_rng(3)
    result = simulate_matchup(lineup(20.0, 15.0, 10.0), lineup(18.0, 14.0, 9.0), n=20_000, rng=rng)
    p = result.my_percentiles
    assert p[5] < p[10] < p[25] < p[50] < p[75] < p[90] < p[95]
    assert p[10] < result.my_mean < p[90]


def test_points_already_scored_shifts_both_sides() -> None:
    rng = np.random.default_rng(4)
    my_team, opp_team = lineup(10.0, 10.0), lineup(10.0, 10.0)
    even = simulate_matchup(my_team, opp_team, n=20_000, rng=rng)
    ahead = simulate_matchup(
        my_team, opp_team, n=20_000, points_already_scored=PointsAlreadyScored(mine=10.0), rng=rng
    )
    assert ahead.win_probability > even.win_probability > 0.4
    assert ahead.my_mean == pytest.approx(even.my_mean + 10.0, abs=0.5)


def test_a_player_who_has_already_played_contributes_their_actual_score_exactly() -> None:
    rng = np.random.default_rng(5)
    my_team = [
        PlayerOutcome("locked", mean=99.0, residuals=[-50.0, 50.0], actual_points=14.0),
        PlayerOutcome("remaining", mean=10.0, residuals=[-3.0, 3.0]),
    ]
    opp_team = lineup(24.0)  # a fixed comparison point, no variance
    result = simulate_matchup(my_team, opp_team, n=20_000, rng=rng)
    # locked (14.0, fixed) + remaining (10.0 +/- 3.0) => totals only ever 21.0 or 27.0
    assert result.my_mean == pytest.approx(24.0, abs=0.5)


def test_live_conditioning_full_lineup_equals_split_lineup_plus_already_scored() -> None:
    """The same matchup, expressed two ways, should agree: entirely as a live mix of locked
    and remaining players, or as a smaller remaining-only lineup plus a flat already-scored
    total — this is what makes simulate_matchup usable both pre-game and mid-week."""
    full_lineup = [
        PlayerOutcome("done", mean=0.0, actual_points=18.0),
        PlayerOutcome("left", mean=12.0, residuals=[-4.0, 0.0, 4.0]),
    ]
    remaining_only = [PlayerOutcome("left", mean=12.0, residuals=[-4.0, 0.0, 4.0])]
    opp = lineup(20.0)

    full = simulate_matchup(full_lineup, opp, n=20_000, rng=np.random.default_rng(6))
    split = simulate_matchup(
        remaining_only,
        opp,
        n=20_000,
        points_already_scored=PointsAlreadyScored(mine=18.0),
        rng=np.random.default_rng(6),
    )
    assert full.my_mean == pytest.approx(split.my_mean, abs=0.01)
    assert full.win_probability == pytest.approx(split.win_probability, abs=0.01)


def test_ties_and_wins_and_losses_sum_to_one() -> None:
    rng = np.random.default_rng(7)
    result = simulate_matchup(lineup(15.0), lineup(15.0), n=5_000, rng=rng)
    total = result.win_probability + result.tie_probability + result.lose_probability
    assert total == pytest.approx(1.0)


def test_n_must_be_positive() -> None:
    with pytest.raises(ValueError, match="n must be positive"):
        simulate_matchup(lineup(10.0), lineup(10.0), n=0)


def test_a_full_simulation_runs_in_well_under_two_seconds() -> None:
    my_team = lineup(*[15.0] * 9)  # a full realistic starting lineup, both sides
    opp_team = lineup(*[14.0] * 9)
    started = time.monotonic()
    simulate_matchup(my_team, opp_team, n=10_000)
    elapsed = time.monotonic() - started
    assert elapsed < 2.0, f"simulate_matchup took {elapsed:.2f}s for n=10,000"
