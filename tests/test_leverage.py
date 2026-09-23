"""sim.leverage: which not-yet-started swap chases a deficit, and when to say nothing."""

import numpy as np
import pytest

from ffa.sim.leverage import LivePlayer, evaluate_leverage, fraction_left, live_players

SPREAD = (-12.0, -6.0, 0.0, 6.0, 20.0)


def player(pid: str, pos: str, projection: float, **kwargs: object) -> LivePlayer:
    defaults: dict[str, object] = {
        "residuals": SPREAD,
        "points": 0.0,
        "fraction_left": 1.0,
    }
    return LivePlayer(pid, pos, projection, **{**defaults, **kwargs})  # type: ignore[arg-type]


def run(mine: list[LivePlayer], starters: list[tuple[str, str | None]], opp: list[LivePlayer]):  # type: ignore[no-untyped-def]
    return evaluate_leverage(mine, starters, opp, n=20_000, rng=np.random.default_rng(5))


# One RB slot and a FLEX. My RB already played (done, 8 points); my FLEX starter is a safe
# low-ceiling WR who hasn't played. The opponent is well ahead.
DONE_RB = player("rb", "RB", 12.0, points=8.0, fraction_left=0.0)
SAFE = player("safe", "WR", 11.0, residuals=(-1.0, 0.0, 1.0))
BOOM = player("boom", "WR", 10.0, residuals=(-10.0, -8.0, -5.0, 10.0, 30.0))
AHEAD = [player("opp", "WR", 0.0, points=31.0, fraction_left=0.0)]


def test_trailing_recommends_the_higher_ceiling_swap() -> None:
    result = run([DONE_RB, SAFE, BOOM], [("RB", "rb"), ("FLEX", "safe")], AHEAD)
    assert result.win_probability == 0.0  # 8 + 11 +/- 1 never beats 31
    assert result.best is not None
    assert (result.best.bench, result.best.start) == ("safe", "boom")
    # 8 + 10 + his residual beats 31 only on the +30 draw: one outcome in five
    assert result.best.win_probability == pytest.approx(0.2, abs=0.02)


def test_no_swap_when_already_favored() -> None:
    behind = [player("opp", "WR", 0.0, points=5.0, fraction_left=0.0)]
    result = run([DONE_RB, SAFE, BOOM], [("RB", "rb"), ("FLEX", "safe")], behind)
    assert result.win_probability > 0.9 and result.best is None


def test_players_whose_games_started_cannot_move() -> None:
    playing = player("safe", "WR", 11.0, residuals=(-1.0, 0.0, 1.0), fraction_left=0.5)
    result = run([DONE_RB, playing, BOOM], [("RB", "rb"), ("FLEX", "safe")], AHEAD)
    assert result.best is None and result.options == 0
    started_bench = player("boom", "WR", 10.0, residuals=BOOM.residuals, fraction_left=0.4)
    result = run([DONE_RB, SAFE, started_bench], [("RB", "rb"), ("FLEX", "safe")], AHEAD)
    assert result.options == 0  # a bench player whose game began can't come in either


def test_an_unavailable_or_unprojected_bench_player_is_never_suggested() -> None:
    out = player("boom", "WR", 10.0, residuals=BOOM.residuals, available=False)
    assert run([DONE_RB, SAFE, out], [("RB", "rb"), ("FLEX", "safe")], AHEAD).best is None
    unprojected = player("boom", "WR", 0.0, residuals=BOOM.residuals)
    assert run([DONE_RB, SAFE, unprojected], [("RB", "rb"), ("FLEX", "safe")], AHEAD).best is None


def test_a_gain_below_the_bar_is_not_worth_a_push() -> None:
    result = evaluate_leverage(
        [DONE_RB, SAFE, BOOM],
        [("RB", "rb"), ("FLEX", "safe")],
        AHEAD,
        min_gain=0.99,
        n=5_000,
        rng=np.random.default_rng(1),
    )
    assert result.best is None and result.options == 1


def test_a_game_in_progress_counts_points_so_far_plus_the_rest_of_the_projection() -> None:
    halfway = player("x", "WR", 10.0, points=7.0, fraction_left=0.5, residuals=(-4.0, 4.0))
    outcome = halfway.outcome()
    assert outcome.mean == pytest.approx(12.0)  # 7 scored + half of a 10-point projection
    assert tuple(outcome.residuals) == (-2.0, 2.0)  # half the spread left, too
    done = player("y", "WR", 10.0, points=3.5, fraction_left=0.0).outcome()
    assert done.actual_points == 3.5


def test_fraction_left_is_clamped_wall_clock_time() -> None:
    assert fraction_left(-30, 195) == 1.0
    assert fraction_left(97.5, 195) == pytest.approx(0.5)
    assert fraction_left(400, 195) == 0.0


def test_live_players_marks_players_with_no_game_unavailable() -> None:
    [on_bye, playing] = live_players(
        ["bye", "p"],
        positions={"bye": "WR", "p": "WR"},
        projections={"bye": 9.0, "p": 9.0},
        residuals={},
        points={"p": 2.0},
        fractions={"p": 0.25},
    )
    assert not on_bye.available and on_bye.fraction_left == 0.0
    assert playing.available and playing.points == 2.0 and playing.started
