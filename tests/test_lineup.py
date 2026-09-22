"""sim.lineup: exact EV-optimal slot assignment (including the flex-overlap edge case a naive
greedy gets wrong), locked players, byes, and the win_prob local search."""

import numpy as np
import pytest

from ffa.sim.distributions import PlayerOutcome
from ffa.sim.lineup import RosterCandidate, optimize_lineup


def candidate(player_id: str, position: str, mean: float, **kwargs: object) -> RosterCandidate:
    return RosterCandidate(player_id, position, mean, **kwargs)  # type: ignore[arg-type]


# -- objective="ev" ------------------------------------------------------------------------


def test_strict_slots_get_the_best_available_player_at_that_position() -> None:
    roster = [
        candidate("qb1", "QB", 20.0),
        candidate("qb2", "QB", 15.0),
        candidate("rb1", "RB", 18.0),
        candidate("rb2", "RB", 12.0),
    ]
    result = optimize_lineup(roster, ["QB", "RB"], objective="ev")
    assigned = {a.slot: a.player_id for a in result.assignments}
    assert assigned == {"QB": "qb1", "RB": "rb1"}
    assert result.expected_points == pytest.approx(38.0)


def test_flex_takes_the_best_remaining_eligible_player() -> None:
    roster = [
        candidate("rb1", "RB", 20.0),
        candidate("rb2", "RB", 15.0),  # competes with wr1/te1 for FLEX once rb1 takes RB
        candidate("wr1", "WR", 12.0),
        candidate("te1", "TE", 8.0),
    ]
    result = optimize_lineup(roster, ["RB", "FLEX"], objective="ev")
    selected = {a.player_id for a in result.assignments}
    # rb1 and rb2 both start (whichever of RB/FLEX each lands in — both are RB-eligible for
    # either, so more than one specific mapping is equally optimal); wr1/te1 are worse, benched.
    assert selected == {"rb1", "rb2"}
    assert result.expected_points == pytest.approx(35.0)


def test_super_flex_can_take_a_second_quarterback() -> None:
    roster = [
        candidate("qb1", "QB", 25.0),
        candidate("qb2", "QB", 22.0),
        candidate("rb1", "RB", 18.0),
    ]
    result = optimize_lineup(roster, ["QB", "SUPER_FLEX"], objective="ev")
    selected = {a.player_id for a in result.assignments}
    assert selected == {"qb1", "qb2"}  # both QBs (25, 22) beat rb1's 18 in the SUPER_FLEX
    assert result.expected_points == pytest.approx(47.0)


def test_overlapping_flex_eligibility_is_resolved_optimally_not_greedily() -> None:
    """A hand-checked case where committing the first (highest-value) player to whichever
    eligible slot a naive greedy reaches first gives a worse total than the true optimum:
    WR_A (20) is eligible for both flex slots; TE_A (9) only for REC_FLEX; RB_A (10) only for
    WRRB_FLEX. The optimal total seats all three (20+10=30, TE_A benched); a greedy that
    locks WR_A into WRRB_FLEX on sight instead gets 20+9=29 (RB_A locked out) or worse.
    """
    roster = [
        candidate("wr_a", "WR", 20.0),
        candidate("rb_a", "RB", 10.0),
        candidate("te_a", "TE", 9.0),
    ]
    result = optimize_lineup(roster, ["WRRB_FLEX", "REC_FLEX"], objective="ev")
    assigned = {a.slot: a.player_id for a in result.assignments}
    assert assigned == {"WRRB_FLEX": "rb_a", "REC_FLEX": "wr_a"}
    assert result.expected_points == pytest.approx(30.0)


def test_locked_players_keep_their_slot_regardless_of_value() -> None:
    roster = [
        candidate("starter", "RB", 5.0, locked=True, locked_slot="RB"),
        candidate("bench", "RB", 30.0),  # much better on paper, but the starter already played
    ]
    result = optimize_lineup(roster, ["RB"], objective="ev")
    assigned = {a.slot: a.player_id for a in result.assignments}
    assert assigned == {"RB": "starter"}
    assert result.expected_points == pytest.approx(5.0)


def test_a_locked_players_actual_points_count_not_their_projection() -> None:
    roster = [candidate("starter", "RB", 5.0, locked=True, locked_slot="RB", actual_points=31.4)]
    result = optimize_lineup(roster, ["RB"], objective="ev")
    assert result.expected_points == pytest.approx(31.4)


def test_bye_week_players_are_never_selected() -> None:
    roster = [
        candidate("on_bye", "RB", 25.0, available=False),
        candidate("playing", "RB", 10.0),
    ]
    result = optimize_lineup(roster, ["RB"], objective="ev")
    assigned = {a.slot: a.player_id for a in result.assignments}
    assert assigned == {"RB": "playing"}


def test_an_unfillable_slot_is_reported_as_empty_not_an_error() -> None:
    roster = [candidate("qb1", "QB", 20.0)]
    result = optimize_lineup(roster, ["QB", "RB"], objective="ev")
    assigned = {a.slot: a.player_id for a in result.assignments}
    assert assigned == {"QB": "qb1", "RB": None}


def test_ev_objective_never_calls_simulate_and_needs_no_opponent() -> None:
    roster = [candidate("qb1", "QB", 20.0)]
    result = optimize_lineup(roster, ["QB"], objective="ev")
    assert result.win_probability is None


# -- objective="win_prob" -------------------------------------------------------------------


def test_win_prob_requires_an_opponent() -> None:
    roster = [candidate("qb1", "QB", 20.0)]
    with pytest.raises(ValueError, match="opponent"):
        optimize_lineup(roster, ["QB"], objective="win_prob")


def test_win_prob_can_prefer_higher_variance_over_higher_mean_when_an_underdog() -> None:
    # safe: always 25-27, never enough to beat a fixed 30. risky: same-ish mean, but a wide
    # enough spread that it wins outright 2 of its 5 equally-likely outcomes.
    safe = candidate("safe", "WR", 26.0, residuals=[-1.0, 0.0, 1.0])
    risky = candidate("risky", "WR", 20.0, residuals=[-15.0, -5.0, 5.0, 15.0, 30.0])
    roster = [safe, risky]
    opponent = [PlayerOutcome("opp", mean=30.0)]

    ev = optimize_lineup(roster, ["FLEX"], objective="ev")
    assert ev.assignments[0].player_id == "safe"  # EV strictly prefers the higher mean (26>20)

    win_prob = optimize_lineup(
        roster,
        ["FLEX"],
        objective="win_prob",
        opponent=opponent,
        n=20_000,
        search_n=5_000,
        rng=np.random.default_rng(0),
    )
    assert win_prob.assignments[0].player_id == "risky"
    assert win_prob.win_probability is not None
    assert win_prob.win_probability > 0.3  # true rate is 0.4; safe's is exactly 0


def test_win_prob_search_never_leaves_the_lineup_worse_than_the_ev_seed() -> None:
    rng = np.random.default_rng(1)
    roster = [
        candidate("rb1", "RB", 15.0, residuals=[-5.0, 0.0, 5.0]),
        candidate("rb2", "RB", 10.0, residuals=[-3.0, 0.0, 3.0]),
        candidate("wr1", "WR", 12.0, residuals=[-4.0, 0.0, 4.0]),
    ]
    opponent = [PlayerOutcome("opp", mean=25.0, residuals=[-5.0, 0.0, 5.0])]
    ev = optimize_lineup(roster, ["RB", "FLEX"], objective="ev")
    ev_ids = [a.player_id for a in ev.assignments]

    from ffa.sim.simulate import simulate_matchup

    def outcomes_for(ids: list[str | None]) -> list[PlayerOutcome]:
        by_id = {c.player_id: c for c in roster}
        return [by_id[i].to_outcome() for i in ids if i is not None]

    ev_win_prob = simulate_matchup(
        outcomes_for(ev_ids), opponent, n=20_000, rng=np.random.default_rng(1)
    ).win_probability

    win_prob_result = optimize_lineup(
        roster, ["RB", "FLEX"], objective="win_prob", opponent=opponent, n=20_000, rng=rng
    )
    assert win_prob_result.win_probability is not None
    assert win_prob_result.win_probability >= ev_win_prob - 0.02  # search never regresses


def test_locked_slots_are_never_touched_by_the_win_prob_search() -> None:
    roster = [
        candidate("locked_rb", "RB", 1.0, locked=True, locked_slot="RB", actual_points=1.0),
        candidate("bench_rb", "RB", 40.0),  # far better on paper, but can't be swapped in
    ]
    opponent = [PlayerOutcome("opp", mean=10.0)]
    result = optimize_lineup(
        roster, ["RB"], objective="win_prob", opponent=opponent, n=5_000, search_n=2_000
    )
    assigned = {a.slot: a.player_id for a in result.assignments}
    assert assigned == {"RB": "locked_rb"}
