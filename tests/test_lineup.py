"""sim.lineup: exact EV-optimal slot assignment (including the flex-overlap edge case a naive
greedy gets wrong), locked players, byes, and the win_prob local search."""

import numpy as np
import pytest

from ffa.sim.distributions import PlayerOutcome
from ffa.sim.lineup import (
    RosterCandidate,
    enumerate_lineups,
    is_legal_lineup,
    optimize_lineup,
    seat_lineup,
)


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


# -- legality and candidate enumeration ----------------------------------------------------


def test_legality_needs_a_slot_for_every_starter() -> None:
    slots = ["QB", "RB", "FLEX"]
    assert is_legal_lineup({"qb": "QB", "rb": "RB", "wr": "WR"}, slots)
    assert is_legal_lineup({"qb": "QB"}, slots)  # empty slots are allowed
    assert not is_legal_lineup({"qb1": "QB", "qb2": "QB"}, slots)  # no second QB-eligible slot
    assert not is_legal_lineup({"a": "RB", "b": "RB", "c": "RB", "d": "RB"}, slots)


def test_seating_respects_locks_and_availability() -> None:
    roster = [
        candidate("rb1", "RB", 10.0, locked=True, locked_slot="RB"),
        candidate("rb2", "RB", 9.0),
        candidate("out", "WR", 20.0, available=False),
        candidate("played_on_bench", "WR", 8.0, locked=True),
    ]
    seated = seat_lineup({"rb1", "rb2"}, roster, ["RB", "FLEX"])
    assert seated is not None
    assert {(a.slot, a.player_id) for a in seated} == {("RB", "rb1"), ("FLEX", "rb2")}
    assert seat_lineup({"rb2"}, roster, ["RB", "FLEX"]) is None  # a locked starter left out
    assert seat_lineup({"rb1", "out"}, roster, ["RB", "FLEX"]) is None
    assert seat_lineup({"rb1", "played_on_bench"}, roster, ["RB", "FLEX"]) is None
    assert seat_lineup({"rb1", "nobody"}, roster, ["RB", "FLEX"]) is None


def test_enumeration_starts_with_the_ev_optimum_and_reseats_flex_to_fit_swaps() -> None:
    roster = [
        candidate("rb1", "RB", 15.0),
        candidate("wr1", "WR", 12.0),
        candidate("rb2", "RB", 10.0),
        candidate("te1", "TE", 4.0),
    ]
    lineups = enumerate_lineups(roster, ["RB", "FLEX"], max_swaps=1)
    starters = [frozenset(a.player_id for a in lineup) for lineup in lineups]
    assert starters[0] == {"rb1", "wr1"}
    # benching rb1 for rb2 only fits because nothing forces rb1's old slot to stay an RB's
    assert {"rb2", "wr1"} in starters
    assert {"rb1", "rb2"} in starters and {"rb1", "te1"} in starters
    assert {"wr1", "te1"} not in starters  # the RB slot would be left without an RB
    assert len(starters) == len(set(starters))


def test_enumeration_never_moves_a_locked_player() -> None:
    roster = [
        candidate("locked", "RB", 1.0, locked=True, locked_slot="RB", actual_points=1.0),
        candidate("rb2", "RB", 20.0),
        candidate("wr1", "WR", 10.0),
    ]
    for lineup in enumerate_lineups(roster, ["RB", "FLEX"]):
        assert ("RB", "locked") in {(a.slot, a.player_id) for a in lineup}
