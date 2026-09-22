"""validate.lineup: the Lineup agent may choose a candidate, never edit or invent one."""

from typing import Any

import pytest

from ffa.agents.evidence import Evidence
from ffa.sim.lineup import SlotAssignment
from ffa.sim.scout import EvaluatedLineup
from ffa.validate.lineup import LineupChoiceError, check_lineup_choice

SLOTS = ["QB", "RB", "FLEX"]
POSITIONS = {"qb1": "QB", "qb2": "QB", "rb1": "RB", "rb2": "RB", "wr1": "WR"}
TEAMS: dict[str, str | None] = {"qb1": "KC", "qb2": "SEA", "rb1": "SF", "rb2": "DET", "wr1": "CIN"}


def lineup(candidate_id: int, qb: str, rb: str, flex: str) -> EvaluatedLineup:
    slots = (SlotAssignment("QB", qb), SlotAssignment("RB", rb), SlotAssignment("FLEX", flex))
    return EvaluatedLineup(candidate_id, slots, 0.0, 0.5, 0.0, 0.0)


CANDIDATES = [
    lineup(0, "qb1", "rb1", "wr1"),
    lineup(1, "qb1", "rb1", "rb2"),  # benches wr1
    lineup(2, "qb2", "rb1", "wr1"),  # benches qb1
]
EVIDENCE = [
    Evidence(kind="inactive", text="wr1 inactive", source="s", url="https://e/1", player_id="wr1"),
    Evidence(kind="news", text="rb1 fine", source="s", url="https://e/2", player_id="rb1"),
    Evidence(kind="weather", text="wind", source="s", url="https://e/3", team="CIN"),
]


def check(**overrides: Any) -> None:
    choice: dict[str, Any] = {
        "candidate_id": 1,
        "starter_ids": ["qb1", "rb1", "rb2"],
        "verdict": "deviates_from_optimizer",
        "evidence_ids": [0],
    }
    check_lineup_choice(
        **{**choice, **overrides},
        candidates=CANDIDATES,
        slots=SLOTS,
        positions=POSITIONS,
        teams=TEAMS,
        evidence=EVIDENCE,
    )


def test_a_cited_deviation_to_a_real_candidate_passes() -> None:
    check()
    check(evidence_ids=[2])  # weather reaches wr1 through his team


def test_keeping_the_optimizers_pick_passes() -> None:
    check(
        candidate_id=0,
        starter_ids=["wr1", "rb1", "qb1"],
        verdict="no_change_from_projections",
        evidence_ids=[],
    )


def test_an_illegal_lineup_is_rejected_even_from_offered_players() -> None:
    # every one of these players appears in some candidate, but two QBs can't both start here
    with pytest.raises(LineupChoiceError, match="not a legal lineup"):
        check(starter_ids=["qb1", "qb2", "rb1"])


def test_a_player_the_optimizer_never_offered_is_rejected() -> None:
    with pytest.raises(LineupChoiceError, match=r"introduces \['wr9'\]"):
        check(starter_ids=["qb1", "rb1", "wr9"])


def test_a_candidate_number_out_of_range_is_rejected() -> None:
    with pytest.raises(LineupChoiceError, match="not one of the 3 optimizer candidates"):
        check(candidate_id=3)


def test_an_edited_candidate_is_rejected() -> None:
    with pytest.raises(LineupChoiceError, match=r"does not match candidate 1 .*never edited"):
        check(starter_ids=["qb1", "rb2", "wr1"])


def test_repeating_a_player_is_rejected() -> None:
    with pytest.raises(LineupChoiceError, match="repeats a player"):
        check(starter_ids=["qb1", "rb1", "rb2", "rb2"])


def test_no_change_must_mean_candidate_zero_and_no_evidence() -> None:
    with pytest.raises(LineupChoiceError, match="means candidate 0"):
        check(verdict="no_change_from_projections", evidence_ids=[])
    with pytest.raises(LineupChoiceError, match="cites no evidence"):
        check(
            candidate_id=0,
            starter_ids=["qb1", "rb1", "wr1"],
            verdict="no_change_from_projections",
            evidence_ids=[0],
        )


def test_a_deviation_needs_evidence_about_the_swap_itself() -> None:
    with pytest.raises(LineupChoiceError, match="must cite at least one"):
        check(evidence_ids=[])
    # rb1 starts in both lineups: news about him can't justify benching wr1
    with pytest.raises(LineupChoiceError, match="no cited evidence is about a player"):
        check(evidence_ids=[1])
    with pytest.raises(LineupChoiceError, match=r"evidence ids \[7\] do not exist"):
        check(evidence_ids=[7])
    with pytest.raises(LineupChoiceError, match="cited twice"):
        check(evidence_ids=[0, 0])


def test_every_problem_is_named_at_once() -> None:
    with pytest.raises(LineupChoiceError) as raised:
        check(candidate_id=0, starter_ids=["qb1", "rb1", "wr9"], evidence_ids=[])
    message = str(raised.value)
    assert "introduces" in message and "cannot choose candidate 0" in message
