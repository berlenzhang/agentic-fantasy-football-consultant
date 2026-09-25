"""validate.output: each rule on its own, then the retry-then-fallback gate and its store log."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ffa.agents.base import AgentError
from ffa.agents.lineup_agent import LineupRecommendation, SlotPick
from ffa.sleeper.models import League, Player, Roster
from ffa.store.state import StateStore
from ffa.validate.output import (
    FallbackInvalid,
    ProposedLineup,
    RosterFacts,
    approve_lineup,
    fallback_lineup,
    validate_claim,
    validate_lineup,
    validate_trade,
)

LEAGUE_ID = "900000000000000002"
SLOTS = ["QB", "RB", "WR", "TE", "FLEX", "DEF"]
CURRENT = ["qb1", "rb1", "wr1", "te1", "rb2", "PIT"]

PLAYERS = {
    p.player_id: p
    for p in [
        Player(player_id="qb1", full_name="QB One", position="QB", team="KC"),
        Player(player_id="qb2", full_name="QB Two", position="QB", team="SEA"),
        Player(player_id="rb1", full_name="RB One", position="RB", team="SF"),
        Player(player_id="rb2", full_name="RB Two", position="RB", team="DET"),
        Player(player_id="wr1", full_name="WR One", position="WR", team="LAR"),
        Player(player_id="wr2", full_name="WR Two", position="WR", team="CIN"),
        Player(player_id="wr3", full_name="WR Out", position="WR", team="MIA", injury_status="Out"),
        Player(player_id="te1", full_name="TE One", position="TE", team="BAL"),
        Player(
            player_id="hyb",
            full_name="QB Slash TE",
            position="QB",
            fantasy_positions=["QB", "TE"],
            team="NO",
        ),
        Player(player_id="ir_rb", full_name="RB Reserve", position="RB", team="NYJ"),
        Player(player_id="PIT", first_name="Pittsburgh", position="DEF", team="PIT"),
        Player(player_id="NYG", first_name="New York", position="DEF", team="NYG"),
        Player(player_id="o_wr", full_name="Their WR", position="WR", team="TB"),
        Player(player_id="fa_wr", full_name="Free WR", position="WR", team="GB"),
    ]
}
MINE = Roster(
    roster_id=1,
    league_id=LEAGUE_ID,
    players=["qb1", "qb2", "rb1", "rb2", "wr1", "wr2", "wr3", "te1", "hyb", "ir_rb", "PIT", "NYG"],
    starters=CURRENT,
    reserve=["ir_rb"],
)
THEIRS = Roster(roster_id=2, league_id=LEAGUE_ID, players=["o_wr"], starters=[])
LEAGUE = League(
    league_id=LEAGUE_ID,
    name="t",
    season="2026",
    status="in_season",
    roster_positions=[*SLOTS, "BN", "BN"],
)
POINTS = {
    "qb1": 20.0,
    "qb2": 15.0,
    "rb1": 16.0,
    "rb2": 11.0,
    "wr1": 14.0,
    "wr2": 12.0,
    "wr3": 30.0,  # Out: must never be started, however well he projects
    "te1": 8.0,
    "hyb": 7.0,
    "ir_rb": 25.0,  # on IR: same
}


def facts(**overrides: Any) -> RosterFacts:
    base = RosterFacts.from_sleeper(LEAGUE, MINE, [MINE, THEIRS], PLAYERS)
    return RosterFacts(**{**vars(base), **overrides})


def lineup(**changes: str | None) -> tuple[tuple[str, str | None], ...]:
    """The current lineup with some slots changed, e.g. ``lineup(WR="wr2")``."""
    return tuple((slot, changes.get(slot, pid)) for slot, pid in zip(SLOTS, CURRENT, strict=True))


def rules(proposal: ProposedLineup, against: RosterFacts | None = None) -> list[tuple[str, str]]:
    return [(v.rule, v.player_id or "") for v in validate_lineup(proposal, against or facts())]


def test_the_current_lineup_is_valid() -> None:
    assert rules(ProposedLineup(lineup())) == []


# -- one test per rule ----------------------------------------------------------------------


def test_a_player_not_on_my_roster_is_rejected() -> None:
    assert rules(ProposedLineup(lineup(WR="o_wr"))) == [("not_on_roster", "o_wr")]
    # a player parked on IR is on the roster, but not the active one
    assert rules(ProposedLineup(lineup(RB="ir_rb"))) == [("not_on_roster", "ir_rb")]
    # a free agent is fine when the same recommendation adds him
    assert rules(ProposedLineup(lineup(WR="fa_wr"), adds=("fa_wr",))) == []


def test_a_player_ineligible_for_the_slot_is_rejected() -> None:
    assert rules(ProposedLineup(lineup(RB="te1", TE="hyb"))) == [("ineligible_slot", "te1")]
    # hyb is a QB whose fantasy_positions include TE: eligible at TE, not at RB
    assert rules(ProposedLineup(lineup(RB="hyb"))) == [("ineligible_slot", "hyb")]


def test_an_unknown_player_is_rejected_rather_than_assumed_eligible() -> None:
    assert rules(ProposedLineup(lineup(WR="ghost"))) == [
        ("not_on_roster", "ghost"),
        ("ineligible_slot", "ghost"),
    ]


def test_a_starter_on_bye_is_rejected() -> None:
    on_bye = facts(bye_teams=frozenset({"LAR", "CIN"}))
    assert rules(ProposedLineup(lineup()), on_bye) == [("on_bye", "wr1")]  # wr2 benched: fine


def test_a_locked_player_cannot_be_moved() -> None:
    # benching a starter whose game has started
    assert rules(
        ProposedLineup(lineup(RB="rb2", FLEX="wr2")), facts(locked=frozenset({"rb1"}))
    ) == [("locked", "rb1")]
    # starting a bench player whose game has started (he already scored zero for me)
    assert rules(ProposedLineup(lineup(WR="wr2")), facts(locked=frozenset({"wr2"}))) == [
        ("locked", "wr2")
    ]
    # moving him between slots is a move too
    swapped = ProposedLineup(lineup(RB="rb2", FLEX="rb1"))
    assert rules(swapped, facts(locked=frozenset({"rb1"}))) == [("locked", "rb1")]
    # staying exactly where he is: fine
    assert rules(ProposedLineup(lineup(WR="wr2")), facts(locked=frozenset({"rb1"}))) == []


def test_a_free_agent_no_longer_available_is_rejected() -> None:
    claimed = ProposedLineup(lineup(WR="o_wr"), adds=("o_wr",))
    assert rules(claimed) == [("free_agent_unavailable", "o_wr")]
    already_mine = ProposedLineup(lineup(), adds=("wr2",))
    assert rules(already_mine) == [("free_agent_unavailable", "wr2")]


def test_an_out_or_ir_starter_needs_an_explicit_flag() -> None:
    assert rules(ProposedLineup(lineup(WR="wr3"))) == [("inactive_without_flag", "wr3")]
    assert rules(ProposedLineup(lineup(WR="wr3"), flagged=frozenset({"wr3"}))) == []
    on_ir = {**PLAYERS, "wr1": PLAYERS["wr1"].model_copy(update={"injury_status": "IR"})}
    assert rules(ProposedLineup(lineup()), facts(players=on_ir)) == [
        ("inactive_without_flag", "wr1")
    ]
    released = {**PLAYERS, "wr1": PLAYERS["wr1"].model_copy(update={"team": None})}
    assert rules(ProposedLineup(lineup()), facts(players=released)) == [
        ("inactive_without_flag", "wr1")
    ]
    questionable = {
        **PLAYERS,
        "wr1": PLAYERS["wr1"].model_copy(update={"injury_status": "Questionable"}),
    }
    assert rules(ProposedLineup(lineup()), facts(players=questionable)) == []


def test_duplicates_are_rejected() -> None:
    assert rules(ProposedLineup(lineup(FLEX="wr1"))) == [("duplicate", "wr1")]
    twice = ProposedLineup(lineup(WR="fa_wr"), adds=("fa_wr", "fa_wr"))
    assert [r for r, _ in rules(twice)] == ["duplicate"]


def test_slots_that_arent_the_leagues_are_rejected() -> None:
    assert rules(ProposedLineup(lineup()[:-1])) == [("malformed", "")]


# -- fallback -------------------------------------------------------------------------------


def starters(proposal: ProposedLineup) -> dict[str, str | None]:
    return dict(proposal.lineup)


def test_the_fallback_is_the_best_lineup_every_rule_allows() -> None:
    proposal = fallback_lineup(facts(bye_teams=frozenset({"LAR"})), POINTS)
    picked = starters(proposal)
    # wr1 is on bye; wr3 (Out) and ir_rb (IR) never start, however well they project
    assert {k: picked[k] for k in ("QB", "WR", "TE")} == {"QB": "qb1", "WR": "wr2", "TE": "te1"}
    assert {picked["RB"], picked["FLEX"]} == {"rb1", "rb2"}  # either RB fits either slot
    assert picked["DEF"] == "PIT"  # neither defense is projected: the tie goes to the starter
    assert validate_lineup(proposal, facts(bye_teams=frozenset({"LAR"}))) == []


def test_the_fallback_leaves_locked_players_where_they_are_and_flags_an_out_one() -> None:
    hurt = {**PLAYERS, "rb2": PLAYERS["rb2"].model_copy(update={"injury_status": "Out"})}
    locked = facts(players=hurt, locked=frozenset({"rb2", "wr2"}))
    proposal = fallback_lineup(locked, POINTS)
    assert starters(proposal)["FLEX"] == "rb2"  # locked in, so kept, and flagged as such
    assert proposal.flagged == {"rb2"}
    assert "wr2" not in starters(proposal).values()  # locked on the bench: can't come in
    assert validate_lineup(proposal, locked) == []


# -- the gate -------------------------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> Iterator[StateStore]:
    with StateStore(tmp_path / "ffa.sqlite") as opened:
        yield opened


def recommendation(
    picks: tuple[tuple[str, str | None], ...], *, agent_called: bool = True
) -> LineupRecommendation:
    return LineupRecommendation(
        league_id=LEAGUE_ID,
        week=3,
        verdict="no_change_from_projections",
        posture="ev",
        recommended_candidate_id=0,
        recommended_lineup=[SlotPick(slot=s, player_id=p) for s, p in picks],
        current_candidate_id=0,
        current_win_probability=0.5,
        recommended_win_probability=0.5,
        optimizer_win_probability=0.5,
        evidence=[],
        rationale="No change from projections.",
        confidence="high",
        toss_up=False,
        close_calls=[],
        agent_called=agent_called,
    )


class Agent:
    """A scripted ``recommend(feedback)``: each call returns (or raises) the next reply."""

    def __init__(self, *replies: LineupRecommendation | Exception) -> None:
        self.replies = list(replies)
        self.feedback: list[str | None] = []

    def __call__(self, feedback: str | None) -> LineupRecommendation:
        self.feedback.append(feedback)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def approve(agent: Agent, store: StateStore, run_id: str, **fact_overrides: Any) -> Any:
    return approve_lineup(
        facts(**fact_overrides),
        week=3,
        points=POINTS,
        recommend=agent,
        store=store,
        run_id=run_id,
    )


def test_a_valid_recommendation_goes_through_untouched(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    agent = Agent(recommendation(lineup()))
    approved = approve(agent, store, run_id)
    assert approved.source == "agent" and approved.lineup == lineup()
    assert agent.feedback == [None]
    assert store.rejections_for_run(run_id) == []


def test_a_rejection_is_logged_and_retried_once_with_the_message(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    agent = Agent(recommendation(lineup(WR="wr3")), recommendation(lineup(WR="wr2")))
    approved = approve(agent, store, run_id)
    assert approved.source == "agent" and dict(approved.lineup)["WR"] == "wr2"
    assert agent.feedback[0] is None
    assert agent.feedback[1] is not None and "[inactive_without_flag] WR Out" in agent.feedback[1]

    [logged] = store.rejections_for_run(run_id)
    assert (logged.league_id, logged.agent, logged.attempt) == (LEAGUE_ID, "lineup", 1)
    assert logged.violations[0]["rule"] == "inactive_without_flag"
    assert logged.violations[0]["player_id"] == "wr3"
    assert logged.payload["recommended_lineup"][2] == {"slot": "WR", "player_id": "wr3"}


def test_a_second_rejection_falls_back_to_projected_points(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    bad = recommendation(lineup(WR="o_wr"))
    agent = Agent(bad, bad)
    approved = approve(agent, store, run_id)
    assert approved.source == "fallback" and approved.recommendation is None
    assert approved.lineup == fallback_lineup(facts(), POINTS).lineup
    assert len(approved.rejections) == 2 and "rejected" in (approved.note or "")
    assert [r.attempt for r in store.rejections_for_run(run_id)] == [1, 2]


def test_no_retry_when_no_model_was_asked(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    agent = Agent(recommendation(lineup(), agent_called=False))
    approved = approve(agent, store, run_id, bye_teams=frozenset({"KC"}))
    assert approved.source == "fallback"
    assert dict(approved.lineup)["QB"] == "qb2"  # qb1's team is on bye
    assert agent.feedback == [None]  # asked once, never retried
    assert [r.attempt for r in store.rejections_for_run(run_id)] == [1]


def test_an_agent_failure_on_the_retry_falls_back(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    agent = Agent(recommendation(lineup(FLEX="wr1")), AgentError("model gave up"))
    approved = approve(agent, store, run_id)
    assert approved.source == "fallback" and "model gave up" in (approved.note or "")
    assert [r.attempt for r in store.rejections_for_run(run_id)] == [1]


def test_an_invalid_fallback_is_an_error_not_a_bad_lineup(store: StateStore) -> None:
    run_id = store.start_run(LEAGUE_ID, "daily")
    # contradictory data: Sleeper says te1 is starting at RB and his game has already started
    broken = ("qb1", "te1", "wr1", "hyb", "rb2", "PIT")
    agent = Agent(recommendation(tuple(zip(SLOTS, broken, strict=True)), agent_called=False))
    with pytest.raises(FallbackInvalid, match="ineligible_slot"):
        approve(agent, store, run_id, current_starters=broken, locked=frozenset({"te1"}))


def test_a_rejection_must_belong_to_a_run_in_the_same_league(store: StateStore) -> None:
    run_id = store.start_run("some-other-league", "daily")
    with pytest.raises(sqlite3.IntegrityError):
        store.log_rejection(
            league_id=LEAGUE_ID, run_id=run_id, agent="lineup", attempt=1, payload={}, violations=[]
        )


# -- waiver claims -------------------------------------------------------------------------------


def claim_rules(add: str, drop: str | None, **fact_overrides: Any) -> list[tuple[str, str]]:
    return [(v.rule, v.player_id or "") for v in validate_claim(add, drop, facts(**fact_overrides))]


def test_a_claim_of_a_free_agent_for_one_of_mine_is_valid() -> None:
    assert claim_rules("fa_wr", "wr2") == []
    assert claim_rules("fa_wr", None) == []  # an open roster spot


def test_a_claim_must_add_a_free_agent() -> None:
    assert claim_rules("o_wr", "wr2") == [("free_agent_unavailable", "o_wr")]
    assert claim_rules("wr1", "wr2") == [("free_agent_unavailable", "wr1")]
    assert claim_rules("ghost", "wr2") == [("free_agent_unavailable", "ghost")]


def test_a_claim_must_drop_my_own_unlocked_player() -> None:
    assert claim_rules("fa_wr", "o_wr") == [("not_on_roster", "o_wr")]
    assert claim_rules("fa_wr", "wr2", locked=frozenset({"wr2"})) == [("locked", "wr2")]
    assert next(r for r, _ in claim_rules("wr2", "wr2")) == "duplicate"


# -- trades --------------------------------------------------------------------------------------


def trade_rules(give: list[str], get: list[str], **kw: Any) -> list[tuple[str, str]]:
    untouchable = kw.pop("untouchable", frozenset())
    return [
        (v.rule, v.player_id or "")
        for v in validate_trade(give, get, THEIRS, facts(**kw), untouchable)
    ]


def test_a_trade_of_mine_for_theirs_is_valid() -> None:
    assert trade_rules(["wr2"], ["o_wr"]) == []


def test_an_untouchable_player_can_never_be_sent() -> None:
    assert trade_rules(["wr2"], ["o_wr"], untouchable=frozenset({"wr2"})) == [
        ("untouchable", "wr2")
    ]


def test_both_sides_must_be_on_the_right_rosters() -> None:
    assert trade_rules(["o_wr"], ["wr2"]) == [("not_on_roster", "o_wr"), ("not_on_roster", "wr2")]


def test_empty_duplicated_or_locked_trades_are_refused() -> None:
    assert [r for r, _ in trade_rules([], ["o_wr"])] == ["malformed"]
    assert ("duplicate", "wr2") in trade_rules(["wr2", "wr2"], ["o_wr"])
    assert trade_rules(["wr2"], ["o_wr"], locked=frozenset({"o_wr"})) == [("locked", "o_wr")]
