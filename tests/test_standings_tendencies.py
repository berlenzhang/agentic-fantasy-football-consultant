"""sim.standings and sim.tendencies: pure arithmetic over Sleeper's rosters and transactions."""

from typing import Any

from ffa.sim.standings import games_back, race_changes, standings
from ffa.sim.tendencies import tendencies
from ffa.sleeper.models import Roster, Transaction


def roster(rid: int, wins: int, losses: int, pts: int, ties: int = 0, dec: int = 0) -> Roster:
    return Roster.model_validate(
        {
            "roster_id": rid,
            "league_id": "L",
            "players": [],
            "settings": {
                "wins": wins,
                "losses": losses,
                "ties": ties,
                "fpts": pts,
                "fpts_decimal": dec,
            },
        }
    )


def test_standings_rank_by_record_then_points_for() -> None:
    table = standings(
        [
            roster(1, 3, 2, 500),
            roster(2, 3, 2, 510, dec=40),
            roster(3, 4, 1, 400),
            roster(4, 3, 1, 300, ties=1),
        ],
        {1: "A", 2: "B"},
    )
    assert [(s.rank, s.roster_id) for s in table] == [(1, 3), (2, 4), (3, 2), (4, 1)]
    assert table[1].record == "3-1-1" and table[2].points_for == 510.4
    assert table[0].name == "Team 3"  # no name known: a placeholder, not an empty string
    assert games_back(table[3], table[0]) == 1.0


def test_race_changes_names_who_crossed_the_line() -> None:
    before = standings(
        [roster(1, 3, 2, 500), roster(2, 2, 3, 400), roster(3, 1, 4, 300)],
        {1: "Me", 2: "B", 3: "C"},
    )
    after = standings(
        [roster(1, 3, 3, 520), roster(2, 3, 3, 530), roster(3, 1, 5, 310)],
        {1: "Me", 2: "B", 3: "C"},
    )
    lines = race_changes(before, after, 1, playoff_teams=1)
    assert lines == [
        "You dropped from 1st to 2nd (3-3, 520.00 points for).",
        "You've fallen out of the playoff spots (top 1).",
        "0 game(s) behind B (3-3) for the last playoff spot.",
        "Into the playoff spots: B.",
    ]
    assert race_changes(before, before, 1, playoff_teams=1) == []


def txn(
    tid: str, kind: str, rosters: list[int], status: str = "complete", **kw: Any
) -> Transaction:
    return Transaction.model_validate(
        {"transaction_id": tid, "type": kind, "status": status, "roster_ids": rosters, **kw}
    )


def test_tendencies_count_trades_wire_moves_and_bids() -> None:
    rosters = [roster(1, 0, 0, 0), roster(2, 0, 0, 0), roster(3, 0, 0, 0)]
    ledger = [
        txn("1", "trade", [1, 2], leg=1, created=10, adds={"a": 2, "b": 1}),
        txn(
            "2",
            "waiver",
            [2],
            leg=2,
            created=20,
            adds={"c": 2},
            drops={"d": 2},
            settings={"waiver_bid": 17},
        ),
        txn("3", "waiver", [2], status="failed", leg=2, adds={"e": 2}, settings={"waiver_bid": 40}),
        txn("4", "free_agent", [2], leg=3, created=30, adds={"f": 2}),
    ]
    metrics = tendencies(ledger, rosters, week=4)
    two = metrics[2]
    assert (two["trades"], two["trade_partners"]) == (1, [1])
    assert (two["adds"], two["drops"]) == (2, 1)  # a trade's players don't count as wire moves
    assert (two["waiver_claims_won"], two["waiver_claims_lost"]) == (1, 1)
    assert (two["faab_spent"], two["max_bid"]) == (17, 17)  # a lost bid spends nothing
    assert (two["weeks_active"], two["last_move_ms"], two["moves_per_week"]) == (3, 30, 0.5)
    assert [metrics[r]["activity"] for r in (1, 2, 3)] == ["medium", "high", "low"]
