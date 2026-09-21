from ffa.sleeper.models import League, Player, Roster
from ffa.sleeper.roster_view import build_roster_view, injury_text, render_roster


def make_league(positions: list[str]) -> League:
    return League.model_validate(
        {"league_id": "L", "name": "Test League", "season": "2026", "status": "in_season",
         "roster_positions": positions}
    )  # fmt: skip


def make_roster(**lists: list[str]) -> Roster:
    return Roster.model_validate({"roster_id": 1, "league_id": "L", "owner_id": "u1", **lists})


def make_players(*specs: dict[str, object]) -> dict[str, Player]:
    players = [Player.model_validate(spec) for spec in specs]
    return {p.player_id: p for p in players}


PLAYERS = make_players(
    {"player_id": "1", "full_name": "Quinn Back", "position": "QB", "team": "KC"},
    {"player_id": "2", "full_name": "Ray Runner", "position": "RB", "team": "SF",
     "injury_status": "Questionable", "injury_body_part": "Hamstring"},
    {"player_id": "3", "full_name": "Walt Wideout", "position": "WR", "team": "MIA",
     "injury_status": "Out"},
    {"player_id": "4", "full_name": "Ben Bench", "position": "TE", "team": "DAL"},
    {"player_id": "5", "full_name": "Ivy Reserve", "position": "WR", "team": "LAR",
     "injury_status": "IR"},
    {"player_id": "DEN", "first_name": "Denver", "last_name": "Broncos", "position": "DEF",
     "team": "DEN"},
)  # fmt: skip
LEAGUE = make_league(["QB", "RB", "WR", "FLEX", "DEF", "BN", "BN", "IR"])


def test_starters_take_league_slots_in_order() -> None:
    roster = make_roster(players=["1", "2", "3", "4", "DEN"], starters=["1", "2", "3", "4", "DEN"])
    rows = build_roster_view(LEAGUE, roster, PLAYERS)
    assert [(r.slot, r.name) for r in rows] == [
        ("QB", "Quinn Back"),
        ("RB", "Ray Runner"),
        ("WR", "Walt Wideout"),
        ("FLEX", "Ben Bench"),
        ("DEF", "Denver Broncos"),
    ]
    assert {r.section for r in rows} == {"starter"}


def test_bench_reserve_and_taxi_are_separated_from_starters() -> None:
    roster = make_roster(
        players=["1", "2", "3", "4", "5", "DEN"],
        starters=["1", "2", "3"],
        reserve=["5"],
        taxi=["DEN"],
    )
    rows = build_roster_view(LEAGUE, roster, PLAYERS)
    assert [(r.section, r.slot, r.name) for r in rows[3:]] == [
        ("bench", "BN", "Ben Bench"),
        ("reserve", "IR", "Ivy Reserve"),
        ("taxi", "TAXI", "Denver Broncos"),
    ]


def test_rows_carry_position_team_and_injury() -> None:
    rows = build_roster_view(LEAGUE, make_roster(players=["2", "4"], starters=["2"]), PLAYERS)
    runner, bench = rows
    assert (runner.position, runner.team, runner.injury) == ("RB", "SF", "Questionable (Hamstring)")
    assert (bench.position, bench.team, bench.injury) == ("TE", "DAL", "-")


def test_injury_text_variants() -> None:
    assert injury_text(PLAYERS["3"]) == "Out"
    assert injury_text(PLAYERS["2"]) == "Questionable (Hamstring)"
    assert injury_text(PLAYERS["1"]) == "-"


def test_player_missing_from_the_players_map_is_flagged_not_dropped() -> None:
    rows = build_roster_view(LEAGUE, make_roster(players=["9999"], starters=["9999"]), PLAYERS)
    assert [(r.name, r.position, r.team) for r in rows] == [("Unknown player 9999", "?", "?")]


def test_empty_lineup_slots_are_shown_as_empty() -> None:
    roster = make_roster(players=["1"], starters=["1", "0"])
    rows = build_roster_view(LEAGUE, roster, PLAYERS)
    assert [(r.slot, r.name) for r in rows] == [("QB", "Quinn Back"), ("RB", "(empty)")]


def test_more_starters_than_league_slots_do_not_crash() -> None:
    rows = build_roster_view(
        make_league(["QB", "BN"]), make_roster(players=["1", "2"], starters=["1", "2"]), PLAYERS
    )
    assert [r.slot for r in rows] == ["QB", "?"]


def test_free_agent_with_no_team_shows_a_dash() -> None:
    players = make_players({"player_id": "7", "full_name": "Free Guy", "position": "WR"})
    (row,) = build_roster_view(LEAGUE, make_roster(players=["7"]), players)
    assert row.team == "-"


def test_render_groups_sections_and_aligns_columns() -> None:
    roster = make_roster(players=["1", "2", "4", "5"], starters=["1", "2"], reserve=["5"])
    text = render_roster(build_roster_view(LEAGUE, roster, PLAYERS))
    assert text.splitlines()[0] == "STARTERS"
    assert [line for line in text.splitlines() if line.isupper()] == [
        "STARTERS",
        "BENCH",
        "INJURED RESERVE",
    ]
    assert "Ray Runner" in text and "Questionable (Hamstring)" in text
    header_offsets = {line.index("Pos") for line in text.splitlines() if "Pos" in line}
    assert len(header_offsets) == 1


def test_render_with_no_players() -> None:
    assert render_roster([]) == "  (no players)"
