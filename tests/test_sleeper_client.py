"""SleeperClient against recorded fixtures. Nothing here touches the network."""

from collections.abc import Callable
from pathlib import Path

import pytest

from conftest import LEAGUE_ID, MANAGER1_ID, FakeClock, FixtureServer, age_cache
from ffa.http import HttpError, NotFoundError
from ffa.sleeper import SleeperClient
from ffa.sleeper.models import TX_COMPLETE, TX_FAILED, Player, Transaction

SLEEPERUSER_ID = "483459259485384704"
Factory = Callable[[Path], SleeperClient]


def test_get_user_by_username(sleeper: SleeperClient) -> None:
    user = sleeper.get_user("sleeperuser")
    assert user is not None
    assert (user.user_id, user.display_name) == (SLEEPERUSER_ID, "SleeperUser")


def test_get_user_unknown_is_none(sleeper: SleeperClient, server: FixtureServer) -> None:
    # Sleeper answers an unknown user with 200 and a JSON null, not a 404.
    server.overrides["user/nobody"] = None
    assert sleeper.get_user("nobody") is None


def test_get_user_leagues_by_season(sleeper: SleeperClient, server: FixtureServer) -> None:
    leagues = sleeper.get_user_leagues(SLEEPERUSER_ID, 2018)
    assert [lg.league_id for lg in leagues] == [LEAGUE_ID]
    assert server.paths == [f"/user/{SLEEPERUSER_ID}/leagues/nfl/2018"]


def test_get_league_settings_scoring_and_roster_positions(sleeper: SleeperClient) -> None:
    league = sleeper.get_league(LEAGUE_ID)
    assert (league.name, league.season, league.status) == (
        "Sleeper Friends League",
        "2018",
        "complete",
    )
    assert league.settings.num_teams == 12
    assert league.settings.trade_deadline == 10
    assert league.scoring_settings["pass_int"] == -2.0
    assert (
        league.roster_positions
        == ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "FLEX", "DEF"] + ["BN"] * 6
    )
    assert league.starter_slots == ["QB", "RB", "RB", "WR", "WR", "TE", "FLEX", "FLEX", "DEF"]


def test_league_settings_keep_unmodelled_keys(sleeper: SleeperClient) -> None:
    extra = sleeper.get_league(LEAGUE_ID).settings.model_extra or {}
    assert extra["draft_rounds"] == 3


def test_get_rosters(sleeper: SleeperClient) -> None:
    rosters = sleeper.get_rosters(LEAGUE_ID)
    assert [r.roster_id for r in rosters] == [1, 2, 3, 11]
    first = rosters[0]
    assert first.owner_id == MANAGER1_ID
    assert first.reserve == [] and first.taxi == [] and first.co_owners == []  # null in the payload
    assert len(first.starters) == 9
    assert set(first.bench).isdisjoint(first.starters)
    assert set(first.starters) | set(first.bench) == set(first.players)
    assert first.is_owned_by(MANAGER1_ID) and not first.is_owned_by("someone-else")


def test_get_league_users(sleeper: SleeperClient) -> None:
    users = {u.user_id: u for u in sleeper.get_league_users(LEAGUE_ID)}
    assert users[MANAGER1_ID].team_name == "Team 1"
    assert len(users) == 4


def test_get_matchups_pairs_teams_by_matchup_id(sleeper: SleeperClient) -> None:
    matchups = sleeper.get_matchups(LEAGUE_ID, 1)
    by_id: dict[int | None, list[int]] = {}
    for m in matchups:
        by_id.setdefault(m.matchup_id, []).append(m.roster_id)
    assert all(len(teams) == 2 for teams in by_id.values())
    team = matchups[0]
    assert len(team.starters_points) == len(team.starters)
    assert set(team.players_points) == set(team.players)
    assert set(team.bench) == set(team.players) - set(team.starters)


def test_get_transactions_by_week(sleeper: SleeperClient, server: FixtureServer) -> None:
    txs = sleeper.get_transactions(LEAGUE_ID, 1)
    assert server.paths == [f"/league/{LEAGUE_ID}/transactions/1"]
    assert {(t.type, t.status) for t in txs} == {
        ("waiver", TX_FAILED),
        ("waiver", TX_COMPLETE),
        ("free_agent", TX_COMPLETE),
        ("trade", TX_COMPLETE),
    }
    trade = next(t for t in txs if t.type == "trade")
    assert len(trade.roster_ids) == 2
    assert trade.adds and trade.drops
    assert set(trade.adds.values()) == set(trade.roster_ids)


def test_transaction_tolerates_null_collections_and_new_statuses() -> None:
    tx = Transaction.model_validate(
        {
            "transaction_id": 7,  # numbers are coerced to the string ids Sleeper uses elsewhere
            "type": "trade",
            "status": "some_future_status",
            "roster_ids": [1, 2],
            "adds": None,
            "drops": None,
            "draft_picks": None,
            "waiver_budget": None,
            "settings": None,
        }
    )
    assert tx.transaction_id == "7"
    assert (tx.adds, tx.drops, tx.draft_picks, tx.waiver_budget) == ({}, {}, [], [])
    assert tx.status == "some_future_status"


def test_get_nfl_state(sleeper: SleeperClient) -> None:
    state = sleeper.get_nfl_state()
    assert state.season_type == "regular"
    assert isinstance(state.week, int) and isinstance(state.season, str)


def test_get_players_indexes_by_id_including_defenses(sleeper: SleeperClient) -> None:
    players = sleeper.get_players()
    assert players["CLE"].position == "DEF"
    assert players["CLE"].display_name == "Cleveland Browns"
    named = next(p for p in players.values() if p.full_name)
    assert players[named.player_id] is named


def test_get_trending_passes_window_and_limit(
    sleeper: SleeperClient, server: FixtureServer
) -> None:
    adds = sleeper.get_trending("add", lookback_hours=24, limit=5)
    drops = sleeper.get_trending("drop", lookback_hours=24, limit=5)
    assert all(t.count > 0 for t in adds + drops)
    assert server.paths == ["/players/nfl/trending/add", "/players/nfl/trending/drop"]
    assert dict(server.requests[0].url.params) == {"lookback_hours": "24", "limit": "5"}


def test_league_scoped_calls_are_keyed_by_league_id(
    sleeper: SleeperClient, server: FixtureServer
) -> None:
    sleeper.get_rosters(LEAGUE_ID)
    with pytest.raises(NotFoundError):
        sleeper.get_rosters("999")  # a different league must not be served from LEAGUE_ID's cache
    assert server.paths == [f"/league/{LEAGUE_ID}/rosters", "/league/999/rosters"]


def test_unknown_league_is_not_found(sleeper: SleeperClient) -> None:
    with pytest.raises(NotFoundError):
        sleeper.get_league("1")


def test_every_request_is_a_read(sleeper: SleeperClient, server: FixtureServer) -> None:
    sleeper.get_user("sleeperuser")
    sleeper.get_league(LEAGUE_ID)
    sleeper.get_rosters(LEAGUE_ID)
    sleeper.get_matchups(LEAGUE_ID, 1)
    sleeper.get_transactions(LEAGUE_ID, 1)
    sleeper.get_players()
    assert {r.method for r in server.requests} == {"GET"}


# -- /players/nfl: 24h disk cache ----------------------------------------------------


def test_players_are_cached_within_24_hours_even_across_clients(
    sleeper_factory: Factory, server: FixtureServer, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "shared"
    sleeper_factory(cache_dir).get_players()
    age_cache(cache_dir, 23 * 3600)
    second = sleeper_factory(cache_dir).get_players()  # a fresh client, e.g. the next CLI run
    assert server.paths == ["/players/nfl"]
    assert "CLE" in second


def test_players_refetch_after_24_hours(
    sleeper_factory: Factory, server: FixtureServer, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "shared"
    sleeper_factory(cache_dir).get_players()
    age_cache(cache_dir, 25 * 3600)
    sleeper_factory(cache_dir).get_players()
    assert server.paths == ["/players/nfl", "/players/nfl"]


def test_players_fall_back_to_expired_cache_when_sleeper_is_down(
    sleeper_factory: Factory, server: FixtureServer, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "shared"
    sleeper_factory(cache_dir).get_players()
    age_cache(cache_dir, 48 * 3600)
    server.fail_with = 503
    assert "CLE" in sleeper_factory(cache_dir).get_players()


def test_other_endpoints_do_not_serve_stale_data_during_an_outage(
    sleeper_factory: Factory, server: FixtureServer, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "shared"
    sleeper_factory(cache_dir).get_rosters(LEAGUE_ID)
    age_cache(cache_dir, 3600)
    server.fail_with = 503
    with pytest.raises(HttpError):
        sleeper_factory(cache_dir).get_rosters(LEAGUE_ID)


def test_requests_are_throttled(sleeper: SleeperClient, clock: FakeClock) -> None:
    sleeper.get_league(LEAGUE_ID)
    sleeper.get_rosters(LEAGUE_ID)
    sleeper.get_league_users(LEAGUE_ID)
    assert clock.sleeps == [0.5, 0.5]


# -- Player model ----------------------------------------------------------------------


def test_player_blank_injury_fields_become_none() -> None:
    player = Player.model_validate(
        {"player_id": "1", "injury_status": "", "injury_body_part": "", "fantasy_positions": None}
    )
    assert player.injury_status is None and player.injury_body_part is None
    assert player.fantasy_positions == []
    assert player.display_name == "1"


def test_player_display_name_falls_back_to_first_and_last() -> None:
    player = Player.model_validate({"player_id": "9", "first_name": "Ada", "last_name": "Lovelace"})
    assert player.display_name == "Ada Lovelace"
