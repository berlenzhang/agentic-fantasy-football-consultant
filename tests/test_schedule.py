"""data.schedule: parsing nflverse's games.csv, and the questions the Orchestrator asks of it."""

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from conftest import SCHEDULE_FIXTURES, load_games
from ffa.data.news import SourceError
from ffa.data.schedule import (
    EASTERN,
    RELEASE_URL,
    NflverseScheduleSource,
    bye_teams,
    current_week,
    game_for_team,
    last_played_week,
    started_teams,
    week_games,
)
from ffa.http import HttpClient

GAMES = load_games()


def test_only_the_requested_season_is_kept_and_teams_are_sleepers() -> None:
    assert {g.season for g in GAMES} == {2026}
    assert len(week_games(GAMES, 3)) == len(week_games(GAMES, 4)) == 16
    # nflverse spells the Rams "LA"; everything downstream joins on Sleeper's "LAR"
    assert all("LA" not in g.teams for g in GAMES)
    assert any("LAR" in g.teams for g in GAMES)


def test_kickoffs_are_eastern_wall_clock_times() -> None:
    tnf = GAMES[0]
    assert (tnf.away_team, tnf.home_team) == ("ATL", "GB")
    assert tnf.kickoff.astimezone(UTC) == datetime(2026, 9, 25, 0, 15, tzinfo=UTC)
    assert tnf.label == "ATL at GB, Thu 8:15 PM ET"
    assert tnf.maybe_outdoors and tnf.stadium == "Lambeau Field"


def test_the_week_is_the_first_game_not_yet_over() -> None:
    monday_night = next(g for g in GAMES if g.week == 3 and g.kickoff.weekday() == 0)
    assert current_week(GAMES, datetime(2026, 9, 23, tzinfo=UTC)) == 3
    assert current_week(GAMES, monday_night.kickoff + timedelta(hours=1)) == 3  # still on
    assert current_week(GAMES, monday_night.kickoff + timedelta(hours=4)) == 4
    assert current_week(GAMES, datetime(2027, 3, 1, tzinfo=UTC)) is None
    assert last_played_week(GAMES, datetime(2026, 9, 29, tzinfo=UTC)) == 3
    assert last_played_week(GAMES, datetime(2026, 9, 1, tzinfo=UTC)) is None


def test_byes_are_teams_without_a_regular_season_game() -> None:
    assert bye_teams(GAMES, 3) == frozenset()
    without_tnf = GAMES[1:]
    assert bye_teams(without_tnf, 3) == {"ATL", "GB"}
    playoff = [g for g in without_tnf if g.week == 3]
    playoff = [type(g)(**{**vars(g), "game_type": "DIV"}) for g in playoff]
    assert bye_teams(playoff, 3) == frozenset()  # not playing in January is not a bye


def test_started_teams_and_a_teams_game() -> None:
    friday = datetime(2026, 9, 25, 12, tzinfo=EASTERN)
    assert started_teams(GAMES, 3, friday) == {"ATL", "GB"}
    game = game_for_team(GAMES, "GB", 3)
    assert game is not None and game.home_team == "GB"
    assert game_for_team(GAMES, None, 3) is None


def handler(release: dict[str, object], csv_body: bytes) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == RELEASE_URL:
            return httpx.Response(200, json=release)
        if str(request.url) == "https://api.github.com/assets/games.csv":
            assert request.headers["accept"] == "application/octet-stream"
            return httpx.Response(200, content=csv_body)
        return httpx.Response(404)

    return httpx.MockTransport(respond)


def source(transport: httpx.MockTransport) -> NflverseScheduleSource:
    return NflverseScheduleSource(HttpClient("", client=httpx.Client(transport=transport)))


def test_the_source_reads_the_release_asset() -> None:
    release = json.loads((SCHEDULE_FIXTURES / "release.json").read_text())
    body = (SCHEDULE_FIXTURES / "games.csv").read_bytes()
    games = source(handler(release, body)).fetch(season=2026)
    assert [g.game_id for g in games] == [g.game_id for g in GAMES]


def test_a_missing_asset_or_season_is_a_source_error() -> None:
    body = (SCHEDULE_FIXTURES / "games.csv").read_bytes()
    with pytest.raises(SourceError, match=r"no games\.csv"):
        source(handler({"assets": []}, body)).fetch(season=2026)
    release = json.loads((SCHEDULE_FIXTURES / "release.json").read_text())
    with pytest.raises(SourceError, match="no games for 2031"):
        source(handler(release, body)).fetch(season=2031)
