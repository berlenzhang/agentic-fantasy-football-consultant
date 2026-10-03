"""NflverseStatsSource: same GitHub-releases plumbing as nflverse_injuries.py, applied to the
``stats_player`` release tag (``stats_player_week_<season>.csv``), plus matching and the
regular-season/skill-position filter."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from conftest import NewsServer
from ffa.data.matching import Matcher
from ffa.data.news import SourceError
from ffa.data.nflverse_stats import NflverseStatsSource
from ffa.data.robots import RobotsGate
from ffa.http import BlockedError, HttpClient
from ffa.sleeper.models import Player

Factory = Callable[..., HttpClient]

RELEASE_API = "https://api.github.com/repos/nflverse/nflverse-data/releases/tags/stats_player"
ASSET_API = "https://api.github.com/repos/nflverse/nflverse-data/releases/assets/900000001"
SIGNED_CSV = (
    "https://release-assets.githubusercontent.com/signed/stats_player_week_2026.csv?sig=xyz"
)

RELEASE_JSON = json.dumps(
    {
        "assets": [
            {
                "name": "stats_player_week_2026.csv",
                "url": ASSET_API,
                "updated_at": "2026-09-21T06:01:13Z",
            }
        ]
    }
)

HEADER = (
    "player_id,player_display_name,position,team,opponent_team,season_type,week,"
    "completions,attempts,passing_yards,passing_tds,passing_interceptions,passing_2pt_conversions,"
    "carries,rushing_yards,rushing_tds,rushing_2pt_conversions,rushing_fumbles_lost,"
    "receptions,targets,receiving_yards,receiving_tds,receiving_2pt_conversions,"
    "receiving_fumbles_lost,sack_fumbles_lost\n"
)


def row(
    *,
    player_id: str = "00-1",
    name: str,
    position: str,
    team: str,
    opponent: str = "DET",
    season_type: str = "REG",
    week: int = 3,
    completions: str = "0",
    attempts: str = "0",
    passing_yards: str = "0",
    passing_tds: str = "0",
    interceptions: str = "0",
    passing_2pt: str = "0",
    carries: str = "0",
    rushing_yards: str = "0",
    rushing_tds: str = "0",
    rushing_2pt: str = "0",
    rushing_fum_lost: str = "0",
    receptions: str = "0",
    targets: str = "0",
    receiving_yards: str = "0",
    receiving_tds: str = "0",
    receiving_2pt: str = "0",
    receiving_fum_lost: str = "0",
    sack_fum_lost: str = "0",
) -> str:
    return (
        f"{player_id},{name},{position},{team},{opponent},{season_type},{week},"
        f"{completions},{attempts},{passing_yards},{passing_tds},{interceptions},{passing_2pt},"
        f"{carries},{rushing_yards},{rushing_tds},{rushing_2pt},{rushing_fum_lost},"
        f"{receptions},{targets},{receiving_yards},{receiving_tds},{receiving_2pt},"
        f"{receiving_fum_lost},{sack_fum_lost}\n"
    )


def sleeper_player(pid: str, name: str, team: str, position: str, **extra: object) -> Player:
    return Player.model_validate(
        {
            "player_id": pid,
            "full_name": name,
            "team": team,
            "position": position,
            "fantasy_positions": [position],
            **extra,
        }
    )


PLAYERS = {
    "1": sleeper_player("1", "Justin Jefferson", "MIN", "WR"),
    "2": sleeper_player("2", "Josh Allen", "BUF", "QB"),
}


@pytest.fixture(autouse=True)
def wire_release(news_server: NewsServer) -> None:
    news_server.route(RELEASE_API, RELEASE_JSON)
    news_server.redirect(ASSET_API, SIGNED_CSV)


@pytest.fixture
def matcher() -> Matcher:
    return Matcher(PLAYERS)


@pytest.fixture
def source(news_http_factory: Factory, matcher: Matcher) -> NflverseStatsSource:
    return NflverseStatsSource(news_http_factory(), matcher, season=2026)


def test_matches_and_maps_stats_by_the_real_column_names(
    source: NflverseStatsSource, news_server: NewsServer
) -> None:
    news_server.route(
        SIGNED_CSV,
        HEADER
        + row(
            name="Justin Jefferson",
            position="WR",
            team="MIN",
            receptions="7",
            targets="9",
            receiving_yards="95",
            receiving_tds="1",
        ),
    )
    (item,) = source.fetch()
    assert item.player_id == "1"
    assert item.season == 2026 and item.week == 3
    assert item.stats.rec == 7.0
    assert item.stats.rec_tgt == 9.0
    assert item.stats.rec_yd == 95.0
    assert item.stats.rec_td == 1.0


def test_fumbles_lost_are_summed_across_all_three_phases(
    source: NflverseStatsSource, news_server: NewsServer
) -> None:
    news_server.route(
        SIGNED_CSV,
        HEADER
        + row(
            name="Josh Allen",
            position="QB",
            team="BUF",
            rushing_fum_lost="1",
            receiving_fum_lost="0",
            sack_fum_lost="1",
        ),
    )
    (item,) = source.fetch()
    assert item.stats.fum_lost == 2.0


def test_preseason_and_postseason_rows_are_excluded(
    source: NflverseStatsSource, news_server: NewsServer
) -> None:
    rows = row(name="Justin Jefferson", position="WR", team="MIN", season_type="POST") + row(
        name="Josh Allen", position="QB", team="BUF", season_type="PRE"
    )
    news_server.route(SIGNED_CSV, HEADER + rows)
    assert source.fetch() == []


def test_kickers_and_non_skill_positions_are_excluded(
    source: NflverseStatsSource, news_server: NewsServer
) -> None:
    news_server.route(SIGNED_CSV, HEADER + row(name="Some Kicker", position="K", team="MIN"))
    assert source.fetch() == []


def test_an_unmatched_row_is_skipped_not_raised(
    source: NflverseStatsSource, news_server: NewsServer
) -> None:
    news_server.route(
        SIGNED_CSV, HEADER + row(name="Nobody Sleeper Knows", position="WR", team="MIN")
    )
    assert source.fetch() == []


def test_a_byte_order_mark_at_the_start_of_the_file_is_tolerated(
    source: NflverseStatsSource, news_server: NewsServer
) -> None:
    body = "﻿" + HEADER + row(name="Justin Jefferson", position="WR", team="MIN")
    news_server.route(SIGNED_CSV, body)
    assert len(source.fetch()) == 1


def test_matches_by_gsis_id_even_when_the_name_spelling_differs(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    players = {"1": sleeper_player("1", "Justin Jefferson", "MIN", "WR", gsis_id="00-9999")}
    matcher = Matcher(players)
    news_server.route(
        SIGNED_CSV,
        HEADER + row(player_id="00-9999", name="J. Jefferson", position="WR", team="MIN"),
    )
    (item,) = NflverseStatsSource(news_http_factory(), matcher, season=2026).fetch()
    assert item.player_id == "1"


# -- how it talks to GitHub (same plumbing as nflverse_injuries.py) --------------------------


def test_it_uses_the_api_route_and_never_the_robots_blocked_download_url(
    source: NflverseStatsSource, news_server: NewsServer
) -> None:
    news_server.route(SIGNED_CSV, HEADER + row(name="Justin Jefferson", position="WR", team="MIN"))
    source.fetch()
    assert news_server.urls == [RELEASE_API, ASSET_API, SIGNED_CSV]
    assert not any("/releases/download/" in url for url in news_server.urls)


def test_it_asks_for_the_right_representations(
    source: NflverseStatsSource, news_server: NewsServer
) -> None:
    news_server.route(SIGNED_CSV, HEADER + row(name="Justin Jefferson", position="WR", team="MIN"))
    source.fetch()
    release, asset, signed = news_server.requests
    assert release.headers["accept"] == "application/vnd.github+json"
    assert asset.headers["accept"] == "application/octet-stream"
    assert signed.url.host == "release-assets.githubusercontent.com"


def test_the_redirect_target_is_robots_checked_and_can_block_the_download(
    news_http_factory: Factory, news_server: NewsServer, matcher: Matcher
) -> None:
    news_server.route(
        "https://release-assets.githubusercontent.com/robots.txt", "User-agent: *\nDisallow: /\n"
    )
    guarded = news_http_factory(guard=RobotsGate(news_http_factory()).check)
    with pytest.raises(BlockedError, match="release-assets"):
        NflverseStatsSource(guarded, matcher, season=2026).fetch()
    assert SIGNED_CSV not in news_server.urls


def test_the_signed_url_is_not_what_gets_cached(
    news_http_factory: Factory, news_server: NewsServer, matcher: Matcher, tmp_path: Path
) -> None:
    news_server.route(SIGNED_CSV, HEADER + row(name="Justin Jefferson", position="WR", team="MIN"))
    cached = NflverseStatsSource(news_http_factory(cache_dir=tmp_path), matcher, season=2026)
    cached.fetch()
    cached.fetch()
    assert news_server.urls == [RELEASE_API, ASSET_API, SIGNED_CSV]


def test_a_season_with_no_file_yet_is_a_clear_source_error(
    news_http_factory: Factory, matcher: Matcher
) -> None:
    with pytest.raises(SourceError, match=r"stats_player_week_2027\.csv"):
        NflverseStatsSource(news_http_factory(), matcher, season=2027).fetch()


def test_the_opponent_is_kept_and_the_old_column_names_still_read(
    source: NflverseStatsSource, news_server: NewsServer
) -> None:
    news_server.route(
        SIGNED_CSV, HEADER + row(name="Justin Jefferson", position="WR", team="MIN", opponent="LA")
    )
    [actual] = source.fetch()
    assert (actual.team, actual.opponent) == ("MIN", "LAR")  # nflverse's LA is Sleeper's LAR
    old = HEADER.replace(",team,", ",recent_team,").replace(
        "passing_interceptions", "interceptions"
    )
    news_server.route(
        SIGNED_CSV, old + row(name="Josh Allen", position="QB", team="BUF", interceptions="2")
    )
    [allen] = NflverseStatsSource(source._http, source._matcher, season=2026).fetch()
    assert allen.team == "BUF" and allen.stats.pass_int == 2
