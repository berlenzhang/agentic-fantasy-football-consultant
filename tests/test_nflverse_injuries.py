from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from conftest import ASSET_API, RELEASE_API, SIGNED_CSV, NewsServer
from ffa.data.matching import Matcher
from ffa.data.news import PlayerHints, RawNewsItem, SourceError
from ffa.data.nflverse_injuries import REPORT_URL, SOURCE_NAME, NflverseInjurySource
from ffa.data.robots import RobotsGate
from ffa.http import BlockedError, HttpClient
from ffa.sleeper.models import Player

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=UTC)
Factory = Callable[..., HttpClient]

HEADER = (
    "season,season_type,game_type,team,week,gsis_id,position,full_name,first_name,last_name,"
    "report_primary_injury,report_secondary_injury,report_status,practice_primary_injury,"
    "practice_secondary_injury,practice_status\n"
)


@pytest.fixture
def source(news_http_factory: Factory) -> NflverseInjurySource:
    return NflverseInjurySource(news_http_factory(), season=2026)


def by_name(items: list) -> dict:  # type: ignore[type-arg]
    return {i.hints.name: i for i in items}


def test_only_the_latest_week_and_fantasy_positions_are_used(source: NflverseInjurySource) -> None:
    items = by_name(source.fetch(now=NOW))
    assert set(items) == {
        "Michael Penix Jr.",
        "Puka Nacua",
        "Davante Adams",
        "Trey McBride",
        "TreVeyon Henderson",
    }  # no week-1 rows, no guard (G) or safety (S)


def test_items_carry_the_official_fields_as_hints(source: NflverseInjurySource) -> None:
    nacua = by_name(source.fetch(now=NOW))["Puka Nacua"]
    assert nacua.source == SOURCE_NAME == "nfl-injury-report"
    assert nacua.url == REPORT_URL == "https://www.nfl.com/injuries/"
    assert (nacua.hints.name, nacua.hints.team, nacua.hints.position) == ("Puka Nacua", "LA", "WR")
    assert nacua.hints.gsis_id and nacua.player_id is None and nacua.fetched_at == NOW


def test_the_headline_gives_game_status_practice_and_injury(source: NflverseInjurySource) -> None:
    items = by_name(source.fetch(now=NOW))
    nacua, henderson = items["Puka Nacua"], items["TreVeyon Henderson"]
    assert nacua.headline.startswith(
        "Puka Nacua (LA WR) - Week 2 injury report: game status Questionable;"
    )
    assert "practice: Did not participate" in nacua.headline
    assert henderson.headline.startswith(
        "TreVeyon Henderson (NE RB) - Week 2 injury report: no game-day designation;"
    )
    assert "practice: Full" in henderson.headline


def test_every_item_credits_the_data_provenance(source: NflverseInjurySource) -> None:
    for item in source.fetch(now=NOW):
        assert "nflverse" in item.summary and "CC-BY-4.0" in item.summary


def test_items_are_dated_by_the_files_last_refresh_not_by_a_row(
    source: NflverseInjurySource,
) -> None:
    # The CSV has no per-row timestamps; the release lists when the asset was updated.
    dates = {i.published_at for i in source.fetch(now=NOW)}
    assert dates == {datetime(2026, 9, 21, 6, 1, 13, tzinfo=UTC)}


def sleeper_player(pid: str, name: str, team: str, position: str) -> Player:
    return Player.model_validate(
        {
            "player_id": pid,
            "full_name": name,
            "team": team,
            "position": position,
            "fantasy_positions": [position],
        }
    )


def report_row(name: str, team: str, position: str) -> RawNewsItem:
    return RawNewsItem(
        source="x",
        url="https://x.test",
        published_at=NOW,
        headline="h",
        fetched_at=NOW,
        hints=PlayerHints(name=name, team=team, position=position),
    )


def test_the_matcher_joins_these_rows_to_sleeper_players() -> None:
    # Real quirks: nflverse says "LA" for the Rams, and Penix has a "Jr." Sleeper omits.
    players = {
        "1": sleeper_player("1", "Puka Nacua", "LAR", "WR"),
        "2": sleeper_player("2", "Michael Penix", "ATL", "QB"),
    }
    matcher = Matcher(players)
    (nacua,) = matcher.match(report_row("Puka Nacua", "LA", "WR")).matches
    (penix,) = matcher.match(report_row("Michael Penix Jr.", "ATL", "QB")).matches
    assert (nacua.player_id, nacua.method) == ("1", "name+team")
    assert (penix.player_id, penix.method) == ("2", "name+team")


# -- how it talks to GitHub -----------------------------------------------------------------


def test_it_uses_the_api_route_and_never_the_robots_blocked_download_url(
    source: NflverseInjurySource, news_server: NewsServer
) -> None:
    source.fetch(now=NOW)
    assert news_server.urls == [RELEASE_API, ASSET_API, SIGNED_CSV]
    assert not any("/releases/download/" in url for url in news_server.urls)


def test_it_asks_for_the_right_representations_and_identifies_itself(
    source: NflverseInjurySource, news_server: NewsServer
) -> None:
    source.fetch(now=NOW)
    release, asset, signed = news_server.requests
    assert release.headers["accept"] == "application/vnd.github+json"
    assert asset.headers["accept"] == "application/octet-stream"
    assert release.headers["user-agent"] == asset.headers["user-agent"] == "ffa-news/test"
    assert signed.url.host == "release-assets.githubusercontent.com"


def test_the_redirect_target_is_robots_checked_and_can_block_the_download(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    news_server.route(
        "https://release-assets.githubusercontent.com/robots.txt", "User-agent: *\nDisallow: /\n"
    )
    guarded = news_http_factory(guard=RobotsGate(news_http_factory()).check)
    with pytest.raises(BlockedError, match="release-assets"):
        NflverseInjurySource(guarded, season=2026).fetch(now=NOW)
    assert SIGNED_CSV not in news_server.urls  # the signed URL was never requested


def test_the_signed_url_is_not_what_gets_cached(
    news_http_factory: Factory, news_server: NewsServer, tmp_path: Path
) -> None:
    cached = NflverseInjurySource(news_http_factory(cache_dir=tmp_path), season=2026)
    cached.fetch(now=NOW)
    cached.fetch(now=NOW)  # served from cache: the short-lived signed URL is not needed again
    assert news_server.urls == [RELEASE_API, ASSET_API, SIGNED_CSV]


# -- edge cases ----------------------------------------------------------------------------------


def test_a_season_with_no_file_yet_is_a_clear_source_error(
    news_http_factory: Factory,
) -> None:
    with pytest.raises(SourceError, match=r"injuries_2027\.csv"):
        NflverseInjurySource(news_http_factory(), season=2027).fetch(now=NOW)


def test_a_file_with_only_a_header_gives_no_items(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    news_server.route(SIGNED_CSV, HEADER)
    assert NflverseInjurySource(news_http_factory(), season=2026).fetch(now=NOW) == []


def test_a_row_without_a_gsis_id_has_no_id_hint(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    row = (
        "2026,REG,REG,KC,3,,WR,Some Receiver,Some,Receiver,Knee,,Questionable,Knee,,"
        "Limited Participation in Practice\n"
    )
    news_server.route(SIGNED_CSV, HEADER + row)
    (item,) = NflverseInjurySource(news_http_factory(), season=2026).fetch(now=NOW)
    assert item.hints is not None and item.hints.gsis_id is None
    assert "(Knee)" in item.headline


def test_a_byte_order_mark_at_the_start_of_the_file_is_tolerated(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    row = (
        "2026,REG,REG,KC,3,00-1,WR,Some Receiver,Some,Receiver,,,Out,,,"
        "Did Not Participate In Practice\n"
    )
    news_server.route(SIGNED_CSV, "﻿" + HEADER + row)
    assert len(NflverseInjurySource(news_http_factory(), season=2026).fetch(now=NOW)) == 1


def test_a_player_listed_in_two_weeks_appears_once_with_the_latest_report(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    rows = (
        "2026,REG,REG,KC,1,00-1,WR,Some Receiver,Some,Receiver,Knee,,Out,Knee,,"
        "Did Not Participate In Practice\n"
        "2026,REG,REG,KC,2,00-1,WR,Some Receiver,Some,Receiver,Knee,,Questionable,Knee,,"
        "Limited Participation in Practice\n"
        "2026,REG,REG,SF,1,00-2,RB,Only Early,Only,Early,Ankle,,Out,Ankle,,"
        "Did Not Participate In Practice\n"
    )
    news_server.route(SIGNED_CSV, HEADER + rows)
    items = NflverseInjurySource(news_http_factory(), season=2026).fetch(now=NOW)
    assert [i.hints.name for i in items if i.hints] == ["Some Receiver"]  # not "Only Early"
    assert "Week 2" in items[0].headline and "Questionable" in items[0].headline
    assert "Out" not in items[0].headline  # week 1's report is superseded
