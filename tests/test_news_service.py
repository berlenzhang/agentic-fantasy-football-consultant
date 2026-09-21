import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest

from conftest import ESPN_FEED, NINERS_FEED, NewsServer
from ffa.data.feeds_config import FeedConfig, NewsConfig, SourceToggles
from ffa.data.matching import Matcher
from ffa.data.news import PlayerHints, RawNewsItem
from ffa.data.news_service import NewsService, collect_news
from ffa.http import HttpClient
from ffa.sleeper.models import Player

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=UTC)
Factory = Callable[..., HttpClient]


def player(pid: str, name: str, team: str, position: str = "WR", **extra: object) -> Player:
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
    p.player_id: p
    for p in [
        player("1", "Patrick Mahomes", "KC", "QB"),
        player("2", "Travis Kelce", "KC", "TE"),
        player("3", "Mike Williams", "NYJ"),
        player("4", "Mike Williams", "LAC"),
    ]
}


def raw(
    headline: str,
    *,
    source: str = "wire",
    hours_ago: float = 1.0,
    url: str | None = None,
    hints: PlayerHints | None = None,
) -> RawNewsItem:
    return RawNewsItem(
        source=source,
        url=url or f"https://x.test/{abs(hash(headline)) % 10**6}",
        published_at=NOW - timedelta(hours=hours_ago),
        headline=headline,
        summary="a summary",
        fetched_at=NOW,
        hints=hints,
    )


class FakeSource:
    def __init__(self, name: str, items: list[RawNewsItem] | None = None, error: str | None = None):
        self.name = name
        self._items = items or []
        self._error = error

    def fetch(self, *, now: datetime) -> list[RawNewsItem]:
        if self._error:
            raise RuntimeError(self._error)
        return list(self._items)


@pytest.fixture(scope="module")
def matcher() -> Matcher:
    return Matcher(PLAYERS)


# -- isolating failures ----------------------------------------------------------------------


def test_a_failing_source_does_not_stop_the_others(
    matcher: Matcher, caplog: pytest.LogCaptureFixture
) -> None:
    sources = [
        FakeSource("broken", error="feed exploded"),
        FakeSource("fine", [raw("Patrick Mahomes practices")]),
    ]
    with caplog.at_level(logging.WARNING, logger="ffa.data.news_service"):
        report = collect_news(sources, matcher, now=NOW)
    assert report.sources_ok == ["fine"]
    assert report.sources_failed == {"broken": "feed exploded"}
    assert [i.player_id for i in report.items] == ["1"]
    assert "broken" in caplog.text and "feed exploded" in caplog.text


def test_failures_become_degraded_flags_for_the_run(matcher: Matcher) -> None:
    report = collect_news(
        [FakeSource("a", error="x"), FakeSource("b", error="y")], matcher, now=NOW
    )
    assert report.degraded_flags == ["news_source_failed:a", "news_source_failed:b"]
    assert collect_news([FakeSource("ok")], matcher, now=NOW).degraded_flags == []


# -- matching and unmatched ---------------------------------------------------------------------


def test_a_matched_item_carries_everything_needed_to_cite_it(matcher: Matcher) -> None:
    item = raw(
        "Patrick Mahomes limited in practice", source="rss:ESPN NFL", url="https://espn.test/a"
    )
    (news,) = collect_news([FakeSource("s", [item])], matcher, now=NOW).items
    assert news.player_id == "1"
    assert (news.source, news.url) == ("rss:ESPN NFL", "https://espn.test/a")
    assert news.headline == item.headline and news.summary == "a summary"
    assert news.published_at == item.published_at and news.fetched_at == NOW
    assert news.confidence == 0.85 and news.match == "exact"


def test_one_item_about_two_players_becomes_two_news_items(matcher: Matcher) -> None:
    report = collect_news(
        [FakeSource("s", [raw("Patrick Mahomes and Travis Kelce practice")])], matcher, now=NOW
    )
    assert sorted(i.player_id for i in report.items) == ["1", "2"]
    assert report.unmatched == []


def test_unmatched_items_are_kept_with_a_reason_and_logged_not_dropped(
    matcher: Matcher, caplog: pytest.LogCaptureFixture
) -> None:
    item = raw("Weather delays kickoff in Green Bay", source="rss:Wire", url="https://wire.test/w")
    with caplog.at_level(logging.INFO, logger="ffa.news.unmatched"):
        report = collect_news([FakeSource("s", [item])], matcher, now=NOW)
    assert report.items == []
    (entry,) = report.unmatched
    assert entry.item == item and entry.reason == "no player mentioned"
    line = caplog.text
    assert "unmatched" in line and "Weather delays kickoff" in line
    assert "rss:Wire" in line and "https://wire.test/w" in line and "no player mentioned" in line


def test_an_ambiguous_item_says_which_players_it_could_be(matcher: Matcher) -> None:
    report = collect_news(
        [FakeSource("s", [raw("Mike Williams limited in practice")])], matcher, now=NOW
    )
    (entry,) = report.unmatched
    assert "ambiguous" in entry.reason and "Mike Williams" in entry.reason


def test_a_weak_match_is_unmatched_with_its_score(matcher: Matcher) -> None:
    report = collect_news(
        [FakeSource("s", [raw("Patrick Mahomes practices")])], matcher, now=NOW, min_confidence=0.9
    )
    (entry,) = report.unmatched
    assert entry.reason == "only weak matches (best 0.85, below 0.90)"
    assert report.items == []


def test_structured_items_that_match_nothing_say_why(matcher: Matcher) -> None:
    item = raw("row", hints=PlayerHints(name="Nobody Real", team="KC"))
    (entry,) = collect_news([FakeSource("s", [item])], matcher, now=NOW).unmatched
    assert entry.reason == "no indexed player named 'Nobody Real' on KC"


def test_repeated_items_are_counted_once(matcher: Matcher) -> None:
    item = raw("Patrick Mahomes practices")
    report = collect_news(
        [FakeSource("s", [item, item]), FakeSource("t", [item])], matcher, now=NOW
    )
    assert len(report.items) == 1


def test_items_come_out_newest_first(matcher: Matcher) -> None:
    older = raw("Patrick Mahomes older", hours_ago=10)
    newer = raw("Travis Kelce newer", hours_ago=1)
    report = collect_news([FakeSource("s", [older, newer])], matcher, now=NOW)
    assert [i.headline for i in report.items] == ["Travis Kelce newer", "Patrick Mahomes older"]


# -- the service, end to end over recorded feeds -----------------------------------------------


def service_for(config: NewsConfig, news_http_factory: Factory) -> NewsService:
    return NewsService(config, news_http_factory())


ALL_PLAYERS = {
    p.player_id: p
    for p in [
        player("10", "Puka Nacua", "LAR"),
        player("11", "Michael Penix", "ATL", "QB"),
        player("12", "Trey McBride", "ARI", "TE"),
        player("13", "TreVeyon Henderson", "NE", "RB"),
        player("14", "Brock Purdy", "SF", "QB"),
        player("15", "Jayden Daniels", "WAS", "QB"),
        player(
            "16", "Injured Ivan", "KC", "WR", injury_status="Out", news_updated=1_790_000_000_000
        ),
    ]
}


def test_the_sources_follow_the_config(news_http_factory: Factory) -> None:
    feeds = [
        FeedConfig(name="A", url=ESPN_FEED),
        FeedConfig(name="B", url=NINERS_FEED, enabled=False),
    ]
    everything = service_for(NewsConfig(feeds=feeds), news_http_factory)
    names = [s.name for s in everything.sources(ALL_PLAYERS, season=2026)]
    assert names == ["sleeper-injuries", "nfl-injury-report", "rss:A"]  # B is disabled

    off = NewsConfig(
        sources=SourceToggles(sleeper_injuries=False, nflverse_injuries=False), feeds=feeds
    )
    assert [
        s.name for s in service_for(off, news_http_factory).sources(ALL_PLAYERS, season=2026)
    ] == ["rss:A"]


def test_all_sources_together_over_recorded_data(news_http_factory: Factory) -> None:
    config = NewsConfig(
        feeds=[
            FeedConfig(name="ESPN NFL", url=ESPN_FEED),
            FeedConfig(name="Niners Nation", url=NINERS_FEED, kind="team", team="SF"),
        ]
    )
    report = service_for(config, news_http_factory).collect(ALL_PLAYERS, season=2026, now=NOW)

    assert report.sources_failed == {}
    assert report.sources_ok == [
        "sleeper-injuries",
        "nfl-injury-report",
        "rss:ESPN NFL",
        "rss:Niners Nation",
    ]
    by = {(i.player_id, i.source): i for i in report.items}
    nacua = by[("10", "nfl-injury-report")]
    assert nacua.confidence == 0.95 and nacua.match == "name+team"  # "LA" -> LAR
    assert by[("11", "nfl-injury-report")].match == "name+team"  # "Michael Penix Jr."
    assert by[("14", "rss:Niners Nation")].confidence == 1.0  # a Niners feed about a 49er
    assert by[("15", "rss:ESPN NFL")]  # "Commanders QB Daniels dislocates elbow"
    assert by[("16", "sleeper-injuries")].match == "source_id"
    assert any("Steichen" in u.item.headline for u in report.unmatched)


def test_a_dead_feed_is_reported_and_the_rest_still_work(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    news_server.fail(ESPN_FEED, 503)
    config = NewsConfig(
        feeds=[
            FeedConfig(name="ESPN NFL", url=ESPN_FEED),
            FeedConfig(name="Niners", url=NINERS_FEED),
        ]
    )
    report = service_for(config, news_http_factory).collect(ALL_PLAYERS, season=2026, now=NOW)
    assert list(report.sources_failed) == ["rss:ESPN NFL"]
    assert "rss:Niners" in report.sources_ok and "nfl-injury-report" in report.sources_ok
    assert report.items  # and there is still news from the healthy sources


def test_a_rostered_player_who_was_cut_is_still_covered(news_http_factory: Factory) -> None:
    # No NFL team, but he is on your roster and injured: the service hands your roster ids to
    # the sources, so his Sleeper injury item is produced and matched.
    cut = player("20", "Cut Carl", "KC", injury_status="IR", news_updated=1_790_000_000_000)
    cut = cut.model_copy(update={"team": None})
    config = NewsConfig(sources=SourceToggles(nflverse_injuries=False))
    service = service_for(config, news_http_factory)

    with_roster = service.collect({"20": cut}, season=2026, roster_ids={"20"}, now=NOW)
    assert [(i.player_id, i.match) for i in with_roster.items] == [("20", "source_id")]

    without = service.collect({"20": cut}, season=2026, roster_ids=set(), now=NOW)
    assert without.items == []  # an unrostered, team-less player is not news
