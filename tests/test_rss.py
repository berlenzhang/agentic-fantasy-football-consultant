import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from conftest import ESPN_FEED, NINERS_FEED, FakeClock, NewsServer
from ffa.data.feeds_config import FeedConfig
from ffa.data.news import SourceError
from ffa.data.robots import RobotsGate
from ffa.data.rss import MAX_ITEMS_PER_FEED, RssSource, strip_html
from ffa.http import BlockedError, HttpClient, HttpError

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=UTC)
Factory = Callable[..., HttpClient]


def feed(url: str = ESPN_FEED, **extra: object) -> FeedConfig:
    return FeedConfig.model_validate({"name": "ESPN NFL", "url": url, **extra})


def rss(*items: str) -> str:
    body = "".join(f"<item>{i}</item>" for i in items)
    return (
        f'<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>{body}</channel></rss>'
    )


def entry(
    title: str | None = "Headline",
    link: str | None = "https://x.test/1",
    date: str | None = None,
    summary: str | None = None,
) -> str:
    parts = []
    if title is not None:
        parts.append(f"<title>{title}</title>")
    if link is not None:
        parts.append(f"<link>{link}</link>")
    if date is not None:
        parts.append(f"<pubDate>{date}</pubDate>")
    if summary is not None:
        parts.append(f"<description>{summary}</description>")
    return "".join(parts)


def rfc822(moment: datetime) -> str:
    return moment.strftime("%a, %d %b %Y %H:%M:%S +0000")


@pytest.fixture
def http(news_http_factory: Factory) -> HttpClient:
    return news_http_factory()


# -- parsing recorded feeds -------------------------------------------------------------------


def test_an_rss_feed_becomes_raw_items(http: HttpClient) -> None:
    items = RssSource(feed(), http).fetch(now=NOW)
    assert len(items) == 3
    first = items[0]
    assert first.source == "rss:ESPN NFL"
    assert first.headline == "Commanders QB Daniels dislocates elbow, set for more tests"
    assert first.url.startswith("https://www.espn.com/")
    assert first.fetched_at == NOW and first.team_hint is None
    # ESPN stamps "03:00:49 EST"; that is 08:00:49 UTC.
    assert first.published_at == datetime(2026, 9, 21, 8, 0, 49, tzinfo=UTC)
    assert "<" not in first.summary and first.summary


def test_an_atom_feed_works_too_and_double_encoded_entities_are_repaired(
    http: HttpClient,
) -> None:
    items = RssSource(feed(NINERS_FEED), http).fetch(now=NOW)
    assert items[0].published_at == datetime(2026, 9, 21, 0, 10, tzinfo=UTC)
    purdy = next(i for i in items if "Brock Purdy" in i.headline)
    # The feed says 49ers&#8217; (double-encoded); a reader should see the apostrophe.
    assert (
        purdy.headline
        == "Brock Purdy was nearly perfect in the 49ers\u2019 blowout win over the Dolphins"
    )
    assert "&#" not in purdy.headline and "&#" not in purdy.summary


def test_a_team_feed_passes_its_team_to_the_items(http: HttpClient) -> None:
    items = RssSource(feed(NINERS_FEED, kind="team", team="SF"), http).fetch(now=NOW)
    assert {i.team_hint for i in items} == {"SF"}


def test_the_source_name_identifies_the_feed(http: HttpClient) -> None:
    assert RssSource(feed(), http).name == "rss:ESPN NFL"


# -- dates ---------------------------------------------------------------------------------------


def test_a_future_dated_item_is_clamped_to_now(
    http: HttpClient, news_server: NewsServer, caplog: pytest.LogCaptureFixture
) -> None:
    # ESPN's real feed runs ahead of the clock.
    ahead = rfc822(NOW + timedelta(hours=1))
    news_server.route("https://x.test/f", rss(entry(date=ahead)))
    with caplog.at_level(logging.INFO, logger="ffa.data.rss"):
        (item,) = RssSource(feed("https://x.test/f"), http).fetch(now=NOW)
    assert item.published_at == NOW
    assert "dated in the future" in caplog.text


def test_a_few_minutes_of_clock_skew_is_left_alone(
    http: HttpClient, news_server: NewsServer
) -> None:
    slightly_ahead = NOW + timedelta(minutes=3)
    news_server.route("https://x.test/f", rss(entry(date=rfc822(slightly_ahead))))
    (item,) = RssSource(feed("https://x.test/f"), http).fetch(now=NOW)
    assert item.published_at == slightly_ahead


def test_an_undated_item_is_timed_at_fetch_and_warned_about(
    http: HttpClient, news_server: NewsServer, caplog: pytest.LogCaptureFixture
) -> None:
    news_server.route("https://x.test/f", rss(entry(date=None)))
    with caplog.at_level(logging.WARNING, logger="ffa.data.rss"):
        (item,) = RssSource(feed("https://x.test/f"), http).fetch(now=NOW)
    assert item.published_at == NOW
    assert "no date" in caplog.text and "rss:ESPN NFL" in caplog.text


def test_atom_updated_is_used_when_there_is_no_published(
    http: HttpClient, news_server: NewsServer
) -> None:
    atom = (
        '<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>T</title>'
        '<link href="https://x.test/a"/><updated>2026-09-20T10:00:00Z</updated></entry></feed>'
    )
    news_server.route("https://x.test/f", atom)
    (item,) = RssSource(feed("https://x.test/f"), http).fetch(now=NOW)
    assert item.published_at == datetime(2026, 9, 20, 10, 0, tzinfo=UTC)


# -- content -------------------------------------------------------------------------------------


def test_headlines_and_urls_are_kept_as_published(
    http: HttpClient, news_server: NewsServer
) -> None:
    title = "Kelce  questionable:   'Sunday'  &amp; more"
    news_server.route(
        "https://x.test/f", rss(entry(title=title, link="https://x.test/a?b=1&amp;c=2"))
    )
    (item,) = RssSource(feed("https://x.test/f"), http).fetch(now=NOW)
    assert item.headline == "Kelce questionable: 'Sunday' & more"  # only whitespace and entities
    assert item.url == "https://x.test/a?b=1&c=2"


def test_items_without_a_title_or_link_are_skipped_and_duplicates_dropped(
    http: HttpClient, news_server: NewsServer
) -> None:
    news_server.route(
        "https://x.test/f",
        rss(
            entry(title="Keep", link="https://x.test/1"),
            entry(title=None, link="https://x.test/2"),
            entry(title="No link", link=None),
            entry(title="Blank", link="  "),
            entry(title="Repeat of Keep", link="https://x.test/1"),
        ),
    )
    items = RssSource(feed("https://x.test/f"), http).fetch(now=NOW)
    assert [i.headline for i in items] == ["Keep"]


def test_a_feed_is_capped_at_the_newest_fifty_items(
    http: HttpClient, news_server: NewsServer
) -> None:
    many = [
        entry(title=f"T{n}", link=f"https://x.test/{n}") for n in range(MAX_ITEMS_PER_FEED + 10)
    ]
    news_server.route("https://x.test/f", rss(*many))
    items = RssSource(feed("https://x.test/f"), http).fetch(now=NOW)
    assert len(items) == MAX_ITEMS_PER_FEED
    assert items[0].headline == "T0"


@pytest.mark.parametrize(
    ("markup", "text"),
    [
        ("<p>Hello&nbsp;<b>world</b></p>", "Hello world"),
        ("Tom &amp; Jerry", "Tom & Jerry"),
        ("49ers&#8217; win", "49ers\u2019 win"),
        ("49ers&amp;#8217; win", "49ers\u2019 win"),  # double-encoded
        ("  many \n\n spaces\t here ", "many spaces here"),
        ('<a href="https://x.test">link text</a> after', "link text after"),
        ("", ""),
    ],
)
def test_strip_html_gives_the_visible_text(markup: str, text: str) -> None:
    assert strip_html(markup) == text


# -- failures ------------------------------------------------------------------------------------


def test_something_that_is_not_a_feed_is_a_source_error(
    http: HttpClient, news_server: NewsServer
) -> None:
    news_server.route("https://x.test/f", "<html><body>Maintenance</body></html>")
    with pytest.raises(SourceError, match="not a readable feed"):
        RssSource(feed("https://x.test/f"), http).fetch(now=NOW)


def test_an_empty_response_is_a_source_error(http: HttpClient, news_server: NewsServer) -> None:
    # ESPN once answered 200 with no body; feedparser then has no `version` at all.
    news_server.route("https://x.test/f", "")
    with pytest.raises(SourceError, match="empty response"):
        RssSource(feed("https://x.test/f"), http).fetch(now=NOW)


def test_a_valid_feed_with_no_items_is_empty_not_an_error(
    http: HttpClient, news_server: NewsServer
) -> None:
    news_server.route("https://x.test/f", rss())
    assert RssSource(feed("https://x.test/f"), http).fetch(now=NOW) == []


def test_http_errors_propagate(http: HttpClient, news_server: NewsServer) -> None:
    news_server.fail(ESPN_FEED, 503)
    with pytest.raises(HttpError):
        RssSource(feed(), http).fetch(now=NOW)


def test_redirected_feeds_are_followed(http: HttpClient, news_server: NewsServer) -> None:
    news_server.redirect("https://x.test/old", ESPN_FEED)
    assert len(RssSource(feed("https://x.test/old"), http).fetch(now=NOW)) == 3


def test_feeds_are_cached_for_a_while(
    news_http_factory: Factory, news_server: NewsServer, tmp_path: Path
) -> None:
    source = RssSource(feed(), news_http_factory(cache_dir=tmp_path))
    source.fetch(now=NOW)
    source.fetch(now=NOW)
    assert news_server.urls.count(ESPN_FEED) == 1


# -- robots.txt ----------------------------------------------------------------------------------


def test_a_feed_that_robots_txt_disallows_is_never_requested(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    news_server.route("https://www.espn.com/robots.txt", "User-agent: *\nDisallow: /espn/rss/\n")
    gate = RobotsGate(news_http_factory())
    guarded = news_http_factory(guard=gate.check)
    with pytest.raises(BlockedError, match=r"robots\.txt"):
        RssSource(feed(), guarded).fetch(now=NOW)
    assert ESPN_FEED not in news_server.urls
    assert news_server.urls == ["https://www.espn.com/robots.txt"]


def test_a_feed_robots_txt_allows_is_fetched(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    news_server.route("https://www.espn.com/robots.txt", "User-agent: *\nDisallow: /search/\n")
    guarded = news_http_factory(guard=RobotsGate(news_http_factory()).check)
    assert len(RssSource(feed(), guarded).fetch(now=NOW)) == 3


def test_robots_txt_that_cannot_be_read_blocks_the_feed(
    news_http_factory: Factory, news_server: NewsServer
) -> None:
    news_server.fail("https://www.espn.com/robots.txt", 503)
    guarded = news_http_factory(guard=RobotsGate(news_http_factory()).check)
    with pytest.raises(BlockedError, match="unreachable"):
        RssSource(feed(), guarded).fetch(now=NOW)


def test_fake_clock_is_used_only_for_sleeping(clock: FakeClock) -> None:
    assert clock.sleeps == []  # the throttle is off in these tests; nothing waited
