"""`ffa news` end to end: fixture-backed Sleeper, fixture-backed feeds, no network."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from typer.testing import CliRunner

import ffa.cli
from conftest import LEAGUE_ID, MANAGER1_ID, FixtureServer, NewsServer, load_fixture
from ffa.cli import app
from ffa.data.feeds_config import ConfigError, FeedConfig, NewsConfig, SourceToggles
from ffa.data.news_service import NewsService
from ffa.http import HttpClient
from ffa.sleeper import SleeperClient

runner = CliRunner()
NOW = datetime(2026, 9, 21, 12, 0, tzinfo=UTC)
WIRE = "https://wire.test/feed"


def ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def rfc822(hours_ago: float) -> str:
    return (NOW - timedelta(hours=hours_ago)).strftime("%a, %d %b %Y %H:%M:%S +0000")


def item(title: str, hours_ago: float, summary: str = "") -> str:
    return (
        f"<item><title>{title}</title><link>https://wire.test/{abs(hash(title)) % 10**6}</link>"
        f"<pubDate>{rfc822(hours_ago)}</pubDate><description>{summary}</description></item>"
    )


def feed(*items: str) -> str:
    header = '<?xml version="1.0"?><rss version="2.0"><channel><title>Wire</title>'
    return header + "".join(items) + "</channel></rss>"


WIRE_FEED = feed(
    item("Lamar Jackson limited in Ravens practice", 2, "Jackson was limited with a sore ankle."),
    item("Alvin Kamara out again, Saints RB has a rib injury", 30),
    item("Stefon Diggs practices fully", 3),  # no team named, so a plain 0.85
    item("Saquon Barkley returns for the Eagles", 1),  # a real player, but not on this roster
    item("Weather delays kickoff in Green Bay", 1),  # no player at all
)


@pytest.fixture
def env(
    monkeypatch: pytest.MonkeyPatch,
    sleeper: SleeperClient,
    server: FixtureServer,
    news_server: NewsServer,
    news_http_factory: Callable[..., HttpClient],
) -> NewsServer:
    """`ffa news` as user 'manager1' (owner of roster 1), with the clock fixed at NOW."""
    server.overrides["user/manager1"] = {"user_id": MANAGER1_ID, "username": "manager1"}
    players = load_fixture("players__nfl")
    players["1352"]["news_updated"] = ms(NOW - timedelta(hours=2))  # Robert Woods: injured, no team
    server.overrides["players/nfl"] = players
    news_server.route(WIRE, WIRE_FEED)

    config = NewsConfig(
        sources=SourceToggles(sleeper_injuries=True, nflverse_injuries=False),
        feeds=[FeedConfig(name="Test Wire", url=WIRE)],
    )
    service = NewsService(config, news_http_factory())
    monkeypatch.setenv("SLEEPER_USERNAME", "manager1")
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", LEAGUE_ID)
    monkeypatch.setattr(ffa.cli, "sleeper_client", lambda *, refresh=False: sleeper)
    monkeypatch.setattr(ffa.cli, "news_service", lambda *, refresh=False: service)
    monkeypatch.setattr(ffa.cli, "_utcnow", lambda: NOW)
    return news_server


def test_shows_recent_news_about_your_players_with_sources_and_links(env: NewsServer) -> None:
    result = runner.invoke(app, ["news"])
    assert result.exit_code == 0, result.output
    out = result.output
    assert f"[{LEAGUE_ID}]" in out and "Team 1" in out and "news from the last 24h" in out
    assert "Lamar Jackson (QB, BAL)" in out
    assert "Test Wire · confidence 1.00 (exact+team)" in out
    assert "Lamar Jackson limited in Ravens practice" in out
    assert "https://wire.test/" in out  # every item links back to its source
    assert "Mon Sep 21 06:00 EDT" in out  # 10:00 UTC (2h before NOW) in New York time


def test_includes_sleepers_injury_fields_even_for_a_rostered_player_with_no_team(
    env: NewsServer,
) -> None:
    out = runner.invoke(app, ["news"]).output
    assert "Robert Woods (WR, -)  [NA (Undisclosed)]" in out
    assert "sleeper-injuries · confidence 1.00 (source_id)" in out


def test_leaves_out_news_about_players_not_on_your_roster(env: NewsServer) -> None:
    out = runner.invoke(app, ["news"]).output
    assert "Barkley" not in out and "Eagles" not in out


def test_only_the_requested_window_is_shown(env: NewsServer) -> None:
    default = runner.invoke(app, ["news"]).output
    assert "Kamara" not in default  # 30 hours old
    wider = runner.invoke(app, ["news", "--hours", "48"]).output
    assert "Alvin Kamara (RB, NO)" in wider and "last 48h" in wider


def test_the_confidence_floor_can_be_raised(env: NewsServer) -> None:
    default = runner.invoke(app, ["news"]).output
    assert "Stefon Diggs (WR, WAS)" in default and "confidence 0.85 (exact)" in default
    strict = runner.invoke(app, ["news", "--min-confidence", "1.0"]).output
    assert "Lamar Jackson" in strict  # 1.00, with the Ravens named beside him
    assert "Diggs" not in strict  # a bare 0.85 name match falls below the floor


def test_summaries_appear_only_when_asked(env: NewsServer) -> None:
    assert "sore ankle" not in runner.invoke(app, ["news"]).output
    assert (
        "Jackson was limited with a sore ankle."
        in runner.invoke(app, ["news", "--summaries"]).output
    )


def test_says_how_many_items_could_not_be_tied_to_a_player(env: NewsServer) -> None:
    out = runner.invoke(app, ["news"]).output
    assert "sources: 2 ok, 0 failed" in out
    assert "1 item(s) not tied to any player (--show-unmatched lists them)" in out
    assert "Weather delays" not in out  # listed only on request


def test_unmatched_items_are_listed_with_reasons_on_request(env: NewsServer) -> None:
    out = runner.invoke(app, ["news", "--show-unmatched"]).output
    assert "[Test Wire] Weather delays kickoff in Green Bay" in out
    assert "why: no player mentioned" in out
    assert "--show-unmatched lists them" not in out


def test_a_broken_source_is_reported_and_the_rest_still_show(env: NewsServer) -> None:
    env.fail(WIRE, 503)
    result = runner.invoke(app, ["news"])
    assert result.exit_code == 0
    assert "warning: source rss:Test Wire failed" in result.output
    assert "sources: 1 ok, 1 failed" in result.output
    assert "Robert Woods" in result.output  # the Sleeper baseline still delivered


def test_exit_code_is_nonzero_when_every_source_fails(
    env: NewsServer, monkeypatch: pytest.MonkeyPatch, news_http_factory: Callable[..., HttpClient]
) -> None:
    env.fail(WIRE, 503)
    only_wire = NewsConfig(
        sources=SourceToggles(sleeper_injuries=False, nflverse_injuries=False),
        feeds=[FeedConfig(name="Test Wire", url=WIRE)],
    )
    service = NewsService(only_wire, news_http_factory())
    monkeypatch.setattr(ffa.cli, "news_service", lambda *, refresh=False: service)
    result = runner.invoke(app, ["news"])
    assert result.exit_code == 1
    assert "sources: 0 ok, 1 failed" in result.output


def test_only_reads_from_everything_it_talks_to(env: NewsServer, server: FixtureServer) -> None:
    runner.invoke(app, ["news"])
    assert {r.method for r in env.requests} == {"GET"}
    assert {r.method for r in server.requests} == {"GET"}


# -- setup errors ---------------------------------------------------------------------------------


def test_requires_a_username(env: NewsServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLEEPER_USERNAME")
    result = runner.invoke(app, ["news"])
    assert result.exit_code != 0 and "SLEEPER_USERNAME" in result.output


def test_an_unknown_sleeper_user_is_a_clear_error(env: NewsServer, server: FixtureServer) -> None:
    server.overrides["user/manager1"] = None
    result = runner.invoke(app, ["news"])
    assert result.exit_code == 1 and "no user named 'manager1'" in result.output


def test_a_user_without_a_roster_in_the_league_exits_nonzero(
    env: NewsServer, server: FixtureServer
) -> None:
    server.overrides["user/manager1"] = {"user_id": "424242", "username": "manager1"}
    result = runner.invoke(app, ["news"])
    assert result.exit_code == 1 and f"no roster for you in league {LEAGUE_ID}" in result.output


def test_a_sleeper_outage_is_a_clean_error(env: NewsServer, server: FixtureServer) -> None:
    server.fail_with = 503
    result = runner.invoke(app, ["news"])
    assert result.exit_code == 1 and "Sleeper request failed" in result.output


def test_a_bad_news_config_is_a_clean_error(
    env: NewsServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*, refresh: bool = False) -> NewsService:
        raise ConfigError("/x/news.yaml is invalid: feeds.0.team: not an NFL team")

    monkeypatch.setattr(ffa.cli, "news_service", broken)
    result = runner.invoke(app, ["news"])
    assert result.exit_code == 1 and "feeds.0.team" in result.output


def test_an_invalid_timezone_is_rejected(env: NewsServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TIMEZONE", "Mars/Olympus_Mons")
    result = runner.invoke(app, ["news"])
    assert result.exit_code != 0 and "TIMEZONE" in result.output


def test_the_league_option_overrides_the_configured_leagues(
    env: NewsServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", "999")
    result = runner.invoke(app, ["news", "--league-id", LEAGUE_ID])
    assert result.exit_code == 0 and LEAGUE_ID in result.output
