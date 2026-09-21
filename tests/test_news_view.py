from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

from ffa.data.news import NewsItem
from ffa.data.news_view import items_touching, render_news
from ffa.sleeper.models import Player

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=UTC)
NEW_YORK = ZoneInfo("America/New_York")


def news(
    pid: str, headline: str, hours_ago: float, source: str = "rss:ESPN NFL", **extra: object
) -> NewsItem:
    fields: dict[str, object] = {
        "player_id": pid,
        "source": source,
        "url": f"https://x.test/{headline.replace(' ', '-')}",
        "published_at": NOW - timedelta(hours=hours_ago),
        "headline": headline,
        "summary": "The publisher's summary text.",
        "fetched_at": NOW,
        "confidence": 0.85,
        "match": "exact",
    }
    return NewsItem.model_validate(fields | extra)


PLAYERS = {
    "1": Player.model_validate(
        {"player_id": "1", "full_name": "Pat Injured", "team": "KC", "position": "QB",
         "injury_status": "Questionable", "injury_body_part": "Knee"}
    ),
    "2": Player.model_validate(
        {"player_id": "2", "full_name": "Rae Runner", "team": "SF", "position": "RB"}
    ),
}  # fmt: skip


def test_only_recent_items_about_the_roster_are_selected() -> None:
    items = [
        news("1", "recent", 2),
        news("1", "old", 30),
        news("2", "other players", 1),
        news("9", "not on the roster", 1),
    ]
    picked = items_touching(items, {"1", "2"}, now=NOW, hours=24)
    assert [i.headline for i in picked] == ["recent", "other players"]


def test_the_window_edge_is_inclusive_and_the_window_is_adjustable() -> None:
    items = [news("1", "exactly a day", 24), news("1", "just over", 24.01)]
    assert [i.headline for i in items_touching(items, {"1"}, now=NOW, hours=24)] == [
        "exactly a day"
    ]
    assert len(items_touching(items, {"1"}, now=NOW, hours=48)) == 2


def test_nothing_selected_renders_a_placeholder() -> None:
    assert render_news([], PLAYERS, tz=UTC) == "  (nothing in this window)"


def test_items_are_grouped_by_player_with_source_confidence_headline_and_link() -> None:
    text = render_news(
        [
            news("1", "First", 3),
            news("1", "Second", 1, source="sleeper-injuries"),
            news("2", "Third", 2),
        ],
        PLAYERS,
        tz=UTC,
    )
    lines = text.splitlines()
    assert lines[0] == "  Pat Injured (QB, KC)  [Questionable (Knee)]"
    assert "Second" in text and "sleeper-injuries · confidence 0.85 (exact)" in text
    assert "https://x.test/Second" in text
    assert text.index("Pat Injured") < text.index(
        "Rae Runner"
    )  # the player with the newest item is first
    assert text.index("Second") < text.index("First")  # newest item first within a player
    assert "  Rae Runner (RB, SF)\n" in text  # no injury tag when healthy


def test_the_rss_prefix_is_dropped_so_the_publisher_is_named_plainly() -> None:
    assert "ESPN NFL · confidence" in render_news([news("1", "H", 1)], PLAYERS, tz=UTC)
    assert "rss:" not in render_news([news("1", "H", 1)], PLAYERS, tz=UTC)


def test_summaries_are_shown_only_when_asked() -> None:
    item = news("1", "H", 1)
    assert "The publisher's summary text." not in render_news([item], PLAYERS, tz=UTC)
    assert "The publisher's summary text." in render_news([item], PLAYERS, tz=UTC, summaries=True)


def test_times_are_shown_in_the_users_timezone() -> None:
    noon_utc = news("1", "H", 0)
    assert "Mon Sep 21 12:00 UTC" in render_news([noon_utc], PLAYERS, tz=UTC)
    assert "Mon Sep 21 08:00 EDT" in render_news([noon_utc], PLAYERS, tz=NEW_YORK)


def test_an_unknown_player_is_still_shown() -> None:
    assert "Unknown player 999" in render_news([news("999", "H", 1)], PLAYERS, tz=UTC)
