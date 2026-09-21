from datetime import UTC, datetime, timedelta

from ffa.data.matching import Matcher
from ffa.data.sleeper_injuries import SOURCE_NAME, SOURCE_URL, SleeperInjurySource
from ffa.sleeper.models import Player

NOW = datetime(2026, 9, 21, 12, 0, tzinfo=UTC)


def ms(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def ago(**delta: float) -> int:
    return ms(NOW - timedelta(**delta))


def player(pid: str, name: str, team: str | None, position: str = "WR", **extra: object) -> Player:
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


FUTURE = ago(hours=-5)  # Sleeper claiming news from five hours from now
PLAYERS = {
    p.player_id: p
    for p in [
        player(
            "1", "Pat Injured", "KC", "QB", injury_status="Questionable",
            injury_body_part="Hamstring", injury_notes="Limited in practice Thursday.",
            news_updated=ago(hours=3),
        ),
        player("2", "Rae Out", "SF", "RB", injury_status="Out", news_updated=ago(hours=30)),
        player("3", "Hal Healthy", "DAL", "TE"),  # no injury_status
        player("4", "Ian Lineman", "KC", "OL", injury_status="Out"),  # not a fantasy position
        player("5", "Cut Player", None, "WR", injury_status="IR", news_updated=ago(days=2)),
        player("6", "Fred Future", "GB", "WR", injury_status="Doubtful", news_updated=FUTURE),
        player("7", "Unstamped Ursula", "NE", "WR", injury_status="Questionable"),
    ]
}  # fmt: skip


def fetch(**kwargs: object) -> dict[str, object]:
    items = SleeperInjurySource(PLAYERS, **kwargs).fetch(now=NOW)  # type: ignore[arg-type]
    return {i.player_id or "": i for i in items}


def test_only_injured_fantasy_players_on_a_team_become_items() -> None:
    assert set(fetch()) == {"1", "2", "6", "7"}  # no healthy, lineman, or team-less player


def test_a_rostered_player_without_a_team_can_be_included() -> None:
    assert "5" in fetch(include=["5"])


def test_the_item_says_who_and_what_and_cites_sleeper() -> None:
    item = fetch()["1"]
    assert item.source == SOURCE_NAME == "sleeper-injuries"  # type: ignore[attr-defined]
    assert item.url == SOURCE_URL  # type: ignore[attr-defined]
    assert item.headline == "Pat Injured (QB, KC): Questionable - Hamstring"  # type: ignore[attr-defined]
    assert item.summary == "Limited in practice Thursday."  # type: ignore[attr-defined]
    assert item.player_id == "1" and item.fetched_at == NOW  # type: ignore[attr-defined]


def test_a_status_without_a_body_part_or_notes_is_still_clear() -> None:
    item = fetch()["2"]
    assert item.headline == "Rae Out (RB, SF): Out"  # type: ignore[attr-defined]
    assert item.summary == ""  # type: ignore[attr-defined]


def test_the_item_is_timed_by_sleepers_news_updated() -> None:
    assert fetch()["1"].published_at == NOW - timedelta(hours=3)  # type: ignore[attr-defined]
    assert fetch()["2"].published_at == NOW - timedelta(hours=30)  # type: ignore[attr-defined]


def test_a_missing_or_future_timestamp_falls_back_to_now() -> None:
    assert fetch()["7"].published_at == NOW  # type: ignore[attr-defined]
    assert fetch()["6"].published_at == NOW  # type: ignore[attr-defined]


def test_items_are_newest_first() -> None:
    items = SleeperInjurySource(PLAYERS).fetch(now=NOW)
    assert [i.published_at for i in items] == sorted((i.published_at for i in items), reverse=True)


def test_the_matcher_takes_these_as_certain_because_the_player_id_is_known() -> None:
    matcher = Matcher(PLAYERS)
    (raw,) = (i for i in SleeperInjurySource(PLAYERS).fetch(now=NOW) if i.player_id == "1")
    (match,) = matcher.match(raw).matches
    assert (match.player_id, match.confidence, match.method) == ("1", 1.0, "source_id")


def test_an_empty_player_map_gives_no_items() -> None:
    assert SleeperInjurySource({}).fetch(now=NOW) == []
