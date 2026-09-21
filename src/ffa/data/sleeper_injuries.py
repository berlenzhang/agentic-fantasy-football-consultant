"""Baseline news: the injury fields Sleeper already publishes on every player.

No extra request: this reads the ``/players/nfl`` data the Sleeper client fetches once a
day, so it can be up to a day stale. Each player with an ``injury_status`` becomes one
item, timed by Sleeper's own ``news_updated`` (when Sleeper last touched that player's
news, which is not always when the injury changed).

The source knows the Sleeper player id, so items skip name matching entirely.
"""

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime

from ffa.data.matching import FANTASY_POSITIONS
from ffa.data.news import RawNewsItem
from ffa.sleeper.models import Player

SOURCE_NAME = "sleeper-injuries"
SOURCE_URL = "https://api.sleeper.app/v1/players/nfl"


class SleeperInjurySource:
    name = SOURCE_NAME

    def __init__(self, players: Mapping[str, Player], *, include: Iterable[str] = ()) -> None:
        """``include`` lists ids to cover even without an NFL team (e.g. rostered players)."""
        self._players = players
        self._include = set(include)

    def fetch(self, *, now: datetime) -> list[RawNewsItem]:
        items = [
            self._item(pid, player, now)
            for pid, player in self._players.items()
            if player.injury_status and self._relevant(pid, player)
        ]
        return sorted(items, key=lambda item: item.published_at, reverse=True)

    def _relevant(self, pid: str, player: Player) -> bool:
        fantasy = player.position in FANTASY_POSITIONS or any(
            p in FANTASY_POSITIONS for p in player.fantasy_positions
        )
        return fantasy and (player.team is not None or pid in self._include)

    @staticmethod
    def _item(pid: str, player: Player, now: datetime) -> RawNewsItem:
        detail = f" - {player.injury_body_part}" if player.injury_body_part else ""
        who = f"{player.display_name} ({player.position}, {player.team or 'no team'})"
        return RawNewsItem(
            source=SOURCE_NAME,
            url=SOURCE_URL,
            published_at=_published(player.news_updated, now),
            headline=f"{who}: {player.injury_status}{detail}",
            summary=player.injury_notes or "",
            fetched_at=now,
            player_id=pid,
        )


def _published(news_updated_ms: int | None, now: datetime) -> datetime:
    """Sleeper's timestamp, or ``now`` when it has none or claims a time in the future."""
    if not news_updated_ms:
        return now
    moment = datetime.fromtimestamp(news_updated_ms / 1000, UTC)
    return min(moment, now)
