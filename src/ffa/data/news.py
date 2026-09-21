"""News items and the interface every news adapter implements.

Adapters (Sleeper injury fields, the NFL injury report via nflverse, RSS feeds) turn
whatever a source publishes into :class:`RawNewsItem`. The matcher then decides which
players each item is about, producing one :class:`NewsItem` per (item, player) with a
confidence score. Items the matcher cannot place are kept and logged, never dropped.

Rule 4 (CLAUDE.md): a ``NewsItem`` is the only thing an agent may cite. ``source`` and
``url`` are how a claim gets its citation, and ``headline`` and ``summary`` are the
publisher's words, kept verbatim (some publishers' terms forbid altering them).
"""

from datetime import datetime
from typing import Protocol

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field


class SourceError(Exception):
    """A source answered, but not with what it promised (missing file, unparseable feed)."""


class PlayerHints(BaseModel):
    """Structured player facts a source knows (as opposed to names buried in prose)."""

    model_config = ConfigDict(frozen=True)

    name: str | None = None
    team: str | None = None
    position: str | None = None
    gsis_id: str | None = None


class RawNewsItem(BaseModel):
    """One published item, normalized but not yet tied to a player."""

    model_config = ConfigDict(frozen=True)

    source: str
    url: str
    published_at: AwareDatetime
    headline: str
    summary: str = ""
    fetched_at: AwareDatetime
    # Set by a source that already knows the Sleeper player (the Sleeper baseline).
    player_id: str | None = None
    # Set by a source with structured player fields (the official injury report).
    hints: PlayerHints | None = None
    # The team a feed covers, for team and beat-writer feeds: context for the matcher.
    team_hint: str | None = None


class NewsItem(BaseModel):
    """A news item tied to one Sleeper player."""

    model_config = ConfigDict(frozen=True)

    player_id: str
    source: str
    url: str
    published_at: AwareDatetime
    headline: str
    summary: str
    fetched_at: AwareDatetime
    confidence: float = Field(ge=0, le=1)  # how sure we are the item is about this player
    match: str  # how it was matched: source_id, gsis_id, name+team, surname+team, fuzzy+team, ...


class NewsSource(Protocol):
    """A place news comes from. ``fetch`` may raise; the collector isolates failures."""

    name: str

    def fetch(self, *, now: datetime) -> list[RawNewsItem]: ...
