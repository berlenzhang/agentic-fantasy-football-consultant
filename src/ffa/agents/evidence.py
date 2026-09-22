"""What the Lineup agent may cite: sourced information the projections likely lack.

CLAUDE.md rule 3: an agent adds value only with information the projections don't have —
news, inactives, weather, role changes, beat-writer reports. Each of those reaches the Lineup
agent as one :class:`Evidence` item carrying its own source and URL (rule 4). The agent cites
items by number; the source and URL on its output are always copied from here by code, never
taken from the model.

Inactives and weather have no ingest in this package yet: whatever adds one builds these
items from it, the same way :meth:`Evidence.from_news` does from the News & Injury agent.
"""

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from ffa.agents.news_agent import ClassifiedNews

EvidenceKind = Literal["news", "inactive", "weather"]


@dataclass(frozen=True)
class Evidence:
    """One sourced fact about a player (``player_id``) or, for weather, a team's game
    (``team``, with no ``player_id``). ``text`` is the source's own words."""

    kind: EvidenceKind
    text: str
    source: str
    url: str
    player_id: str | None = None
    team: str | None = None
    published_at: datetime | None = None
    note: str | None = None  # how an earlier agent read it, e.g. the News agent's reason

    def __post_init__(self) -> None:
        if not self.url.strip() or not self.source.strip():
            raise ValueError("evidence needs a source and a URL (CLAUDE.md rule 4)")
        if self.player_id is None and self.team is None:
            raise ValueError("evidence must be about a player or a team")

    @classmethod
    def from_news(cls, classified: ClassifiedNews) -> "Evidence":
        item = classified.item
        text = f"{item.headline} — {item.summary}" if item.summary else item.headline
        return cls(
            kind="news",
            text=text,
            source=item.source,
            url=item.url,
            player_id=item.player_id,
            published_at=item.published_at,
            note=f"News agent: {classified.action} — {classified.reason}",
        )

    def concerns(self, player_ids: Collection[str], teams: Mapping[str, str | None]) -> bool:
        """Whether this is about one of ``player_ids``: that player directly, or — for
        team-level evidence like weather — that player's team (``teams``: player id -> team)."""
        if self.player_id is not None:
            return self.player_id in player_ids
        return any(teams.get(p) == self.team for p in player_ids)


def players_concerned(
    evidence: Iterable[Evidence], player_ids: Collection[str], teams: Mapping[str, str | None]
) -> set[str]:
    """Which of ``player_ids`` any of ``evidence`` is about — what to pass as the Matchup
    Scout's ``cover``, so each of them has a candidate lineup that acts on it."""
    items = list(evidence)
    return {p for p in player_ids if any(e.concerns((p,), teams) for e in items)}
