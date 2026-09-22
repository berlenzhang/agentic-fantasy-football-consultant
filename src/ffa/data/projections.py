"""Projection items and the interface every projection source implements.

CLAUDE.md rule 2: projections always come from an external consensus source; this package
never builds one. A source (a CSV import, later maybe a licensed provider) turns whatever it
was given into :class:`ProjectedStatLine`\\ s — a full stat line per player, not just a
fantasy-point total, so :mod:`ffa.sim.scoring` can apply any league's own scoring rules to it
afterward. Rows the matcher cannot place are kept and logged, never dropped (mirrors
``ffa.data.news``'s same rule for news items).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class ProjectionError(Exception):
    """A projection source answered, but not with what it promised (bad columns, unreadable
    file). Distinct from ``ffa.data.news.SourceError``: a projection isn't news."""


class StatLine(BaseModel):
    """Raw offensive skill-position stat categories for one player-week — never a fantasy
    point total on its own. Field names match the ``scoring_settings`` keys
    :mod:`ffa.sim.scoring` knows how to apply, so mapping one to the other is close to 1:1.

    Kicker and defense/special-teams categories are out of scope: their stat shapes (field
    goal distance tiers, points allowed brackets) are structurally different from skill
    positions and are separable future work.
    """

    model_config = ConfigDict(frozen=True)

    pass_att: float = 0.0
    pass_cmp: float = 0.0
    pass_yd: float = 0.0
    pass_td: float = 0.0
    pass_int: float = 0.0
    pass_2pt: float = 0.0
    rush_att: float = 0.0
    rush_yd: float = 0.0
    rush_td: float = 0.0
    rush_2pt: float = 0.0
    rec_tgt: float = 0.0
    rec: float = 0.0
    rec_yd: float = 0.0
    rec_td: float = 0.0
    rec_2pt: float = 0.0
    fum_lost: float = 0.0


class ProjectedStatLine(BaseModel):
    """One player's projected stat line for one week, already matched to a Sleeper player."""

    model_config = ConfigDict(frozen=True)

    player_id: str
    season: int
    week: int
    source: str  # the file (or provider) this came from
    stats: StatLine
    # The source's own point total, if it published one. None when it didn't. This is what a
    # discrepancy check would compare our own scorer's total against (not yet built — see the
    # implementation plan: no verified source of Sleeper's own projected points exists here).
    projected_points: float | None = None
    match_confidence: float = Field(ge=0, le=1)
    match_method: str


@dataclass(frozen=True)
class UnmatchedProjectionRow:
    """A row the matcher could not tie to a Sleeper player. Kept and logged, never dropped."""

    row: Mapping[str, str]
    reason: str
    source: str


@dataclass(frozen=True)
class ProjectionBatch:
    """Everything one source produced: matched items, plus what could not be placed."""

    items: list[ProjectedStatLine]
    unmatched: list[UnmatchedProjectionRow]


class ProjectionSource(Protocol):
    """A place weekly projections come from. ``fetch`` may raise :class:`ProjectionError`."""

    name: str

    def fetch(self, *, season: int, week: int) -> ProjectionBatch: ...
