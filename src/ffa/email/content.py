"""What a digest email says, independent of how it's rendered or sent.

Pure dataclasses and pure functions: no I/O, no templates, no provider. Building a
:class:`Digest` is code's job (rule 1) — it turns a count of action items into a headline, and
a :class:`~ffa.validate.gate.HealthReport` into a status line, by fixed rules, never by asking
an agent to phrase it. What goes *into* a digest (the items themselves) is a separate concern:
today only :func:`ffa.email.digest.sample_digest` builds one; once agents write
recommendations, something will translate them into :class:`DigestItem`\\ s the same way
:mod:`ffa.data.matching` turns news into :class:`~ffa.data.news.NewsItem`\\ s.
"""

from dataclasses import dataclass
from datetime import datetime

from ffa.validate.gate import HealthReport, Status

SUBJECT_MAX_CHARS = 78  # keeps the headline from being clipped in a mail client's list view

_STATUS_ICON = {Status.HEALTHY: "✅", Status.DEGRADED: "⚠️", Status.FAILED: "❌"}


@dataclass(frozen=True)
class DigestItem:
    """One recommendation, ready to show. Every claim needs a source (rule 4)."""

    headline: str  # one line, e.g. "Start Puka Nacua over Tyler Lockett"
    detail: str  # a sentence or two of why
    # Citations; never empty. Usually URLs; a source with no URL (a projections file you
    # imported, the simulation itself) is a plain label and is shown as text, not a link.
    sources: tuple[str, ...]
    player: str | None = None
    team: str | None = None
    # A flagged warning shown with the item, e.g. the Skeptic's veto or serious concern.
    caveat: str | None = None
    # Thumbs up/down links (jobs/feedback.py), set only when FEEDBACK_NTFY_TOPIC is.
    feedback_up: str | None = None
    feedback_down: str | None = None

    def __post_init__(self) -> None:
        if not self.sources:
            raise ValueError(f"{self.headline!r} has no sources (rule 4: every claim is sourced)")

    @property
    def subtitle(self) -> str:
        """ "Player · Team" under the headline; empty when this item isn't about one player."""
        if not self.player:
            return ""
        return f"{self.player} · {self.team}" if self.team else self.player


@dataclass(frozen=True)
class LeagueSection:
    """One league's slice of the digest. Per league, per rule 5."""

    league_id: str
    league_name: str
    team_name: str
    health: HealthReport
    action_needed: tuple[DigestItem, ...] = ()
    watch: tuple[DigestItem, ...] = ()
    fyi: tuple[DigestItem, ...] = ()
    # Set when code — never an agent — skipped interpretation for this league (the agent
    # pipeline failed or a cost cap was hit): distinguishes a genuine "nothing to report"
    # from "we couldn't check." Shown in place of "No change from projections."
    agent_note: str | None = None
    # Deterministic notices from code about what a job couldn't check (no projections imported
    # yet, a weather source down). Shown under the status line.
    notes: tuple[str, ...] = ()

    @property
    def has_items(self) -> bool:
        return bool(self.action_needed or self.watch or self.fyi)


@dataclass(frozen=True)
class Digest:
    """A whole email: one or more leagues, generated at one moment."""

    generated_at: datetime
    leagues: tuple[LeagueSection, ...]
    note: str | None = None  # a banner shown above everything, e.g. "this is a sample"

    def __post_init__(self) -> None:
        if not self.leagues:
            raise ValueError("a digest needs at least one league")


def _all_action_items(digest: Digest) -> list[tuple[LeagueSection, DigestItem]]:
    return [(league, item) for league in digest.leagues for item in league.action_needed]


def status_line(health: HealthReport) -> str:
    """One line: all clear, or which sources are degraded/failed and why."""
    icon = _STATUS_ICON[health.status]
    if health.status is Status.HEALTHY:
        return f"{icon} All sources healthy"
    unhealthy = [s for s in health.sources if s.status is not Status.HEALTHY]
    named = "; ".join(f"{s.source} ({s.reason})" for s in unhealthy)
    return f"{icon} {health.status.value.capitalize()}: {named}"


def headline(digest: Digest) -> str:
    """The one line atop the email: what to do, or that there's nothing to do."""
    items = _all_action_items(digest)
    if not items:
        return "No action needed today"
    _, first = items[0]
    rest = len(items) - 1
    return f"Do this: {first.headline}" + (f" (+{rest} more)" if rest else "")


def subject_line(digest: Digest) -> str:
    text = f"FFA Digest — {headline(digest)}"
    if len(text) <= SUBJECT_MAX_CHARS:
        return text
    return text[: SUBJECT_MAX_CHARS - 1].rstrip() + "…"
