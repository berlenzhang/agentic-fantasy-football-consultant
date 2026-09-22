"""The health gate: runs after ingestion and before any agent.

Ingestion describes each source it touched (:class:`SourceIngest`) and hands over the roster
data it fetched (:class:`RosterContext`). The gate checks three things and returns a
:class:`HealthReport` marking every source healthy, degraded, or failed, with the reasons:

* **freshness**: is the data newer than the source's max age (:class:`Freshness`)?
* **schema**: how many records failed pydantic validation? (:func:`parse_leniently` is how
  ingestion counts them without one bad record sinking the whole response.)
* **sanity**: does the league's roster data agree with itself, and does every starter carry the
  fields the rest of the system needs?

``degraded`` means the source is still usable and the reasons say what to distrust. ``failed``
means it is not usable, and :data:`FALLBACKS` says what the pipeline does instead: a dead
news feed falls back to injury statuses, a dead roster blocks the league's run, because there
is nothing safe to recommend without it. The gate fails closed: a required source that was
never ingested is a failed source, not an absent one.

Per league (rule 5): a report belongs to one ``league_id``. News is collected once for all
leagues, so each league's gate sees the same news sources but its own Sleeper data.
"""

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any, NamedTuple

from pydantic import BaseModel, ValidationError

from ffa.data import nflverse_injuries, sleeper_injuries
from ffa.data.news_service import NewsReport
from ffa.sleeper.models import League, Player, Roster
from ffa.sleeper.roster_view import EMPTY_SLOTS

log = logging.getLogger(__name__)

SLEEPER_LEAGUE = "sleeper:league"
SLEEPER_ROSTERS = "sleeper:rosters"
SLEEPER_PLAYERS = "sleeper:players"
SLEEPER_INJURIES = sleeper_injuries.SOURCE_NAME
NFL_INJURY_REPORT = nflverse_injuries.SOURCE_NAME
RSS_PREFIX = "rss:"

# Without these there is nothing safe to recommend, so the gate demands all three every run.
REQUIRED_SOURCES = (SLEEPER_LEAGUE, SLEEPER_ROSTERS, SLEEPER_PLAYERS)

MAX_LISTED = 3  # problems spelled out in a reason before "+N more"


class Status(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILED = "failed"


_SEVERITY = {Status.HEALTHY: 0, Status.DEGRADED: 1, Status.FAILED: 2}


def _worst(statuses: Iterable[Status]) -> Status:
    return max(statuses, key=_SEVERITY.__getitem__, default=Status.HEALTHY)


def _is_news(source: str) -> bool:
    return source in (SLEEPER_INJURIES, NFL_INJURY_REPORT) or source.startswith(RSS_PREFIX)


def _lookup[T](table: Mapping[str, T], source: str) -> T | None:
    """An entry for the exact source name, else for its family (``rss`` for ``rss:ESPN NFL``)."""
    for key in (source, source.partition(":")[0]):
        if key in table:
            return table[key]
    return None


# -- policy ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Freshness:
    max_age: timedelta  # older than this: degraded
    fail_age: timedelta  # older than this: failed


@dataclass(frozen=True)
class GatePolicy:
    """Every threshold the gate applies, in one place."""

    freshness: Mapping[str, Freshness | None]  # by source name, else family; absent = unchecked
    parse_failure_fail_rate: float = 0.10  # more than this share of records rejected: failed
    bad_starter_fail_fraction: float = 0.5  # more than this share of starters unusable: failed


DEFAULT_POLICY = GatePolicy(
    freshness={
        # TTLs are 1h (league), 5min (rosters), 24h (players); these leave room past the TTL.
        SLEEPER_LEAGUE: Freshness(timedelta(hours=6), timedelta(days=2)),
        SLEEPER_ROSTERS: Freshness(timedelta(hours=1), timedelta(hours=12)),
        SLEEPER_PLAYERS: Freshness(timedelta(hours=36), timedelta(days=7)),
        # Dated by the file's last refresh; the report is weekly.
        NFL_INJURY_REPORT: Freshness(timedelta(days=3), timedelta(days=14)),
        # Dated by the newest item in the feed.
        "rss": Freshness(timedelta(days=2), timedelta(days=7)),
        # A view over the players file, and its items carry per-player dates: nothing to age.
        SLEEPER_INJURIES: None,
    }
)


@dataclass(frozen=True)
class Fallback:
    """What the pipeline does when a source is failed."""

    action: str
    substitutes: tuple[str, ...] = ()  # sources that cover for it, when they are usable
    blocking: bool = False  # True: no safe fallback, agents must not run for this league


FALLBACKS: Mapping[str, Fallback] = {
    SLEEPER_LEAGUE: Fallback(
        "no lineup slots or scoring settings: skip this league's run", blocking=True
    ),
    SLEEPER_ROSTERS: Fallback("no roster to advise on: skip this league's run", blocking=True),
    SLEEPER_PLAYERS: Fallback(
        "players cannot be named, placed, or matched to news: skip this league's run",
        blocking=True,
    ),
    SLEEPER_INJURIES: Fallback(
        "injuries come from the NFL report and feeds only",
        substitutes=(NFL_INJURY_REPORT,),
    ),
    NFL_INJURY_REPORT: Fallback(
        "use Sleeper's injury statuses; no practice-participation detail",
        substitutes=(SLEEPER_INJURIES,),
    ),
    "rss": Fallback(
        "fall back to injury statuses only; no beat-writer or role-change reports from this feed",
        substitutes=(SLEEPER_INJURIES, NFL_INJURY_REPORT),
    ),
}
_UNDECLARED = Fallback("no fallback declared for this source: its data is not used")


# -- what ingestion hands the gate -----------------------------------------------------------


@dataclass(frozen=True)
class SourceIngest:
    """How ingestion fared with one source."""

    name: str
    as_of: datetime | None = None  # when the data was current: fetch time, or newest item
    error: str | None = None  # the fetch failed outright
    parsed: int = 0
    parse_failures: int = 0
    sample_error: str | None = None  # one example of a rejected record, for the reason text

    def __post_init__(self) -> None:
        if self.as_of is not None and self.as_of.tzinfo is None:
            raise ValueError(f"{self.name}: as_of must be timezone-aware")


@dataclass(frozen=True)
class RosterContext:
    """The Sleeper data the sanity checks read. ``roster_id`` is the roster advice is for."""

    league: League
    rosters: Sequence[Roster]
    players: Mapping[str, Player]
    roster_id: int


@dataclass(frozen=True)
class ParseOutcome[M: BaseModel]:
    items: list[M]
    failures: int
    sample_error: str | None


def parse_leniently[M: BaseModel](model: type[M], records: Iterable[Any]) -> ParseOutcome[M]:
    """Validate each record on its own, keeping the good ones and counting the rest.

    Ingestion uses this so one malformed record is a count the gate can judge, not an
    exception that loses the whole response.
    """
    items: list[M] = []
    failures = 0
    sample: str | None = None
    for record in records:
        try:
            items.append(model.model_validate(record))
        except ValidationError as exc:
            failures += 1
            if sample is None:
                first = exc.errors()[0]
                where = ".".join(str(part) for part in first["loc"]) or "record"
                sample = f"{where}: {first['msg']}"
    if failures:
        log.warning("%s: %d record(s) failed validation, e.g. %s", model.__name__, failures, sample)
    return ParseOutcome(items, failures, sample)


def news_ingests(report: NewsReport) -> list[SourceIngest]:
    """Describe each news source from a :class:`NewsReport`.

    A source is dated by its newest item (matched or not). The adapters time undated feed
    items at fetch time, so a feed of only undated items always looks fresh.
    """
    newest: dict[str, datetime] = {}
    counts: dict[str, int] = {}
    stamped = [(i.source, i.published_at) for i in report.items]
    stamped += [(u.item.source, u.item.published_at) for u in report.unmatched]
    for source, published_at in stamped:
        counts[source] = counts.get(source, 0) + 1
        newest[source] = max(published_at, newest.get(source, published_at))
    ok = [
        SourceIngest(name, as_of=newest.get(name), parsed=counts.get(name, 0))
        for name in report.sources_ok
    ]
    failed = [SourceIngest(name, error=why) for name, why in report.sources_failed.items()]
    return ok + failed


# -- what the gate returns -------------------------------------------------------------------


@dataclass(frozen=True)
class SourceHealth:
    source: str
    status: Status
    reasons: tuple[str, ...] = ()

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons) or "ok"


@dataclass(frozen=True)
class ActiveFallback:
    """A failed source and what the pipeline does about it this run."""

    source: str
    action: str
    substitutes: tuple[str, ...]  # the declared substitutes that are usable this run
    blocking: bool


@dataclass(frozen=True)
class HealthReport:
    league_id: str
    checked_at: datetime
    sources: tuple[SourceHealth, ...]
    fallbacks: tuple[ActiveFallback, ...]

    def health(self, source: str) -> SourceHealth:
        for entry in self.sources:
            if entry.source == source:
                return entry
        raise KeyError(source)

    @property
    def status(self) -> Status:
        return _worst(entry.status for entry in self.sources)

    @property
    def blocked(self) -> bool:
        """True when a failed source has no safe fallback: no agent should run for this league."""
        return any(fb.blocking for fb in self.fallbacks)

    @property
    def usable_sources(self) -> tuple[str, ...]:
        """Sources whose data may be used: healthy, or degraded with the reasons in hand."""
        return tuple(e.source for e in self.sources if e.status is not Status.FAILED)

    @property
    def news_available(self) -> bool:
        """False means agents have no news and must say "no change from projections" (rule 3)."""
        return any(_is_news(source) for source in self.usable_sources)

    @property
    def degraded_flags(self) -> list[str]:
        """Flags for ``StateStore.finish_run``: one per unhealthy source, plus news_unavailable."""
        flags = [
            f"source_{entry.status}:{entry.source}"
            for entry in self.sources
            if entry.status is not Status.HEALTHY
        ]
        if not self.news_available:
            flags.append("news_unavailable")
        return flags


# -- the checks ------------------------------------------------------------------------------


class Finding(NamedTuple):
    status: Status
    reason: str


def _span(delta: timedelta) -> str:
    hours = delta.total_seconds() / 3600
    return f"{hours:.0f}h" if hours < 48 else f"{hours / 24:.1f}d"


def _check_source(src: SourceIngest, now: datetime, policy: GatePolicy) -> list[Finding]:
    """Fetch outcome, schema, and freshness: what any source is judged on."""
    if src.error is not None:
        return [Finding(Status.FAILED, f"fetch failed: {src.error}")]
    found: list[Finding] = []
    if src.parse_failures:
        total = src.parsed + src.parse_failures
        rate = src.parse_failures / total
        broken = src.parsed == 0 or rate > policy.parse_failure_fail_rate
        example = f" (e.g. {src.sample_error})" if src.sample_error else ""
        found.append(
            Finding(
                Status.FAILED if broken else Status.DEGRADED,
                f"{src.parse_failures} of {total} records failed schema validation "
                f"({rate:.1%}){example}",
            )
        )
    limits = _lookup(policy.freshness, src.name)
    if limits is None:
        return found
    if src.as_of is None:
        found.append(Finding(Status.DEGRADED, "no date to judge freshness by"))
        return found
    age = max(now - src.as_of, timedelta(0))
    if age > limits.fail_age:
        found.append(
            Finding(
                Status.FAILED, f"data is {_span(age)} old (fails past {_span(limits.fail_age)})"
            )
        )
    elif age > limits.max_age:
        found.append(
            Finding(Status.DEGRADED, f"data is {_span(age)} old (max {_span(limits.max_age)})")
        )
    return found


def _listed(problems: list[str]) -> str:
    more = len(problems) - MAX_LISTED
    return "; ".join(problems[:MAX_LISTED]) + (f"; +{more} more" if more > 0 else "")


def _check_rosters(ctx: RosterContext) -> list[Finding]:
    """Roster sizes against the league Sleeper described."""
    league, found = ctx.league, []
    strays = [r.roster_id for r in ctx.rosters if r.league_id != league.league_id]
    if strays:
        return [Finding(Status.FAILED, f"rosters {strays} belong to a different league")]
    if league.total_rosters is not None and len(ctx.rosters) != league.total_rosters:
        found.append(
            Finding(
                Status.DEGRADED,
                f"league has {league.total_rosters} teams but {len(ctx.rosters)} rosters came back",
            )
        )
    mine = next((r for r in ctx.rosters if r.roster_id == ctx.roster_id), None)
    if mine is None:
        found.append(Finding(Status.FAILED, f"roster {ctx.roster_id} is not among the rosters"))
        return found
    slots = len(league.starter_slots)
    if len(mine.starters) != slots:
        found.append(
            Finding(
                Status.FAILED,
                f"roster has {len(mine.starters)} starter entries but the league has "
                f"{slots} starting slots",
            )
        )
    if league.roster_positions:
        capacity = (
            len(league.roster_positions)
            + (league.settings.reserve_slots or 0)
            + (league.settings.taxi_slots or 0)
        )
        if len(mine.players) > capacity:
            found.append(
                Finding(
                    Status.DEGRADED,
                    f"roster holds {len(mine.players)} players but the league allows {capacity}",
                )
            )
    repeats = len(mine.players) - len(set(mine.players))
    if repeats:
        found.append(Finding(Status.DEGRADED, f"roster lists {repeats} player id(s) twice"))
    return found


def _check_starters(ctx: RosterContext, policy: GatePolicy) -> list[Finding]:
    """Every filled starting slot must resolve to a player with a name, position, and team."""
    mine = next((r for r in ctx.rosters if r.roster_id == ctx.roster_id), None)
    if mine is None:
        return []  # _check_rosters already failed this
    slots = ctx.league.starter_slots
    problems: list[str] = []
    filled = 0
    for i, pid in enumerate(mine.starters):
        if pid in EMPTY_SLOTS:
            continue  # an empty slot is the manager's state, not broken data
        filled += 1
        slot = slots[i] if i < len(slots) else "?"
        player = ctx.players.get(pid)
        if player is None:
            problems.append(f"{slot} slot: player {pid} is not in Sleeper's player list")
            continue
        missing = [
            field_name
            for field_name, present in (
                ("name", player.display_name != pid),
                ("position", bool(player.position)),
                ("team", bool(player.team)),
            )
            if not present
        ]
        if missing:
            problems.append(f"{slot} slot: {player.display_name} is missing {', '.join(missing)}")
    if not problems:
        return []
    broken = len(problems) / filled > policy.bad_starter_fail_fraction
    return [
        Finding(
            Status.FAILED if broken else Status.DEGRADED,
            f"{len(problems)} of {filled} starters unusable: {_listed(problems)}",
        )
    ]


def run_gate(
    league_id: str,
    *,
    now: datetime,
    sources: Sequence[SourceIngest],
    roster: RosterContext | None = None,
    policy: GatePolicy = DEFAULT_POLICY,
) -> HealthReport:
    """Judge one league's ingestion. ``roster`` is None only when a Sleeper fetch failed."""
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    names = [src.name for src in sources]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"sources described more than once: {', '.join(repeated)}")
    by_name = {src.name: src for src in sources}

    found: dict[str, list[Finding]] = {}
    for name in REQUIRED_SOURCES:
        if name not in by_name:
            found[name] = [Finding(Status.FAILED, "was not ingested")]
    for src in sources:
        found.setdefault(src.name, []).extend(_check_source(src, now, policy))

    sleeper_failed = any(
        _worst(f.status for f in found[name]) is Status.FAILED for name in REQUIRED_SOURCES
    )
    if roster is not None:
        found[SLEEPER_ROSTERS].extend(_check_rosters(roster))
        found[SLEEPER_PLAYERS].extend(_check_starters(roster, policy))
    elif not sleeper_failed:
        # Nothing failed, yet nothing to check: fail closed rather than pass unchecked.
        found[SLEEPER_ROSTERS].append(
            Finding(Status.FAILED, "roster data was not given to the gate")
        )

    order = [*REQUIRED_SOURCES, *(n for n in names if n not in REQUIRED_SOURCES)]
    health = tuple(
        SourceHealth(
            name,
            _worst(f.status for f in found.get(name, [])),
            tuple(f.reason for f in found.get(name, [])),
        )
        for name in order
    )
    usable = {h.source for h in health if h.status is not Status.FAILED}
    fallbacks = []
    for h in health:
        if h.status is not Status.FAILED:
            continue
        declared = _lookup(FALLBACKS, h.source) or _UNDECLARED
        fallbacks.append(
            ActiveFallback(
                h.source,
                declared.action,
                tuple(s for s in declared.substitutes if s in usable),
                declared.blocking,
            )
        )
    report = HealthReport(league_id, now, health, tuple(fallbacks))
    log.info(
        "gate %s: %s (%d degraded, %d failed)",
        league_id,
        report.status,
        sum(h.status is Status.DEGRADED for h in health),
        sum(h.status is Status.FAILED for h in health),
    )
    return report
