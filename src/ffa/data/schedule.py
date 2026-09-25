"""The NFL game schedule, via nflverse: when each game kicks off, where, and under what roof.

The Orchestrator (``jobs/orchestrator.py``) plans from this: which week it is, when Sunday's
kickoffs are (for the T-90 pre-kickoff run), which teams are on bye, and whose games have
already started (locked players). Weather (``data/weather.py``) uses ``roof`` and
``stadium_id`` to decide which games need a forecast and where.

Source: the ``schedules`` release of nflverse/nflverse-data, asset ``games.csv`` (confirmed
live 2026-09-23: one row per game for every season since 1999, refreshed as games finish and
flex scheduling moves them). Same repository and GitHub REST API route as the injury report
and weekly stats (see docs/news_sources.md): never the robots-disallowed ``/releases/download``
URL, redirects robots-checked hop by hop. Kickoff times in the file (``gameday`` + ``gametime``)
are US Eastern wall-clock time.

Betting lines: ``spread_line`` (positive means the home team is favored, by that many points)
and ``total_line`` (the over/under), as nflverse publishes them; blank until a line exists. Only
the game-script forecaster reads them (``agents/forecasters.py``), through :func:`implied_points`.
"""

import csv
import io
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from types import TracebackType
from typing import Self
from zoneinfo import ZoneInfo

from ffa.cache import DiskCache
from ffa.config import Settings
from ffa.data.news import SourceError
from ffa.data.robots import USER_AGENT, RobotsGate
from ffa.data.teams import TEAMS, normalize_team
from ffa.http import HttpClient

RELEASE_URL = "https://api.github.com/repos/nflverse/nflverse-data/releases/tags/schedules"
CITATION_URL = "https://github.com/nflverse/nflverse-data/releases/tag/schedules"
ASSET_NAME = "games.csv"
TTL = 6 * 60 * 60.0  # kickoff times change rarely (flex scheduling, announced days ahead)
MIN_REQUEST_INTERVAL = 0.5
EASTERN = ZoneInfo("America/New_York")

# How long after kickoff a game is treated as still being played. Wall-clock, not a game clock:
# nothing here has live game status. NFL games typically run a little over three hours.
GAME_LENGTH = timedelta(hours=3, minutes=15)

# `roof` values under which the weather can matter. nflverse also uses "dome" and "closed";
# a blank roof (not yet known, e.g. some neutral-site games) is treated as possibly outdoors,
# since a forecast for a covered game is harmless and a missing one for an open game is not.
_OPEN_ROOFS = frozenset({"outdoors", "open", ""})


@dataclass(frozen=True)
class Game:
    game_id: str
    season: int
    week: int
    game_type: str  # REG, WC, DIV, CON, SB
    kickoff: datetime  # timezone-aware
    away_team: str  # Sleeper's team codes (normalized: nflverse says LA for the Rams)
    home_team: str
    roof: str  # outdoors, dome, closed, open, or "" when unknown
    stadium_id: str
    stadium: str
    spread_line: float | None = None  # home team favored by this much (negative: away favored)
    total_line: float | None = None

    @property
    def teams(self) -> frozenset[str]:
        return frozenset({self.away_team, self.home_team})

    @property
    def maybe_outdoors(self) -> bool:
        return self.roof in _OPEN_ROOFS

    @property
    def label(self) -> str:
        """``ATL at GB, Thu 8:15 PM ET``."""
        local = self.kickoff.astimezone(EASTERN)
        return f"{self.away_team} at {self.home_team}, {local:%a} {local:%-I:%M %p} ET"

    def implied_points(self, team: str) -> float | None:
        """Points the betting line implies for ``team``: half the total, plus half the spread
        for the favorite (minus for the underdog). None without both lines."""
        if self.spread_line is None or self.total_line is None or team not in self.teams:
            return None
        margin = self.spread_line if team == self.home_team else -self.spread_line
        return (self.total_line + margin) / 2

    def favored_by(self, team: str) -> float | None:
        """How many points ``team`` is favored by (negative: the underdog by that many)."""
        if self.spread_line is None or team not in self.teams:
            return None
        return self.spread_line if team == self.home_team else -self.spread_line

    def has_started(self, now: datetime) -> bool:
        return now >= self.kickoff

    def is_over(self, now: datetime) -> bool:
        return now >= self.kickoff + GAME_LENGTH


def parse_games(rows: Iterable[dict[str, str]], *, season: int) -> list[Game]:
    """``games.csv`` rows for ``season``, as :class:`Game`\\ s sorted by kickoff. A row
    without a kickoff date and time (not yet scheduled) is skipped."""
    games = []
    for row in rows:
        if row.get("season") != str(season) or not row.get("gameday") or not row.get("gametime"):
            continue
        kickoff = datetime.fromisoformat(f"{row['gameday']}T{row['gametime']}").replace(
            tzinfo=EASTERN
        )
        away = normalize_team(row["away_team"])
        home = normalize_team(row["home_team"])
        if away is None or home is None:
            raise SourceError(f"unknown team in schedule row {row['game_id']!r}")
        games.append(
            Game(
                game_id=row["game_id"],
                season=season,
                week=int(row["week"]),
                game_type=row["game_type"],
                kickoff=kickoff,
                away_team=away,
                home_team=home,
                roof=row.get("roof", "") or "",
                stadium_id=row.get("stadium_id", "") or "",
                stadium=row.get("stadium", "") or "",
                spread_line=_number(row.get("spread_line")),
                total_line=_number(row.get("total_line")),
            )
        )
    return sorted(games, key=lambda g: (g.kickoff, g.game_id))


def _number(raw: str | None) -> float | None:
    try:
        return float(raw) if raw not in (None, "", "NA") else None
    except ValueError:
        return None


# -- questions the Orchestrator asks ------------------------------------------------------------


def week_games(games: Sequence[Game], week: int) -> list[Game]:
    return [g for g in games if g.week == week]


def current_week(games: Sequence[Game], now: datetime) -> int | None:
    """The week whose games are next, or still being played: the week of the first game that
    isn't over yet. None once the season's last game is over."""
    upcoming = next((g for g in games if not g.is_over(now)), None)
    return upcoming.week if upcoming else None


def last_played_week(games: Sequence[Game], now: datetime) -> int | None:
    """The week of the most recent game that has kicked off (what a Monday recap is about)."""
    started = [g for g in games if g.has_started(now)]
    return started[-1].week if started else None


def bye_teams(games: Sequence[Game], week: int) -> frozenset[str]:
    """Teams with no game in a regular-season ``week``. Empty for playoff weeks, where not
    playing means eliminated or seeded through, not a bye a lineup should plan around."""
    this_week = week_games(games, week)
    if not this_week or any(g.game_type != "REG" for g in this_week):
        return frozenset()
    playing = frozenset().union(*(g.teams for g in this_week))
    return frozenset(TEAMS) - playing


def game_for_team(games: Sequence[Game], team: str | None, week: int) -> Game | None:
    if team is None:
        return None
    return next((g for g in week_games(games, week) if team in g.teams), None)


def started_teams(games: Sequence[Game], week: int, now: datetime) -> frozenset[str]:
    """Teams whose ``week`` game has kicked off: their players are locked in Sleeper."""
    started = [g for g in week_games(games, week) if g.has_started(now)]
    return frozenset().union(*(g.teams for g in started)) if started else frozenset()


# -- the client ---------------------------------------------------------------------------------


class NflverseScheduleSource:
    def __init__(self, http: HttpClient, *, owned: Iterable[HttpClient] = ()) -> None:
        self._http = http
        self._owned = list(owned)

    @classmethod
    def from_settings(cls, settings: Settings, *, refresh: bool = False) -> Self:
        """Robots-gated and cached (CLAUDE.md rule 6), wired like the other nflverse sources."""
        cache = DiskCache(settings.cache_dir / "schedule")
        robots_http = HttpClient(
            "", cache=cache, user_agent=USER_AGENT, min_interval=MIN_REQUEST_INTERVAL
        )
        http = HttpClient(
            "",
            cache=cache,
            refresh=refresh,
            user_agent=USER_AGENT,
            guard=RobotsGate(robots_http).check,
            min_interval=MIN_REQUEST_INTERVAL,
        )
        return cls(http, owned=[http, robots_http])

    def close(self) -> None:
        for client in self._owned:
            client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def fetch(self, *, season: int) -> list[Game]:
        """Every game of ``season``. A stale copy is served if GitHub is down: yesterday's
        schedule beats no schedule, and kickoff times rarely move."""
        release = self._http.get_json(
            RELEASE_URL,
            headers={"Accept": "application/vnd.github+json"},
            ttl=TTL,
            stale_if_error=True,
        )
        asset = next((a for a in release.get("assets", []) if a.get("name") == ASSET_NAME), None)
        if asset is None:
            raise SourceError(f"nflverse's schedules release has no {ASSET_NAME}")
        body = self._http.get_bytes(
            asset["url"],
            headers={"Accept": "application/octet-stream"},
            ttl=TTL,
            stale_if_error=True,
            max_redirects=3,
        )
        games = parse_games(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))), season=season)
        if not games:
            raise SourceError(f"nflverse's schedule has no games for {season} yet")
        return games
