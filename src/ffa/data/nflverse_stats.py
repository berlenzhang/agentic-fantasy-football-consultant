"""Actual weekly fantasy stat lines, via the nflverse open-data project.

Mirrors ``nflverse_injuries.py`` exactly: same repo, same GitHub REST API route (never the
robots-disallowed ``/*/download`` URL), same redirect-then-CSV flow. This is the input to
``ffa.sim.variance``'s spread estimation (CLAUDE.md rule 2: it measures dispersion in
*actual* historical points, never a projection) — not news, so it returns typed stat rows
directly rather than ``RawNewsItem``\\ s.

The release tag and every column name below were confirmed against nflverse-data's live
GitHub releases API and a real season's CSV (``player_stats_2024.csv``), not guessed:
``GET /repos/nflverse/nflverse-data/releases/tags/player_stats`` lists per-season assets
named ``player_stats_<season>.csv``, with columns including ``completions``, ``attempts``,
``passing_yards``, ``carries``, ``rushing_yards``, ``receptions``, ``targets``,
``receiving_yards``, and fumbles-lost split by phase (sack/rushing/receiving) rather than
Sleeper's single ``fum_lost`` — summed here to match. nflverse's own ``player_id`` column is
the NFL's ``gsis_id`` format (e.g. ``"00-0023459"``), the same id ``nflverse_injuries.py``
reads from a differently-named column in that file.

Only regular-season rows (``season_type == "REG"``) and offensive skill positions (QB, RB,
WR, TE — not the wider ``FANTASY_POSITIONS`` set ``data/matching.py`` uses for news, which
also includes K) are kept: playoff/preseason context differs, and kicker stat lines aren't
part of this system's scoring model (see ``data/projections.py``'s ``StatLine``).
"""

import csv
import io
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from ffa.cache import DiskCache
from ffa.config import Settings
from ffa.data.matching import Matcher
from ffa.data.news import PlayerHints, SourceError
from ffa.data.projections import StatLine
from ffa.data.robots import USER_AGENT, RobotsGate
from ffa.data.teams import normalize_team
from ffa.http import HttpClient

log = logging.getLogger(__name__)
unmatched_log = logging.getLogger("ffa.nflverse_stats.unmatched")

# nflverse moved weekly player stats from the `player_stats` release (`player_stats_<season>.csv`,
# which stopped before 2025) to `stats_player` (`stats_player_week_<season>.csv`), renaming
# `recent_team` to `team` and `interceptions` to `passing_interceptions`, and adding
# `opponent_team`. Confirmed live 2026-09-24; the old names are still read if present.
RELEASE_URL = "https://api.github.com/repos/nflverse/nflverse-data/releases/tags/stats_player"
CITATION_URL = "https://github.com/nflverse/nflverse-data/releases/tag/stats_player"
TTL = 6 * 60 * 60.0  # actual stats for a finished week don't change intraday; stale beats failed
MIN_REQUEST_INTERVAL = 0.5

_SKILL_POSITIONS = frozenset({"QB", "RB", "WR", "TE"})


@dataclass(frozen=True)
class WeeklyActual:
    """One player's real stat line for one already-played week, matched to a Sleeper player."""

    player_id: str
    season: int
    week: int
    position: str
    stats: StatLine
    team: str | None = None  # Sleeper's code for his team that week
    opponent: str | None = None  # ...and for the team he played


class NflverseStatsSource:
    def __init__(
        self,
        http: HttpClient,
        matcher: Matcher,
        *,
        season: int,
        owned: Iterable[HttpClient] = (),
    ) -> None:
        self._http = http
        self._matcher = matcher
        self._season = season
        self._owned = list(owned)

    @classmethod
    def from_settings(
        cls, settings: Settings, matcher: Matcher, *, season: int, refresh: bool = False
    ) -> Self:
        """A robots-gated, cached client (CLAUDE.md rule 6), same wiring as
        ``NewsService.from_settings`` uses for every other web fetch this package makes."""
        cache = DiskCache(settings.cache_dir / "nflverse_stats")
        robots_http = HttpClient(
            "", cache=cache, user_agent=USER_AGENT, min_interval=MIN_REQUEST_INTERVAL
        )
        gate = RobotsGate(robots_http)
        http = HttpClient(
            "",
            cache=cache,
            refresh=refresh,
            user_agent=USER_AGENT,
            guard=gate.check,
            min_interval=MIN_REQUEST_INTERVAL,
        )
        return cls(http, matcher, season=season, owned=[http, robots_http])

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

    def fetch(self) -> list[WeeklyActual]:
        release = self._http.get_json(
            RELEASE_URL, headers={"Accept": "application/vnd.github+json"}, ttl=TTL
        )
        wanted = f"stats_player_week_{self._season}.csv"
        asset = next((a for a in release.get("assets", []) if a.get("name") == wanted), None)
        if asset is None:
            raise SourceError(f"nflverse has no {wanted} yet (the season may not have started)")

        body = self._http.get_bytes(
            asset["url"],
            headers={"Accept": "application/octet-stream"},
            ttl=TTL,
            stale_if_error=True,
            max_redirects=3,
        )
        rows = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))

        items: list[WeeklyActual] = []
        unmatched = 0
        for row in rows:
            if row.get("season_type") != "REG" or row.get("position") not in _SKILL_POSITIONS:
                continue
            match = self._matcher.match_hints(
                PlayerHints(
                    name=row["player_display_name"],
                    team=normalize_team(row.get("team") or row.get("recent_team")),
                    position=row["position"],
                    gsis_id=row["player_id"] or None,
                )
            )
            best = match.matches[0] if match.matches else None
            if best is None:
                unmatched += 1
                unmatched_log.info(
                    "unmatched [nflverse player_stats] %r (%s) week %s",
                    row["player_display_name"],
                    "; ".join(match.notes) or "no match",
                    row.get("week"),
                )
                continue
            items.append(
                WeeklyActual(
                    player_id=best.player_id,
                    season=self._season,
                    week=int(row["week"]),
                    position=row["position"],
                    stats=_stat_line(row),
                    team=normalize_team(row.get("team") or row.get("recent_team")),
                    opponent=normalize_team(row.get("opponent_team")),
                )
            )
        if unmatched:
            log.info("nflverse player_stats: %d row(s) could not be matched", unmatched)
        return items


def _stat_line(row: dict[str, str]) -> StatLine:
    def num(key: str) -> float:
        value = row.get(key, "")
        return float(value) if value else 0.0

    fum_lost = (
        num("sack_fumbles_lost") + num("rushing_fumbles_lost") + num("receiving_fumbles_lost")
    )
    return StatLine(
        pass_att=num("attempts"),
        pass_cmp=num("completions"),
        pass_yd=num("passing_yards"),
        pass_td=num("passing_tds"),
        pass_int=num("passing_interceptions") or num("interceptions"),
        pass_2pt=num("passing_2pt_conversions"),
        rush_att=num("carries"),
        rush_yd=num("rushing_yards"),
        rush_td=num("rushing_tds"),
        rush_2pt=num("rushing_2pt_conversions"),
        rec_tgt=num("targets"),
        rec=num("receptions"),
        rec_yd=num("receiving_yards"),
        rec_td=num("receiving_tds"),
        rec_2pt=num("receiving_2pt_conversions"),
        fum_lost=fum_lost,
    )
