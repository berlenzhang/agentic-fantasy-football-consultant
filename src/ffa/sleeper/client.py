"""Read-only client for the Sleeper API (https://docs.sleeper.com).

Sleeper asks callers to stay under 1000 requests/minute and to fetch
``/players/nfl`` at most once a day. This client throttles itself to a small
fraction of the former and caches the latter for 24 hours. Nothing here can
change a league: every method is a GET.

League-scoped methods take ``league_id`` explicitly; there is no "current league".
"""

from types import TracebackType
from typing import Literal, Self

from pydantic import TypeAdapter

from ffa.cache import DiskCache
from ffa.config import Settings
from ffa.http import HttpClient
from ffa.sleeper.models import (
    League,
    LeagueUser,
    Matchup,
    NflState,
    Player,
    Roster,
    SleeperUser,
    Transaction,
    TrendingPlayer,
)

BASE_URL = "https://api.sleeper.app/v1"

# 2 requests/second is 120/minute: about an eighth of Sleeper's stated ceiling.
MIN_REQUEST_INTERVAL = 0.5

MINUTE = 60.0
HOUR = 60 * MINUTE
DAY = 24 * HOUR

TTL_PLAYERS = DAY  # ~2.5MB gzipped, 12k entries, changes slowly
TTL_STABLE = HOUR  # user identity, league settings, league members
TTL_LIVE = 5 * MINUTE  # rosters, matchups, transactions, NFL state
TTL_TRENDING = 15 * MINUTE

_PLAYERS = TypeAdapter(dict[str, Player])
_TRENDING = TypeAdapter(list[TrendingPlayer])
_LEAGUES = TypeAdapter(list[League])
_ROSTERS = TypeAdapter(list[Roster])
_LEAGUE_USERS = TypeAdapter(list[LeagueUser])
_MATCHUPS = TypeAdapter(list[Matchup])
_TRANSACTIONS = TypeAdapter(list[Transaction])


class SleeperClient:
    """Typed accessors over :class:`ffa.http.HttpClient` for the Sleeper endpoints."""

    def __init__(self, http: HttpClient) -> None:
        self._http = http

    @classmethod
    def from_settings(cls, settings: Settings, *, refresh: bool = False) -> Self:
        """Build a live client that caches under ``settings.cache_dir``.

        ``refresh`` skips cache reads (results are still written back).
        """
        http = HttpClient(
            BASE_URL,
            cache=DiskCache(settings.cache_dir / "sleeper"),
            refresh=refresh,
            min_interval=MIN_REQUEST_INTERVAL,
        )
        return cls(http)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- users -----------------------------------------------------------------

    def get_user(self, username_or_id: str) -> SleeperUser | None:
        """Look up a user by username or user_id. None if Sleeper has no such user.

        Sleeper answers an unknown user with HTTP 200 and a JSON ``null``.
        Usernames can change; persist ``user_id``.
        """
        data = self._http.get_json(f"/user/{username_or_id}", ttl=TTL_STABLE)
        return None if data is None else SleeperUser.model_validate(data)

    def get_user_leagues(self, user_id: str, season: str | int, sport: str = "nfl") -> list[League]:
        """All of a user's leagues for one season, with settings and scoring."""
        data = self._http.get_json(f"/user/{user_id}/leagues/{sport}/{season}", ttl=TTL_STABLE)
        return _LEAGUES.validate_python(data)

    # -- leagues ---------------------------------------------------------------

    def get_league(self, league_id: str) -> League:
        """League settings, scoring settings, and roster positions."""
        data = self._http.get_json(f"/league/{league_id}", ttl=TTL_STABLE)
        return League.model_validate(data)

    def get_rosters(self, league_id: str) -> list[Roster]:
        data = self._http.get_json(f"/league/{league_id}/rosters", ttl=TTL_LIVE)
        return _ROSTERS.validate_python(data)

    def get_league_users(self, league_id: str) -> list[LeagueUser]:
        data = self._http.get_json(f"/league/{league_id}/users", ttl=TTL_STABLE)
        return _LEAGUE_USERS.validate_python(data)

    def get_matchups(self, league_id: str, week: int) -> list[Matchup]:
        """One entry per team; the two teams sharing a ``matchup_id`` face each other."""
        data = self._http.get_json(f"/league/{league_id}/matchups/{week}", ttl=TTL_LIVE)
        return _MATCHUPS.validate_python(data)

    def get_transactions(self, league_id: str, week: int) -> list[Transaction]:
        """Trades, waivers, and free-agent moves for a week.

        Sleeper's ``round`` path parameter is the NFL week.
        """
        data = self._http.get_json(f"/league/{league_id}/transactions/{week}", ttl=TTL_LIVE)
        return _TRANSACTIONS.validate_python(data)

    # -- NFL-wide --------------------------------------------------------------

    def get_nfl_state(self) -> NflState:
        """Current NFL season, season type, and week."""
        return NflState.model_validate(self._http.get_json("/state/nfl", ttl=TTL_LIVE))

    def get_players(self) -> dict[str, Player]:
        """Every NFL player and team defense, keyed by Sleeper ``player_id``.

        Cached on disk for 24 hours as Sleeper requests. If a refresh fails, the
        expired copy is served rather than failing the run.
        """
        data = self._http.get_json("/players/nfl", ttl=TTL_PLAYERS, stale_if_error=True)
        return _PLAYERS.validate_python(data)

    def get_trending(
        self,
        kind: Literal["add", "drop"],
        *,
        lookback_hours: int = 24,
        limit: int = 25,
    ) -> list[TrendingPlayer]:
        """Most added or dropped players across Sleeper over the lookback window.

        Sleeper asks that trending data be attributed to Sleeper when shown.
        """
        data = self._http.get_json(
            f"/players/nfl/trending/{kind}",
            params={"lookback_hours": lookback_hours, "limit": limit},
            ttl=TTL_TRENDING,
        )
        return _TRENDING.validate_python(data)
