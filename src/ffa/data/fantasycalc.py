"""Trade values from FantasyCalc (https://fantasycalc.com), for the Trade Analyst.

FantasyCalc derives its values from real trades across fantasy sites. What was checked on
2026-09-24 (recorded in docs/news_sources.md):

* ``api.fantasycalc.com`` has no robots.txt (404: no rules); requests still go through
  ``RobotsGate`` like every other fetch here.
* Terms of Use (effective 2024-02-24): non-commercial use is allowed; every place the data is
  shown must credit "FantasyCalc" and link to fantasycalc.com (:data:`ATTRIBUTION`,
  :data:`SITE_URL`); API responses should be cached, ideally fetched once a day; and **only the
  endpoints on the API Docs page may be called** — this module calls exactly one,
  ``GET /values/current``.
* Each value carries the player's ``sleeperId``, so no name matching is needed.

Values depend on league format, read from the league's own settings (:func:`value_format`):
dynasty or not, 1 QB or superflex, team count, PPR, and TE premium, each snapped to the nearest
value FantasyCalc accepts.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Literal, Self

from ffa.cache import DiskCache
from ffa.config import Settings
from ffa.data.news import SourceError
from ffa.data.robots import USER_AGENT, RobotsGate
from ffa.http import HttpClient
from ffa.sleeper.models import League

BASE_URL = "https://api.fantasycalc.com"
SITE_URL = "https://fantasycalc.com"
ATTRIBUTION = "Trade values: FantasyCalc (fantasycalc.com)"
TTL = 24 * 60 * 60.0  # the terms ask for caching, ideally one fetch a day
MIN_REQUEST_INTERVAL = 1.0
DYNASTY_LEAGUE_TYPE = 2  # Sleeper: 0 redraft, 1 keeper, 2 dynasty

_TEAMS = (8, 10, 12, 14)
_PPR = (0.0, 0.5, 1.0)
Tep = Literal["none", "te+", "te++"]


@dataclass(frozen=True)
class ValueFormat:
    is_dynasty: bool
    num_qbs: int  # 1, or 2 for superflex/2QB
    num_teams: int
    ppr: float
    tep: Tep

    def params(self) -> dict[str, str | int]:
        return {
            "isDynasty": "true" if self.is_dynasty else "false",
            "numQbs": self.num_qbs,
            "numTeams": self.num_teams,
            "ppr": f"{self.ppr:g}",
            "tep": self.tep,
        }


def value_format(league: League) -> ValueFormat:
    """The FantasyCalc format closest to this league. TE premium mapping is an assumption:
    FantasyCalc names its tiers ``te+``/``te++`` without saying what bonus each means, so an
    extra 0.5 a catch or more is ``te+`` and 1.0 or more ``te++``."""
    slots = league.starter_slots
    teams = league.settings.num_teams or league.total_rosters or 12
    bonus_te = league.scoring_settings.get("bonus_rec_te", 0.0)
    return ValueFormat(
        is_dynasty=league.settings.type == DYNASTY_LEAGUE_TYPE,
        num_qbs=2 if ("SUPER_FLEX" in slots or slots.count("QB") >= 2) else 1,
        num_teams=min(_TEAMS, key=lambda t: (abs(t - teams), t)),
        ppr=min(_PPR, key=lambda p: abs(p - league.scoring_settings.get("rec", 0.0))),
        tep="te++" if bonus_te >= 1.0 else "te+" if bonus_te >= 0.5 else "none",
    )


@dataclass(frozen=True)
class TradeValue:
    sleeper_id: str
    name: str
    position: str
    value: int
    overall_rank: int | None
    position_rank: int | None
    trend_30_day: int | None


def parse_values(body: Any) -> dict[str, TradeValue]:
    """Values by Sleeper player id. Draft picks and players without a Sleeper id are skipped."""
    if not isinstance(body, list):
        raise SourceError("FantasyCalc returned something other than a list of values")
    values: dict[str, TradeValue] = {}
    for entry in body:
        player = entry.get("player") or {}
        sleeper_id = player.get("sleeperId")
        if not sleeper_id or player.get("position") == "PICK":
            continue
        values[str(sleeper_id)] = TradeValue(
            sleeper_id=str(sleeper_id),
            name=str(player.get("name", sleeper_id)),
            position=str(player.get("position", "?")),
            value=int(entry.get("value") or 0),
            overall_rank=entry.get("overallRank"),
            position_rank=entry.get("positionRank"),
            trend_30_day=entry.get("trend30Day"),
        )
    return values


class FantasyCalcClient:
    def __init__(self, http: HttpClient, *, owned: Sequence[HttpClient] = ()) -> None:
        self._http = http
        self._owned = list(owned)

    @classmethod
    def from_settings(cls, settings: Settings, *, refresh: bool = False) -> Self:
        cache = DiskCache(settings.cache_dir / "fantasycalc")
        robots_http = HttpClient("", cache=cache, user_agent=USER_AGENT)
        http = HttpClient(
            BASE_URL,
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

    def values(self, fmt: ValueFormat) -> Mapping[str, TradeValue]:
        """``GET /values/current`` for ``fmt``, cached a day (served stale if FantasyCalc is
        down: yesterday's values beat none)."""
        body = self._http.get_json(
            "/values/current", params=fmt.params(), ttl=TTL, stale_if_error=True
        )
        return parse_values(body)
