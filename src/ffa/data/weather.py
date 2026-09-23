"""Game-time weather for outdoor games, from Open-Meteo, turned into Lineup-agent evidence.

**Why no robots gate.** ``api.open-meteo.com`` serves ``robots.txt`` with ``Disallow: /``, but
Open-Meteo's terms of use explicitly offer this API for free non-commercial use (under 10,000
calls a day, CC BY 4.0 attribution). This package treats it the way it treats Sleeper and the
GitHub REST API — a documented API whose terms invite programmatic calls, where robots.txt
keeps search crawlers off API URLs — rather than a web page. That reading was chosen by the
repo's owner on 2026-09-23 and is recorded in docs/news_sources.md; every other fetch of a web
page or feed still goes through ``RobotsGate``. Usage here is a few calls per pre-kickoff run.

Forecasts are hourly, in UTC, over the hours a game is played. What counts as *notable*
(:data:`WIND_MPH` and friends) is a stated heuristic, not a derived fact: code decides whether a
forecast is worth an agent's attention (rule 1), and only notable forecasts become evidence.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import TracebackType
from typing import Any, Self
from urllib.parse import urlencode

from ffa.agents.evidence import Evidence
from ffa.cache import DiskCache
from ffa.config import Settings
from ffa.data.news import SourceError
from ffa.data.robots import USER_AGENT
from ffa.data.schedule import GAME_LENGTH, Game
from ffa.data.stadiums import locate
from ffa.http import HttpClient, HttpError

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SOURCE = "weather:Open-Meteo"
ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)."
TTL = 30 * 60.0  # forecasts update hourly; a pre-kickoff run and its backup can share one
MIN_REQUEST_INTERVAL = 0.5
HOURLY = "temperature_2m,precipitation_probability,precipitation,wind_speed_10m,wind_gusts_10m"

# Heuristic thresholds for "a forecast worth mentioning" — starting points, not tuned.
WIND_MPH = 15.0  # sustained wind at 10 m, any game hour
GUST_MPH = 25.0
PRECIP_PROBABILITY = 50.0  # percent, any game hour...
PRECIP_INCHES = 0.05  # ...and at least this much in total over the game
COLD_F = 25.0  # at kickoff


@dataclass(frozen=True)
class GameWeather:
    game: Game
    url: str  # the exact request, for citation
    temperature_f: float  # at kickoff
    wind_mph: float  # highest sustained over the game
    gust_mph: float
    precip_probability: float  # highest over the game, percent
    precip_inches: float  # total over the game

    def notable(self) -> list[str]:
        """Plain-language reasons this forecast could matter; empty when it doesn't."""
        reasons = []
        if self.wind_mph >= WIND_MPH or self.gust_mph >= GUST_MPH:
            reasons.append(f"wind {self.wind_mph:.0f} mph (gusts {self.gust_mph:.0f})")
        if self.precip_probability >= PRECIP_PROBABILITY and self.precip_inches >= PRECIP_INCHES:
            reasons.append(
                f"{self.precip_probability:.0f}% chance of precipitation "
                f"({self.precip_inches:.2f} in)"
            )
        if self.temperature_f <= COLD_F:
            reasons.append(f"{self.temperature_f:.0f}°F at kickoff")
        return reasons

    def summary(self) -> str:
        return (
            f"Forecast for {self.game.label} at {self.game.stadium}: "
            f"{self.temperature_f:.0f}°F at kickoff, wind up to {self.wind_mph:.0f} mph "
            f"(gusts {self.gust_mph:.0f}), precipitation chance up to "
            f"{self.precip_probability:.0f}% ({self.precip_inches:.2f} in total)."
        )


def weather_evidence(forecasts: Iterable[GameWeather]) -> list[Evidence]:
    """One :class:`Evidence` per team per *notable* forecast; quiet forecasts say nothing."""
    evidence = []
    for forecast in forecasts:
        if not forecast.notable():
            continue
        for team in sorted(forecast.game.teams):
            evidence.append(
                Evidence(
                    kind="weather",
                    text=f"{forecast.summary()} {ATTRIBUTION}",
                    source=SOURCE,
                    url=forecast.url,
                    team=team,
                    note="Notable: " + "; ".join(forecast.notable()),
                )
            )
    return evidence


def forecast_url(latitude: float, longitude: float, kickoff: datetime) -> str:
    """The Open-Meteo request covering every hour ``kickoff``'s game could be played."""
    start = kickoff.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    end = start + timedelta(hours=math.ceil(GAME_LENGTH.total_seconds() / 3600))
    query = {
        "latitude": f"{latitude:.3f}",
        "longitude": f"{longitude:.3f}",
        "hourly": HOURLY,
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "timezone": "UTC",
        "start_hour": f"{start:%Y-%m-%dT%H:%M}",
        "end_hour": f"{end:%Y-%m-%dT%H:%M}",
    }
    return f"{FORECAST_URL}?{urlencode(query)}"


def parse_forecast(game: Game, url: str, body: Any) -> GameWeather:
    """Summarize the hourly forecast. Open-Meteo sends ``null`` for an hour or a variable it
    has no forecast for (beyond its horizon); those are skipped, never read as zero weather,
    and a forecast with no temperature or wind at all is an error rather than a calm day."""

    def series(name: str) -> list[float]:
        return [float(v) for v in hourly[name] if v is not None]

    try:
        hourly = body["hourly"]
        temps, winds, gusts = (
            series("temperature_2m"),
            series("wind_speed_10m"),
            series("wind_gusts_10m"),
        )
        chances, amounts = series("precipitation_probability"), series("precipitation")
    except (KeyError, TypeError, ValueError) as exc:
        raise SourceError(f"unexpected Open-Meteo response for {game.game_id}: {exc}") from exc
    if not temps or not winds:
        raise SourceError(f"Open-Meteo has no forecast yet for {game.game_id}")
    return GameWeather(
        game=game,
        url=url,
        temperature_f=temps[0],
        wind_mph=max(winds),
        gust_mph=max(gusts, default=max(winds)),
        precip_probability=max(chances, default=0.0),
        precip_inches=sum(amounts),
    )


@dataclass(frozen=True)
class WeatherReport:
    forecasts: list[GameWeather]
    skipped: list[str]  # games with no forecast, and why (unknown venue, a failed call)


class OpenMeteoClient:
    def __init__(self, http: HttpClient) -> None:
        self._http = http

    @classmethod
    def from_settings(cls, settings: Settings, *, refresh: bool = False) -> Self:
        http = HttpClient(
            "",
            cache=DiskCache(settings.cache_dir / "weather"),
            refresh=refresh,
            user_agent=USER_AGENT,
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

    def forecasts(self, games: Sequence[Game]) -> WeatherReport:
        """A forecast for every game in ``games`` that may be played in the open. One game's
        failure never stops the rest; it is listed in ``skipped``."""
        forecasts: list[GameWeather] = []
        skipped: list[str] = []
        for game in games:
            if not game.maybe_outdoors:
                continue
            where = locate(game.stadium_id, game.stadium)
            if where is None:
                skipped.append(f"{game.label}: venue {game.stadium!r} has no known location")
                continue
            url = forecast_url(*where, game.kickoff)
            try:
                forecasts.append(parse_forecast(game, url, self._http.get_json(url, ttl=TTL)))
            except (HttpError, SourceError) as exc:
                skipped.append(f"{game.label}: {exc}")
        return WeatherReport(forecasts, skipped)
