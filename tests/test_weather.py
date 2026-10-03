"""data.weather: Open-Meteo forecasts for outdoor games, and which ones become evidence."""

import json
from dataclasses import replace
from typing import Any

import httpx
import pytest

from conftest import WEATHER_FIXTURES, load_games
from ffa.data.news import SourceError
from ffa.data.stadiums import locate
from ffa.data.weather import (
    ATTRIBUTION,
    GameWeather,
    OpenMeteoClient,
    forecast_url,
    parse_forecast,
    weather_evidence,
)
from ffa.http import HttpClient

GAMES = load_games()
TNF = GAMES[0]  # ATL at GB, Lambeau Field
RECORDED = json.loads((WEATHER_FIXTURES / "lambeau.json").read_text())


def test_the_recorded_forecast_parses_and_is_quiet() -> None:
    forecast = parse_forecast(TNF, "https://example.test/f", RECORDED)
    assert forecast.temperature_f == RECORDED["hourly"]["temperature_2m"][0]
    assert forecast.wind_mph == max(RECORDED["hourly"]["wind_speed_10m"])
    assert forecast.notable() == []  # a mild September night
    assert weather_evidence([forecast]) == []  # quiet forecasts say nothing


def calm(**changes: Any) -> GameWeather:
    base = GameWeather(TNF, "https://example.test/f", 60.0, 5.0, 8.0, 0.0, 0.0)
    return replace(base, **changes)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"wind_mph": 18.0}, "wind 18 mph"),
        ({"gust_mph": 30.0}, "gusts 30"),
        ({"precip_probability": 70.0, "precip_inches": 0.3}, "70% chance of precipitation"),
        ({"temperature_f": 12.0}, "12°F at kickoff"),
    ],
)
def test_notable_conditions(changes: dict[str, float], reason: str) -> None:
    assert any(reason in r for r in calm(**changes).notable())


def test_a_likely_but_trivial_drizzle_is_not_notable() -> None:
    assert calm(precip_probability=80.0, precip_inches=0.01).notable() == []


def test_notable_weather_is_evidence_for_both_teams_with_attribution() -> None:
    evidence = weather_evidence([calm(wind_mph=22.0)])
    assert [e.team for e in evidence] == ["ATL", "GB"]
    assert all(e.kind == "weather" and e.player_id is None for e in evidence)
    assert all(ATTRIBUTION in e.text and e.url == "https://example.test/f" for e in evidence)


def test_null_hours_are_skipped_and_an_empty_forecast_is_an_error() -> None:
    body = {
        "hourly": {
            "temperature_2m": [40.0, None],
            "wind_speed_10m": [None, 20.0],
            "wind_gusts_10m": [None, None],
            "precipitation_probability": [None, None],
            "precipitation": [None, None],
        }
    }
    forecast = parse_forecast(TNF, "u", body)
    assert (forecast.wind_mph, forecast.gust_mph, forecast.precip_probability) == (20.0, 20.0, 0.0)
    empty = {"hourly": {k: [None] for k in body["hourly"]}}
    with pytest.raises(SourceError, match="no forecast yet"):
        parse_forecast(TNF, "u", empty)


def test_the_request_covers_the_game_hours_in_utc() -> None:
    url = forecast_url(44.501, -88.062, TNF.kickoff)
    assert "start_hour=2026-09-25T00%3A00" in url and "end_hour=2026-09-25T04%3A00" in url
    assert "temperature_unit=fahrenheit" in url and "wind_speed_unit=mph" in url


def test_venues_are_found_by_name_before_id() -> None:
    assert locate("GNB00", "Lambeau Field") == (44.501, -88.062)
    # nflverse files a Jaguars "home" game at Tottenham under Jacksonville's own id
    assert locate("JAX00", "Tottenham Hotspur Stadium") == locate("LON02", "")
    assert locate("XYZ99", "Nowhere Park") is None


def test_the_client_skips_covered_and_unknown_venues_and_isolates_failures() -> None:
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "latitude=44.501" in str(request.url):
            return httpx.Response(200, json=RECORDED)
        return httpx.Response(500)

    client = OpenMeteoClient(
        HttpClient(
            "",
            client=httpx.Client(transport=httpx.MockTransport(respond)),
            max_attempts=1,
            min_interval=0.0,
        )
    )
    dome = next(g for g in GAMES if g.roof == "dome")
    unknown = replace(TNF, game_id="x", stadium_id="XYZ99", stadium="Nowhere Park")
    elsewhere = next(g for g in GAMES if g.roof == "outdoors" and g.stadium != "Lambeau Field")
    report = client.forecasts([TNF, dome, unknown, elsewhere])
    assert [f.game for f in report.forecasts] == [TNF]
    assert len(report.skipped) == 2 and "no known location" in report.skipped[0]
    assert not any(dome.stadium_id in c for c in calls)  # a dome is never looked up
