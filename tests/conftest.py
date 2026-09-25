"""Shared test setup: no live network, isolated settings, and a fixture-backed Sleeper."""

import json
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest

from ffa.cache import DiskCache
from ffa.config import get_settings
from ffa.data.schedule import Game
from ffa.http import HttpClient
from ffa.sleeper import SleeperClient
from ffa.sleeper.models import League, Matchup, Player

FIXTURES = Path(__file__).parent / "fixtures" / "sleeper"
NEWS_FIXTURES = Path(__file__).parent / "fixtures" / "news"
LINEUP_FIXTURES = Path(__file__).parent / "fixtures" / "lineup"
SCHEDULE_FIXTURES = Path(__file__).parent / "fixtures" / "schedule"
WEATHER_FIXTURES = Path(__file__).parent / "fixtures" / "weather"
LEAGUE_ID = "289646328504385536"
MANAGER1_ID = "000000000000000001"

SETTINGS_ENV = [
    "SLEEPER_USERNAME",
    "SLEEPER_LEAGUE_IDS",
    "ANTHROPIC_API_KEY",
    "NEWS_AGENT_MODEL",
    "RESEARCH_CONCURRENCY",
    "RESEARCH_WAIVER_TARGETS",
    "SKEPTIC_ENABLED",
    "SKEPTIC_MODEL",
    "FORECASTERS_ENABLED",
    "FORECASTER_MODEL",
    "TRADE_SIM_ENABLED",
    "TRADE_SIM_RUNS",
    "TRADE_SIM_MODEL",
    "EDITOR_AGENT_MODEL",
    "LINEUP_AGENT_MODEL",
    "WAIVER_AGENT_MODEL",
    "ROSTER_PLANNER_MODEL",
    "ROSTER_AUDITOR_MODEL",
    "TRADE_ANALYST_MODEL",
    "UNTOUCHABLE_PLAYERS",
    "WAIVER_RUN_TIME",
    "TRADE_DEADLINE",
    "ROS_PROJECTIONS_DIR",
    "DAILY_COST_CAP_USD",
    "SCOUT_FAVORITE_THRESHOLD",
    "SCOUT_UNDERDOG_THRESHOLD",
    "LINEUP_CANDIDATES",
    "LINEUP_TOSS_UP_GAP",
    "LINEUP_CLOSE_CALL_GAP",
    "RESEND_API_KEY",
    "HEALTHCHECK_URL",
    "NTFY_SERVER",
    "NTFY_TOPIC",
    "NTFY_TOKEN",
    "POSTMARK_SERVER_TOKEN",
    "POSTMARK_FROM",
    "FEEDBACK_NTFY_TOPIC",
    "LOG_FORMAT",
    "LOG_LEVEL",
    "PREFERENCES_FILE",
    "LIVE_LEVERAGE",
    "EMAIL_TO",
    "EMAIL_FROM",
    "TIMEZONE",
    "CACHE_DIR",
    "DATA_DIR",
]


@pytest.fixture(autouse=True)
def no_live_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any test that tries to reach the real network fails instead of calling out."""

    def refuse(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        raise AssertionError(
            f"live network call attempted in a test: {request.method} {request.url}"
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Keep the developer's real .env and environment out of every test."""
    for name in SETTINGS_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # Settings reads ./.env
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def load_fixture(name: str) -> Any:
    return json.loads((FIXTURES / f"{name}.json").read_text())


class FakeClock:
    """A clock whose ``sleep`` advances time instantly and records what was asked."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FixtureServer:
    """Stands in for api.sleeper.app, serving recorded fixtures by path.

    Unknown paths answer 404, as Sleeper does. ``overrides`` maps a path (without
    the ``/v1/`` prefix) to a JSON value; ``fail_with`` makes every request fail.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.overrides: dict[str, Any] = {}
        self.fail_with: int | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_with is not None:
            return httpx.Response(self.fail_with)
        path = request.url.path.removeprefix("/v1/")
        if path in self.overrides:
            return httpx.Response(200, content=json.dumps(self.overrides[path]).encode())
        fixture = FIXTURES / (path.replace("/", "__") + ".json")
        if fixture.exists():
            return httpx.Response(200, content=fixture.read_bytes())
        return httpx.Response(404, text="null")

    @property
    def paths(self) -> list[str]:
        return [r.url.path.removeprefix("/v1") for r in self.requests]


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def server() -> FixtureServer:
    return FixtureServer()


@pytest.fixture
def sleeper_factory(server: FixtureServer, clock: FakeClock) -> Callable[[Path], SleeperClient]:
    """Build a SleeperClient over the fixture server, caching under the given directory."""

    def build(cache_dir: Path) -> SleeperClient:
        http = HttpClient(
            "https://api.sleeper.app/v1",
            cache=DiskCache(cache_dir),
            client=httpx.Client(transport=httpx.MockTransport(server)),
            sleep=clock.sleep,
            monotonic=clock.monotonic,
            min_interval=0.5,
        )
        return SleeperClient(http)

    return build


@pytest.fixture
def sleeper(sleeper_factory: Callable[[Path], SleeperClient], tmp_path: Path) -> SleeperClient:
    return sleeper_factory(tmp_path / "cache")


def age_cache(directory: Path, seconds: float) -> None:
    """Make every cached response in ``directory`` look ``seconds`` old."""
    then = time.time() - seconds
    for entry in directory.glob("*.bin"):
        os.utime(entry, (then, then))


# -- news ------------------------------------------------------------------------------------

ESPN_FEED = "https://www.espn.com/espn/rss/nfl/news"
NINERS_FEED = "https://www.ninersnation.com/rss/index.xml"
RELEASE_API = "https://api.github.com/repos/nflverse/nflverse-data/releases/tags/injuries"
ASSET_API = "https://api.github.com/repos/nflverse/nflverse-data/releases/assets/578375217"
SIGNED_CSV = "https://release-assets.githubusercontent.com/signed/injuries_2026.csv?sig=abc123"


class NewsServer:
    """Stands in for every host the news adapters talk to, serving recorded fixtures by URL.

    Unknown URLs answer 404, as most robots.txt files (and dead feeds) do. Add or replace
    routes with :meth:`route`.
    """

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.routes: dict[str, httpx.Response] = {}
        self.fixtures = {
            ESPN_FEED: "espn_nfl.xml",
            NINERS_FEED: "niners_nation.xml",
        }
        self.route(ESPN_FEED, (NEWS_FIXTURES / "espn_nfl.xml").read_bytes())
        self.route(NINERS_FEED, (NEWS_FIXTURES / "niners_nation.xml").read_bytes())
        self.route(RELEASE_API, (NEWS_FIXTURES / "github_release_injuries.json").read_bytes())
        self.routes[ASSET_API] = httpx.Response(302, headers={"location": SIGNED_CSV})
        self.route(SIGNED_CSV, (NEWS_FIXTURES / "injuries_2026.csv").read_bytes())

    def route(self, url: str, body: bytes | str, status: int = 200) -> None:
        content = body.encode() if isinstance(body, str) else body
        self.routes[url] = httpx.Response(status, content=content)

    def redirect(self, url: str, to: str) -> None:
        self.routes[url] = httpx.Response(302, headers={"location": to})

    def fail(self, url: str, status: int = 503) -> None:
        self.routes[url] = httpx.Response(status)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        found = self.routes.get(str(request.url))
        if found is None:
            return httpx.Response(404, text="null")
        return httpx.Response(found.status_code, content=found.content, headers=dict(found.headers))

    @property
    def urls(self) -> list[str]:
        return [str(r.url) for r in self.requests]


@pytest.fixture
def news_server() -> NewsServer:
    return NewsServer()


@pytest.fixture
def news_http_factory(news_server: NewsServer, clock: FakeClock) -> Callable[..., HttpClient]:
    """Build an HttpClient over the news fixture server (instant sleeps, no throttle delay)."""

    def build(
        *, guard: Callable[[str], None] | None = None, cache_dir: Path | None = None
    ) -> HttpClient:
        return HttpClient(
            "",
            cache=DiskCache(cache_dir) if cache_dir else None,
            guard=guard,
            user_agent="ffa-news/test",
            client=httpx.Client(transport=httpx.MockTransport(news_server)),
            sleep=clock.sleep,
            monotonic=clock.monotonic,
            max_attempts=2,
            min_interval=0.0,
        )

    return build


@dataclass(frozen=True)
class LineupScenario:
    """``tests/fixtures/lineup/week3.json``: one fictional league's week, for the Matchup
    Scout and the Lineup agent."""

    league: League
    week: int
    my_roster_id: int
    players: Mapping[str, Player]
    matchups: Sequence[Matchup]
    points: Mapping[str, float]
    residuals: Mapping[str, tuple[float, ...]]


@pytest.fixture
def lineup_scenario() -> LineupScenario:
    raw = json.loads((LINEUP_FIXTURES / "week3.json").read_text())
    players = {pid: Player.model_validate(p) for pid, p in raw["players"].items()}
    by_position = {pos: tuple(pool) for pos, pool in raw["residuals"].items()}
    return LineupScenario(
        league=League.model_validate(raw["league"]),
        week=raw["week"],
        my_roster_id=raw["my_roster_id"],
        players=players,
        matchups=[Matchup.model_validate(m) for m in raw["matchups"]],
        points=raw["projected_points"],
        residuals={
            pid: by_position[players[pid].position or ""] for pid in raw["projected_points"]
        },
    )


def load_games(season: int = 2026) -> list[Game]:
    """The recorded nflverse schedule excerpt: 2026 weeks 3-4 (and one 2025 game)."""
    import csv

    from ffa.data.schedule import parse_games

    with (SCHEDULE_FIXTURES / "games.csv").open(encoding="utf-8") as fh:
        return parse_games(csv.DictReader(fh), season=season)
