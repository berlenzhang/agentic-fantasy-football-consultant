"""Shared test setup: no live network, isolated settings, and a fixture-backed Sleeper."""

import json
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from ffa.cache import DiskCache
from ffa.config import get_settings
from ffa.http import HttpClient
from ffa.sleeper import SleeperClient

FIXTURES = Path(__file__).parent / "fixtures" / "sleeper"
LEAGUE_ID = "289646328504385536"
MANAGER1_ID = "000000000000000001"

SETTINGS_ENV = [
    "SLEEPER_USERNAME",
    "SLEEPER_LEAGUE_IDS",
    "ANTHROPIC_API_KEY",
    "RESEND_API_KEY",
    "HEALTHCHECK_URL",
    "EMAIL_TO",
    "TIMEZONE",
    "CACHE_DIR",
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
