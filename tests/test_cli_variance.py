"""`ffa compute-variance` end to end: fixture-backed Sleeper, a fake nflverse stats source
(the real one talks to GitHub, which tests never do — see tests/test_nflverse_stats.py for
that plumbing)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import ffa.cli
from conftest import LEAGUE_ID, MANAGER1_ID, FixtureServer
from ffa.cli import app
from ffa.data.news import SourceError
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import StatLine
from ffa.sleeper import SleeperClient
from ffa.store.state import StateStore

runner = CliRunner()


def actual(player_id: str, week: int, position: str, **stats: float) -> WeeklyActual:
    return WeeklyActual(
        player_id=player_id, season=2026, week=week, position=position, stats=StatLine(**stats)
    )


class FakeStatsSource:
    def __init__(self, actuals: list[WeeklyActual] | None = None, error: Exception | None = None):
        self._actuals = actuals or []
        self._error = error
        self.closed = False

    def fetch(self) -> list[WeeklyActual]:
        if self._error is not None:
            raise self._error
        return self._actuals

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "FakeStatsSource":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    # A real file, not :memory:, so the CLI's own `with state_store() as store:` can close its
    # connection (as production code does) while tests still reopen the same file afterward to
    # check what was persisted.
    return tmp_path / "ffa.sqlite"


@pytest.fixture
def cli_env(
    monkeypatch: pytest.MonkeyPatch, sleeper: SleeperClient, server: FixtureServer, db_path: Path
) -> FixtureServer:
    server.overrides["user/manager1"] = {"user_id": MANAGER1_ID, "username": "manager1"}
    monkeypatch.setenv("SLEEPER_USERNAME", "manager1")
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", LEAGUE_ID)
    monkeypatch.setattr(ffa.cli, "sleeper_client", lambda *, refresh=False: sleeper)
    monkeypatch.setattr(ffa.cli, "state_store", lambda: StateStore(db_path))
    return server


def fake_source(monkeypatch: pytest.MonkeyPatch, source: FakeStatsSource) -> None:
    monkeypatch.setattr(ffa.cli, "nflverse_stats_source", lambda *a, **k: source)


def test_computes_and_stores_a_bucket_for_the_configured_league(
    cli_env: FixtureServer, monkeypatch: pytest.MonkeyPatch, db_path: Path
) -> None:
    weekly_actuals = [
        actual("1", week, "QB", pass_yd=yards)
        for week, yards in enumerate([200.0, 220.0, 240.0, 260.0, 280.0, 300.0], start=1)
    ]
    fake_source(monkeypatch, FakeStatsSource(weekly_actuals))

    result = runner.invoke(app, ["compute-variance", "--min-sample", "3"])
    assert result.exit_code == 0, result.output
    assert f"{LEAGUE_ID}: 1 bucket(s) from 6 weekly stat line(s)" in result.output

    with StateStore(db_path) as store:
        buckets = store.latest_distribution_params(LEAGUE_ID)
    assert len(buckets) == 1
    assert buckets[0].position == "QB"
    assert buckets[0].tier == "QB1"  # the only QB in the data
    assert buckets[0].sample_size == 6
    assert buckets[0].payload["family"] == "empirical"


def test_not_enough_data_is_zero_buckets_not_an_error(
    cli_env: FixtureServer, monkeypatch: pytest.MonkeyPatch, db_path: Path
) -> None:
    fake_source(monkeypatch, FakeStatsSource([actual("1", 1, "QB", pass_yd=250.0)]))
    result = runner.invoke(app, ["compute-variance"])  # default min_sample is 20
    assert result.exit_code == 0, result.output
    assert f"{LEAGUE_ID}: 0 bucket(s) from 1 weekly stat line(s)" in result.output
    with StateStore(db_path) as store:
        assert store.latest_distribution_params(LEAGUE_ID) == []


def test_the_stats_client_is_always_closed(
    cli_env: FixtureServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = FakeStatsSource([])
    fake_source(monkeypatch, source)
    runner.invoke(app, ["compute-variance"])
    assert source.closed


def test_a_missing_seasons_file_is_a_clean_error(
    cli_env: FixtureServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_source(monkeypatch, FakeStatsSource(error=SourceError("nflverse has no such file yet")))
    result = runner.invoke(app, ["compute-variance"])
    assert result.exit_code == 1
    assert "nflverse has no such file yet" in result.output


def test_requires_a_username(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLEEPER_USERNAME", raising=False)
    result = runner.invoke(app, ["compute-variance"])
    assert result.exit_code != 0 and "SLEEPER_USERNAME" in result.output


def test_a_sleeper_outage_is_a_clean_error(cli_env: FixtureServer, server: FixtureServer) -> None:
    server.fail_with = 503
    result = runner.invoke(app, ["compute-variance"])
    assert result.exit_code == 1 and "Sleeper request failed" in result.output


def test_the_league_option_overrides_the_configured_leagues(
    cli_env: FixtureServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", "999")
    fake_source(monkeypatch, FakeStatsSource([]))
    result = runner.invoke(app, ["compute-variance", "--league-id", LEAGUE_ID])
    assert result.exit_code == 0, result.output
    assert LEAGUE_ID in result.output
