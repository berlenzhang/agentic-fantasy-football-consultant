"""`ffa roster` end to end over the recorded fixtures."""

import pytest
from typer.testing import CliRunner

import ffa.cli
from conftest import LEAGUE_ID, MANAGER1_ID, FixtureServer
from ffa.cli import app
from ffa.sleeper import SleeperClient

runner = CliRunner()


@pytest.fixture
def cli_env(
    monkeypatch: pytest.MonkeyPatch, sleeper: SleeperClient, server: FixtureServer
) -> FixtureServer:
    """Point the CLI at the fixture-backed client, as user 'manager1' (owner of roster 1)."""
    server.overrides["user/manager1"] = {
        "user_id": MANAGER1_ID,
        "username": "manager1",
        "display_name": "Manager 1",
    }
    monkeypatch.setenv("SLEEPER_USERNAME", "manager1")
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", LEAGUE_ID)
    monkeypatch.setattr(ffa.cli, "sleeper_client", lambda *, refresh=False: sleeper)
    return server


def test_prints_starters_and_bench_with_position_team_and_injury(cli_env: FixtureServer) -> None:
    result = runner.invoke(app, ["roster"])
    assert result.exit_code == 0, result.output
    out = result.output
    assert f"Sleeper Friends League [{LEAGUE_ID}]" in out and "Team 1" in out
    assert out.index("STARTERS") < out.index("BENCH")
    starters, bench = out.split("BENCH")
    assert "Lamar Jackson" in starters and "QB" in starters and "BAL" in starters
    assert "NA (Undisclosed)" in starters  # Robert Woods, as Sleeper reports him
    assert "Cleveland Browns" in starters and "Alvin Kamara" in starters
    assert "Matthew Stafford" in bench


def test_only_reads_from_sleeper(cli_env: FixtureServer) -> None:
    runner.invoke(app, ["roster"])
    assert {r.method for r in cli_env.requests} == {"GET"}


def test_league_id_option_overrides_configured_leagues(
    cli_env: FixtureServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", "999")
    result = runner.invoke(app, ["roster", "--league-id", LEAGUE_ID])
    assert result.exit_code == 0, result.output
    assert LEAGUE_ID in result.output


def test_requires_a_username(cli_env: FixtureServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLEEPER_USERNAME")
    result = runner.invoke(app, ["roster"])
    assert result.exit_code != 0
    assert "SLEEPER_USERNAME" in result.output


def test_unknown_username_exits_nonzero(cli_env: FixtureServer) -> None:
    cli_env.overrides["user/manager1"] = None
    result = runner.invoke(app, ["roster"])
    assert result.exit_code == 1
    assert "no user named 'manager1'" in result.output


def test_user_without_a_roster_in_the_league_exits_nonzero(cli_env: FixtureServer) -> None:
    cli_env.overrides["user/manager1"] = {"user_id": "424242", "username": "manager1"}
    result = runner.invoke(app, ["roster"])
    assert result.exit_code == 1
    assert f"no roster in league {LEAGUE_ID}" in result.output


def test_sleeper_outage_is_a_clean_error_not_a_traceback(cli_env: FixtureServer) -> None:
    cli_env.fail_with = 503
    result = runner.invoke(app, ["roster"])
    assert result.exit_code == 1
    assert "Sleeper request failed" in result.output
