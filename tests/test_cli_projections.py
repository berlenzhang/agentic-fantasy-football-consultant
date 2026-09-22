"""`ffa import-projections` end to end over the recorded Sleeper fixtures, no network."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import ffa.cli
from conftest import LEAGUE_ID, MANAGER1_ID, FixtureServer
from ffa.cli import app
from ffa.sleeper import SleeperClient

runner = CliRunner()


@pytest.fixture
def cli_env(
    monkeypatch: pytest.MonkeyPatch,
    sleeper: SleeperClient,
    server: FixtureServer,
    tmp_path: Path,
) -> FixtureServer:
    server.overrides["user/manager1"] = {"user_id": MANAGER1_ID, "username": "manager1"}
    monkeypatch.setenv("SLEEPER_USERNAME", "manager1")
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", LEAGUE_ID)
    monkeypatch.setenv("PROJECTIONS_DIR", str(tmp_path))
    monkeypatch.setattr(ffa.cli, "sleeper_client", lambda *, refresh=False: sleeper)
    return server


def write_csv(path: Path, text: str) -> Path:
    dedented = "\n".join(line.strip() for line in text.strip().splitlines())
    path.write_text(dedented + "\n", encoding="utf-8")
    return path


def test_imports_and_matches_a_dropped_csv(cli_env: FixtureServer, tmp_path: Path) -> None:
    write_csv(
        tmp_path / "week2.csv",
        """
        player,team,pos,pass_yd,pass_td,proj_pts
        Lamar Jackson,BAL,QB,265,2,22.4
        """,
    )
    result = runner.invoke(app, ["import-projections"])
    assert result.exit_code == 0, result.output
    assert "week 2: 1 row(s) matched, 0 unmatched" in result.output
    assert "1 file(s) ok, 0 failed" in result.output


def test_the_week_option_overrides_the_current_week(cli_env: FixtureServer, tmp_path: Path) -> None:
    write_csv(tmp_path / "week5.csv", "player,team,pos\nLamar Jackson,BAL,QB\n")
    result = runner.invoke(app, ["import-projections", "--week", "5"])
    assert result.exit_code == 0
    assert "week 5:" in result.output


def test_source_imports_one_specific_file_outside_projections_dir(
    cli_env: FixtureServer, tmp_path: Path
) -> None:
    outside = tmp_path.parent / "elsewhere.csv"
    write_csv(outside, "player,team,pos\nLamar Jackson,BAL,QB\n")
    result = runner.invoke(app, ["import-projections", "--source", str(outside)])
    assert result.exit_code == 0, result.output
    assert "1 file(s) ok" in result.output


def test_a_missing_source_file_is_a_clean_error(cli_env: FixtureServer) -> None:
    result = runner.invoke(app, ["import-projections", "--source", "/no/such/file.csv"])
    assert result.exit_code == 1
    assert "no such file" in result.output


def test_unmatched_rows_are_kept_and_shown_on_request(
    cli_env: FixtureServer, tmp_path: Path
) -> None:
    write_csv(tmp_path / "week2.csv", "player,team,pos\nSomeone Nobody Knows,BAL,WR\n")
    default = runner.invoke(app, ["import-projections"])
    assert "1 unmatched" in default.output
    assert "Someone Nobody Knows" not in default.output

    verbose = runner.invoke(app, ["import-projections", "--show-unmatched"])
    assert "Someone Nobody Knows" in verbose.output


def test_a_bad_file_is_reported_and_fails_when_its_the_only_one(
    cli_env: FixtureServer, tmp_path: Path
) -> None:
    write_csv(tmp_path / "bad.csv", "player,team\nLamar Jackson,BAL\n")  # missing `pos`
    result = runner.invoke(app, ["import-projections"])
    assert result.exit_code == 1
    assert "warning: file bad.csv failed" in result.output
    assert "0 file(s) ok, 1 failed" in result.output


def test_a_good_file_survives_a_bad_sibling(cli_env: FixtureServer, tmp_path: Path) -> None:
    write_csv(tmp_path / "good.csv", "player,team,pos\nLamar Jackson,BAL,QB\n")
    write_csv(tmp_path / "bad.csv", "player,team\nLamar Jackson,BAL\n")
    result = runner.invoke(app, ["import-projections"])
    assert result.exit_code == 0, result.output
    assert "1 file(s) ok, 1 failed" in result.output


def test_a_missing_projections_dir_is_a_clean_error(
    cli_env: FixtureServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROJECTIONS_DIR", "/no/such/directory")
    result = runner.invoke(app, ["import-projections"])
    assert result.exit_code == 1
    assert "PROJECTIONS_DIR does not exist" in result.output


def test_requires_a_username(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLEEPER_USERNAME", raising=False)
    result = runner.invoke(app, ["import-projections"])
    assert result.exit_code != 0 and "SLEEPER_USERNAME" in result.output


def test_a_sleeper_outage_is_a_clean_error(cli_env: FixtureServer, server: FixtureServer) -> None:
    server.fail_with = 503
    result = runner.invoke(app, ["import-projections"])
    assert result.exit_code == 1 and "Sleeper request failed" in result.output
