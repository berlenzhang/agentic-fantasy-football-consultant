from typer.testing import CliRunner

from ffa.cli import app

runner = CliRunner()


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in (
        "sync",
        "import-projections",
        "simulate",
        "compute-variance",
        "advise",
        "send-email",
        "daily",
    ):
        assert command in result.output


def test_league_command_requires_a_league(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", "")
    from ffa.config import get_settings

    get_settings.cache_clear()
    result = runner.invoke(app, ["sync"])
    assert result.exit_code != 0


def test_league_command_accepts_explicit_league() -> None:
    result = runner.invoke(app, ["sync", "--league-id", "42"])
    assert result.exit_code == 0
    assert "42" in result.output
