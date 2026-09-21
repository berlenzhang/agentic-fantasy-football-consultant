"""`.env.example` is the committed template for `.env` (see CLAUDE.md). Keep it honest."""

from pathlib import Path

from dotenv import dotenv_values

from ffa.config import Settings

EXAMPLE = Path(__file__).parent.parent / ".env.example"
DEFAULTED = {"TIMEZONE": "America/New_York"}  # the only key that ships with a value


def test_lists_exactly_the_keys_settings_reads() -> None:
    documented = set(dotenv_values(EXAMPLE))
    assert documented == {name.upper() for name in Settings.model_fields}


def test_ships_no_values_but_the_timezone_default() -> None:
    """The template is committed to git, so it must never carry a real key or id."""
    filled = {k: v for k, v in dotenv_values(EXAMPLE).items() if v}
    assert filled == DEFAULTED


def test_copying_it_unchanged_gives_a_working_configuration() -> None:
    settings = Settings(_env_file=EXAMPLE)  # type: ignore[call-arg]
    assert settings.league_ids == []
    assert settings.timezone == "America/New_York"
    assert settings.cache_dir == Path.home() / ".cache" / "ffa"  # blank means default, not "."
    assert settings.data_dir == Path.home() / ".local" / "share" / "ffa"
