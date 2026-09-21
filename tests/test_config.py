from pathlib import Path
from typing import Any

import pytest

from ffa.config import Settings


def _settings(**kwargs: Any) -> Settings:
    """Build settings from explicit values, ignoring any local .env."""
    return Settings(_env_file=None, **kwargs)  # type: ignore[call-arg]


def test_league_ids_splits_and_strips() -> None:
    assert _settings(sleeper_league_ids=" 123, 456 ,789 ").league_ids == ["123", "456", "789"]


def test_league_ids_empty_when_unset() -> None:
    assert _settings().league_ids == []


def test_timezone_defaults() -> None:
    assert _settings().timezone == "America/New_York"


def test_cache_dir_defaults_under_the_home_directory() -> None:
    assert _settings().cache_dir == Path.home() / ".cache" / "ffa"


def test_cache_dir_expands_tilde() -> None:
    assert _settings(cache_dir="~/ffa-cache").cache_dir == Path.home() / "ffa-cache"


def test_blank_env_values_fall_back_to_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # .env.example ships `CACHE_DIR=` and friends blank; that must not mean "." or "".
    (tmp_path / ".env").write_text("CACHE_DIR=\nTIMEZONE=\nSLEEPER_USERNAME=\n")
    monkeypatch.chdir(tmp_path)
    settings = Settings()
    assert settings.cache_dir == Path.home() / ".cache" / "ffa"
    assert settings.timezone == "America/New_York"
    assert settings.sleeper_username == ""


def test_data_dir_defaults_apart_from_the_deletable_cache() -> None:
    settings = _settings()
    assert settings.data_dir == Path.home() / ".local" / "share" / "ffa"
    assert settings.state_db_path == settings.data_dir / "ffa.sqlite"
    assert settings.data_dir != settings.cache_dir  # deleting the cache must not touch state


def test_data_dir_expands_tilde_and_ignores_blank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _settings(data_dir="~/ffa-state").data_dir == Path.home() / "ffa-state"
    (tmp_path / ".env").write_text("DATA_DIR=\n")
    monkeypatch.chdir(tmp_path)
    assert Settings().data_dir == Path.home() / ".local" / "share" / "ffa"
