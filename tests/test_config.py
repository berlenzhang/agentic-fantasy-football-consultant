from ffa.config import Settings


def _settings(**kwargs: str) -> Settings:
    """Build settings from explicit values, ignoring any local .env."""
    return Settings(_env_file=None, **kwargs)  # type: ignore[call-arg]


def test_league_ids_splits_and_strips() -> None:
    assert _settings(sleeper_league_ids=" 123, 456 ,789 ").league_ids == ["123", "456", "789"]


def test_league_ids_empty_when_unset() -> None:
    assert _settings().league_ids == []


def test_timezone_defaults() -> None:
    assert _settings().timezone == "America/New_York"
