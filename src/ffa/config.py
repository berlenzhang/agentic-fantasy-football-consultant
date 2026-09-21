"""Application settings, loaded from the environment and a local ``.env``.

``.env`` is gitignored; ``.env.example`` documents every key.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    ``sleeper_league_ids`` is stored as the raw comma-separated string so the
    value stays readable in ``.env``; use :attr:`league_ids` to iterate.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # A blank `KEY=` line in .env (as in .env.example) means "use the default".
        env_ignore_empty=True,
    )

    sleeper_username: str = ""
    sleeper_league_ids: str = ""

    anthropic_api_key: str = ""
    resend_api_key: str = ""
    email_to: str = ""
    healthcheck_url: str = ""

    timezone: str = Field(default="America/New_York")

    # Where HTTP response caches live; safe to delete at any time.
    cache_dir: Path = Field(default_factory=lambda: Path.home() / ".cache" / "ffa")

    @field_validator("cache_dir")
    @classmethod
    def _expand_home(cls, value: Path) -> Path:
        return value.expanduser()

    @property
    def league_ids(self) -> list[str]:
        """Configured league ids, in the order they were listed."""
        return [part.strip() for part in self.sleeper_league_ids.split(",") if part.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read once."""
    return Settings()
