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
    # Resend's shared test sender only delivers to the account owner's own address, which is
    # this system's case; use a verified domain to send from your own.
    email_from: str = "ffa <onboarding@resend.dev>"
    healthcheck_url: str = ""

    timezone: str = Field(default="America/New_York")

    # Where HTTP response caches live; safe to delete at any time.
    cache_dir: Path = Field(default_factory=lambda: Path.home() / ".cache" / "ffa")

    # The YAML file choosing news sources and RSS feeds (see config/news_feeds.yaml).
    news_feeds_file: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "config" / "news_feeds.yaml"
    )

    # Where durable state lives (the SQLite store). Unlike the cache this is NOT safe
    # to delete: it remembers which alerts were sent and what each run did.
    data_dir: Path = Field(default_factory=lambda: Path.home() / ".local" / "share" / "ffa")

    @field_validator("cache_dir", "data_dir", "news_feeds_file")
    @classmethod
    def _expand_home(cls, value: Path) -> Path:
        return value.expanduser()

    @property
    def state_db_path(self) -> Path:
        return self.data_dir / "ffa.sqlite"

    @property
    def league_ids(self) -> list[str]:
        """Configured league ids, in the order they were listed."""
        return [part.strip() for part in self.sleeper_league_ids.split(",") if part.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read once."""
    return Settings()
