"""Application settings, loaded from the environment and a local ``.env``.

``.env`` is gitignored; ``.env.example`` documents every key.
"""

from functools import lru_cache

from pydantic import Field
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
    )

    sleeper_username: str = ""
    sleeper_league_ids: str = ""

    anthropic_api_key: str = ""
    resend_api_key: str = ""
    email_to: str = ""
    healthcheck_url: str = ""

    timezone: str = Field(default="America/New_York")

    @property
    def league_ids(self) -> list[str]:
        """Configured league ids, in the order they were listed."""
        return [part.strip() for part in self.sleeper_league_ids.split(",") if part.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, read once."""
    return Settings()
