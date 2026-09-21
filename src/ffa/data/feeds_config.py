"""The news configuration file (YAML): which sources are on, and which RSS feeds to read.

Validation is strict on purpose. An unknown key, a bad URL, or a team code that does not
exist is an error naming the file and the problem, never a feed that quietly does nothing.
"""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ffa.data.teams import normalize_team


class ConfigError(Exception):
    """The news configuration file is missing, unreadable, or invalid."""


class SourceToggles(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sleeper_injuries: bool = True
    nflverse_injuries: bool = True


class FeedConfig(BaseModel):
    """One RSS or Atom feed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    url: str
    kind: Literal["national", "team", "beat"] = "national"
    team: str | None = None  # the team a "team" or "beat" feed covers; lets the matcher lean on it
    enabled: bool = True

    @field_validator("url")
    @classmethod
    def _http_only(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError("url must start with http:// or https://")
        return value

    @model_validator(mode="after")
    def _team_rules(self) -> Self:
        if self.team is not None and normalize_team(self.team) is None:
            raise ValueError(f"team {self.team!r} is not an NFL team code (try KC, SF, LAR, ...)")
        if self.kind in ("team", "beat") and self.team is None:
            raise ValueError(f"a {self.kind} feed needs a team")
        return self

    @property
    def team_code(self) -> str | None:
        return normalize_team(self.team)


class NewsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: SourceToggles = Field(default_factory=SourceToggles)
    feeds: list[FeedConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        names = [feed.name for feed in self.feeds]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValueError(f"feed names must be unique; repeated: {', '.join(repeated)}")
        return self

    @property
    def enabled_feeds(self) -> list[FeedConfig]:
        return [feed for feed in self.feeds if feed.enabled]


def load_news_config(path: Path) -> NewsConfig:
    """Read and validate the YAML file at ``path``."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read news config {path}: {exc.strerror or exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path} is not valid YAML: {exc}") from exc
    if data is None:
        return NewsConfig()
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping with 'sources' and 'feeds' at the top")
    try:
        return NewsConfig.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in err['loc']) or 'file'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ConfigError(f"{path} is invalid: {problems}") from exc
