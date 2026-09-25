"""Your preferences, per league: risk tolerance and untouchable players.

Read from ``PREFERENCES_FILE`` (``config/preferences.yaml``): a ``defaults`` block and optional
per-league overrides keyed by Sleeper league id (rule 5: preferences are per league, like
everything else). A missing file means the defaults; an invalid one is an error, not a guess.

**Risk tolerance** is applied by code, never by an agent (rule 1):

* ``conservative`` — protect a lead sooner and chase upside later: the Scout switches to its
  floor posture above a 55% win probability (instead of 65%) and to ceiling only below 30%
  (instead of 40%); the most expensive FAAB tier isn't offered.
* ``balanced`` — the Scout's configured thresholds and every FAAB tier.
* ``aggressive`` — the reverse: floor only above 75%, ceiling below 50%.

**Untouchables** add to ``UNTOUCHABLE_PLAYERS`` (the environment setting, which applies to every
league): a league's list adds to the defaults' list, never replaces it, since forgetting to
protect a player is the costly mistake. Sleeper ids or full names, as in that setting.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

RiskTolerance = Literal["conservative", "balanced", "aggressive"]

# How far each tolerance moves the Scout's posture thresholds (win probability).
RISK_SHIFT: Mapping[RiskTolerance, float] = {
    "conservative": -0.10,
    "balanced": 0.0,
    "aggressive": 0.10,
}


class PreferencesError(Exception):
    """The preferences file exists but can't be read or doesn't validate."""


class LeaguePreferences(BaseModel):
    """One league's preferences, after merging its overrides onto the defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    risk_tolerance: RiskTolerance = "balanced"
    untouchable_players: tuple[str, ...] = ()

    def untouchables_with(self, env: str) -> str:
        """``UNTOUCHABLE_PLAYERS`` plus this league's list, in that setting's comma format."""
        parts = [p.strip() for p in env.split(",") if p.strip()]
        parts += [p for p in self.untouchable_players if p not in parts]
        return ", ".join(parts)


class _Override(BaseModel):
    model_config = ConfigDict(extra="forbid")

    risk_tolerance: RiskTolerance | None = None
    untouchable_players: list[str] = Field(default_factory=list)


class _File(BaseModel):
    model_config = ConfigDict(extra="forbid")

    defaults: _Override = Field(default_factory=_Override)
    leagues: dict[str, _Override] = Field(default_factory=dict)

    @field_validator("leagues", mode="before")
    @classmethod
    def _ids_are_strings(cls, value: Any) -> Any:
        # YAML reads an unquoted league id as a number; Sleeper ids are strings.
        return {str(k): v for k, v in value.items()} if isinstance(value, dict) else value


class Preferences:
    """Every league's preferences. ``for_league`` never fails: an unlisted league gets the
    defaults."""

    def __init__(self, defaults: _Override | None = None, leagues: Mapping[str, _Override] = {}):
        self._defaults = defaults or _Override()
        self._leagues = dict(leagues)

    @property
    def league_ids(self) -> list[str]:
        return sorted(self._leagues)

    def for_league(self, league_id: str) -> LeaguePreferences:
        base = self._defaults
        own = self._leagues.get(league_id, _Override())
        untouchable = list(base.untouchable_players)
        untouchable += [p for p in own.untouchable_players if p not in untouchable]
        return LeaguePreferences(
            risk_tolerance=own.risk_tolerance or base.risk_tolerance or "balanced",
            untouchable_players=tuple(untouchable),
        )


def load_preferences(path: Path) -> Preferences:
    if not path.exists():
        return Preferences()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        parsed = _File.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise PreferencesError(f"{path}: {exc}") from exc
    return Preferences(parsed.defaults, parsed.leagues)
