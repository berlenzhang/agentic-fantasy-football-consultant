"""Pydantic models for the Sleeper API responses ffa uses.

Shapes follow what the live API returns, which is wider and nullier than the
docs suggest: every model ignores unknown fields, and list/dict fields that
Sleeper sends as ``null`` are normalized to empty containers.
"""

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _null_to_list(value: Any) -> Any:
    return [] if value is None else value


def _null_to_dict(value: Any) -> Any:
    return {} if value is None else value


def _null_to_zero(value: Any) -> Any:
    return 0 if value is None else value


# Sleeper reports absent collections as null; callers should never have to check.
StrList = Annotated[list[str], BeforeValidator(_null_to_list)]
FloatList = Annotated[list[float], BeforeValidator(_null_to_list)]
IntMap = Annotated[dict[str, int], BeforeValidator(_null_to_dict)]
FloatMap = Annotated[dict[str, float], BeforeValidator(_null_to_dict)]
Count = Annotated[int, BeforeValidator(_null_to_zero)]
Points = Annotated[float, BeforeValidator(_null_to_zero)]

# Lineup positions that are not starting slots.
NON_STARTER_SLOTS = frozenset({"BN", "IR", "TAXI"})

# Transaction statuses seen in recorded data. `status` stays a plain string
# because Sleeper may emit others, and an unknown one must not break parsing.
TX_COMPLETE = "complete"
TX_FAILED = "failed"


class SleeperModel(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True, coerce_numbers_to_str=True)


class SleeperUser(SleeperModel):
    user_id: str
    username: str | None = None
    display_name: str | None = None
    avatar: str | None = None
    is_bot: bool | None = None


class LeagueSettings(SleeperModel):
    """League-level settings. Unlisted keys are kept in ``model_extra``."""

    model_config = ConfigDict(extra="allow", frozen=True, coerce_numbers_to_str=True)

    num_teams: int | None = None
    type: int | None = None  # 0 redraft, 1 keeper, 2 dynasty
    playoff_teams: int | None = None
    playoff_week_start: int | None = None
    start_week: int | None = None
    leg: int | None = None
    last_scored_leg: int | None = None
    trade_deadline: int | None = None
    waiver_type: int | None = None
    waiver_budget: int | None = None
    waiver_day_of_week: int | None = None
    waiver_clear_days: int | None = None
    daily_waivers: int | None = None
    reserve_slots: int | None = None
    reserve_allow_out: int | None = None
    reserve_allow_doubtful: int | None = None
    reserve_allow_sus: int | None = None
    taxi_slots: int | None = None
    max_keepers: int | None = None
    bench_lock: int | None = None


class League(SleeperModel):
    league_id: str
    name: str
    season: str
    status: str
    sport: str = "nfl"
    season_type: str | None = None
    total_rosters: int | None = None
    previous_league_id: str | None = None
    draft_id: str | None = None
    avatar: str | None = None
    settings: LeagueSettings = Field(default_factory=LeagueSettings)
    scoring_settings: FloatMap = Field(default_factory=dict)
    roster_positions: StrList = Field(default_factory=list)

    @property
    def starter_slots(self) -> list[str]:
        """Starting lineup slots in order, e.g. ``["QB", "RB", "RB", "WR", "FLEX", "DEF"]``."""
        return [slot for slot in self.roster_positions if slot not in NON_STARTER_SLOTS]


class RosterSettings(SleeperModel):
    wins: Count = 0
    losses: Count = 0
    ties: Count = 0
    fpts: Count = 0
    fpts_decimal: Count = 0
    fpts_against: Count = 0
    fpts_against_decimal: Count = 0
    total_moves: Count = 0
    waiver_position: int | None = None
    waiver_budget_used: Count = 0


class Roster(SleeperModel):
    roster_id: int
    league_id: str
    owner_id: str | None = None
    co_owners: StrList = Field(default_factory=list)
    players: StrList = Field(default_factory=list)
    starters: StrList = Field(default_factory=list)
    reserve: StrList = Field(default_factory=list)
    taxi: StrList = Field(default_factory=list)
    settings: RosterSettings = Field(default_factory=RosterSettings)

    def is_owned_by(self, user_id: str) -> bool:
        return self.owner_id == user_id or user_id in self.co_owners

    @property
    def bench(self) -> list[str]:
        """Rostered players who are neither starting, on IR, nor on the taxi squad."""
        away = {*self.starters, *self.reserve, *self.taxi}
        return [pid for pid in self.players if pid not in away]


class LeagueUser(SleeperModel):
    user_id: str
    display_name: str | None = None
    avatar: str | None = None
    is_owner: bool | None = None  # commissioner
    metadata: dict[str, Any] | None = None

    @property
    def team_name(self) -> str | None:
        name = (self.metadata or {}).get("team_name")
        return name if isinstance(name, str) and name else None


class Matchup(SleeperModel):
    roster_id: int
    matchup_id: int | None = None
    points: Points = 0.0
    custom_points: float | None = None
    starters: StrList = Field(default_factory=list)
    players: StrList = Field(default_factory=list)
    starters_points: FloatList = Field(default_factory=list)
    players_points: FloatMap = Field(default_factory=dict)

    @property
    def bench(self) -> list[str]:
        starting = set(self.starters)
        return [pid for pid in self.players if pid not in starting]


class DraftPick(SleeperModel):
    season: str
    round: int
    roster_id: int
    previous_owner_id: int | None = None
    owner_id: int | None = None


class WaiverBudgetMove(SleeperModel):
    sender: int
    receiver: int
    amount: int


class Transaction(SleeperModel):
    transaction_id: str
    type: str  # trade | free_agent | waiver | commissioner
    status: str
    leg: int | None = None
    created: int | None = None
    status_updated: int | None = None
    creator: str | None = None
    roster_ids: Annotated[list[int], BeforeValidator(_null_to_list)] = Field(default_factory=list)
    consenter_ids: Annotated[list[int], BeforeValidator(_null_to_list)] = Field(
        default_factory=list
    )
    adds: IntMap = Field(default_factory=dict)  # player_id -> receiving roster_id
    drops: IntMap = Field(default_factory=dict)  # player_id -> releasing roster_id
    draft_picks: Annotated[list[DraftPick], BeforeValidator(_null_to_list)] = Field(
        default_factory=list
    )
    waiver_budget: Annotated[list[WaiverBudgetMove], BeforeValidator(_null_to_list)] = Field(
        default_factory=list
    )
    settings: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class NflState(SleeperModel):
    season: str
    season_type: str  # pre | regular | post
    week: int
    leg: int | None = None
    display_week: int | None = None
    league_season: str | None = None
    league_create_season: str | None = None
    previous_season: str | None = None
    season_start_date: str | None = None
    season_has_scores: bool | None = None


def _blank_to_none(value: Any) -> Any:
    return None if value == "" else value


class Player(SleeperModel):
    """One entry of ``/players/nfl``. Team defenses use the team code as id."""

    player_id: str
    first_name: str | None = None
    last_name: str | None = None
    full_name: str | None = None
    position: str | None = None
    fantasy_positions: StrList = Field(default_factory=list)
    team: str | None = None
    status: str | None = None
    active: bool | None = None
    injury_status: Annotated[str | None, BeforeValidator(_blank_to_none)] = None
    injury_body_part: Annotated[str | None, BeforeValidator(_blank_to_none)] = None
    injury_notes: Annotated[str | None, BeforeValidator(_blank_to_none)] = None
    depth_chart_position: str | None = None
    depth_chart_order: int | None = None
    number: int | None = None
    age: int | None = None
    years_exp: int | None = None
    search_rank: int | None = None
    gsis_id: str | None = None  # NFL's id; Sleeper fills it in for only ~20% of active players
    news_updated: int | None = None  # epoch milliseconds Sleeper last updated the player's news

    @property
    def display_name(self) -> str:
        if self.full_name:
            return self.full_name
        joined = f"{self.first_name or ''} {self.last_name or ''}".strip()
        return joined or self.player_id


class TrendingPlayer(SleeperModel):
    player_id: str
    count: int
