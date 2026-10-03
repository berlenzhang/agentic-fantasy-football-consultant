"""Waiver options, generated and valued entirely in code (CLAUDE.md rule 1).

**Candidates** are free agents in this league (on an NFL team, on nobody's roster) surfaced by
any of four reasons, each carrying its source (rule 4):

* ``ros_value`` — the best at each position by rest-of-season projected points (an imported
  consensus ROS CSV; rule 2: never our own projection);
* ``trending`` — Sleeper's most-added players of the last day;
* ``injury_opening`` — a teammate at the same position of a starter (Sleeper depth chart #1)
  who is now listed Out/IR/PUP/Sus;
* ``usage_up`` — opportunities (targets + carries, from nflverse actuals) up over the last two
  games versus the weeks before. A stated heuristic for "role change", not a projection.

**Value** is always measured against my roster as it stands:

* ``season_gain`` — projected points added to my *starting lineup* over the rest of the regular
  season: for every remaining week, the best legal lineup's points with the swap minus without,
  where a player's week is his ROS points spread evenly over his team's remaining games and zero
  on a bye (from the schedule). Adding a player who wouldn't start gains nothing.
* ``win_before``/``win_after`` — this week's win probability, the best lineup by projection
  against the Matchup Scout's predicted opponent, on common random numbers (``sim/scout.py``).

Each add is paired with the drops that cost the least: the players whose removal loses the
fewest season points (or an open roster spot). **Streaming** options (QB, DEF, K) compare this
week's best free agent with my own at the position. DEF and K points are the projection
source's own totals, not re-scored for the league: ``sim/scoring.py`` covers skill positions
only.

**FAAB.** Sleeper's ``waiver_type`` 2 is FAAB (the demo league has it with a $100
``waiver_budget`` and a per-roster ``waiver_budget_used``); anything else is treated as waiver
priority. Bid *tiers* are dollar ranges computed here from the league budget and what I have
left; the Waiver agent only ever picks a tier.
"""

import statistics
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import ProjectedStatLine
from ffa.data.schedule import Game
from ffa.preferences import RiskTolerance
from ffa.sim.distributions import PlayerOutcome, sample_columns, sample_totals
from ffa.sim.lineup import RosterCandidate, optimize_lineup
from ffa.sim.scoring import score
from ffa.sim.scout import MODELED_POSITIONS, UNAVAILABLE_STATUSES
from ffa.sleeper.models import League, Player, Roster, TrendingPlayer

SLEEPER_PLAYERS_URL = "https://api.sleeper.app/v1/players/nfl"
TRENDING_URL = "https://api.sleeper.app/v1/players/nfl/trending/add"
USAGE_SOURCE = "https://github.com/nflverse/nflverse-data/releases/tag/player_stats"

WAIVER_POSITIONS = MODELED_POSITIONS | {"DEF", "K"}
STREAM_POSITIONS = ("QB", "DEF", "K")
FAAB_WAIVER_TYPE = 2

ReasonKind = Literal["ros_value", "trending", "injury_opening", "usage_up", "this_week"]
TierName = Literal["pass", "minimum", "low", "medium", "high", "aggressive", "claim", "wait"]

# Fractions of the league's whole FAAB budget per tier: a stated starting point, not tuned.
_FAAB_TIERS: tuple[tuple[TierName, float, float], ...] = (
    ("minimum", 0.0, 0.01),
    ("low", 0.01, 0.05),
    ("medium", 0.05, 0.12),
    ("high", 0.12, 0.25),
    ("aggressive", 0.25, 0.50),
)
# Usage heuristic: at least this many more opportunities a game, and this much relative growth.
USAGE_MIN_GAIN = 4.0
USAGE_MIN_RATIO = 1.25
USAGE_RECENT_WEEKS = 2


# -- waiver state and bids ----------------------------------------------------------------------


@dataclass(frozen=True)
class WaiverState:
    kind: Literal["faab", "priority"]
    budget: int | None  # the league's FAAB budget
    remaining: int | None  # mine: budget minus waiver_budget_used
    priority: int | None  # my waiver position (1 claims first)
    teams: int | None
    run_time: str | None  # WAIVER_RUN_TIME, as the Sleeper app shows it
    sleeper_day: int | None  # the API's undocumented waiver_day_of_week, shown alongside

    def describe(self) -> str:
        if self.kind == "faab":
            money = f"FAAB: ${self.remaining} of ${self.budget} left"
        else:
            of = f" of {self.teams}" if self.teams else ""
            money = f"Waiver priority: #{self.priority}{of}" if self.priority else "Waiver priority"
        day = (
            f"; Sleeper's waiver_day_of_week is {self.sleeper_day}"
            if self.sleeper_day is not None
            else ""
        )
        when = self.run_time or "not set (WAIVER_RUN_TIME)"
        return f"{money}. Waivers run: {when}{day}."


def waiver_state(league: League, roster: Roster, run_time: str | None) -> WaiverState:
    settings = league.settings
    faab = settings.waiver_type == FAAB_WAIVER_TYPE and settings.waiver_budget is not None
    budget = settings.waiver_budget if faab else None
    return WaiverState(
        kind="faab" if faab else "priority",
        budget=budget,
        remaining=max(0, budget - roster.settings.waiver_budget_used)
        if budget is not None
        else None,
        priority=roster.settings.waiver_position,
        teams=settings.num_teams or league.total_rosters,
        run_time=run_time,
        sleeper_day=settings.waiver_day_of_week,
    )


@dataclass(frozen=True)
class BidTier:
    name: TierName
    low: int | None = None  # dollars, FAAB only
    high: int | None = None

    @property
    def label(self) -> str:
        if self.name == "pass":
            return "pass (don't claim)"
        if self.name == "claim":
            return "claim with waiver priority"
        if self.name == "wait":
            return "wait: add him in free agency after waivers clear"
        if self.low == self.high:
            return f"{self.name}: ${self.low}"
        return f"{self.name}: ${self.low}-${self.high}"


def bid_tiers(state: WaiverState, *, risk: RiskTolerance = "balanced") -> tuple[BidTier, ...]:
    """The bids the Waiver agent may choose from. FAAB tiers are fractions of the league
    budget, capped at what I have left; a tier I can't afford at all isn't offered, and a
    conservative manager isn't offered the top one (``ffa.preferences``)."""
    if state.kind == "priority":
        return (BidTier("pass"), BidTier("claim"), BidTier("wait"))
    assert state.budget is not None and state.remaining is not None
    tiers = [BidTier("pass")]
    for name, low_frac, high_frac in _FAAB_TIERS:
        if risk == "conservative" and name == _FAAB_TIERS[-1][0]:
            continue
        low = round(state.budget * low_frac)
        high = max(low, round(state.budget * high_frac))
        if low > state.remaining:
            continue
        tiers.append(BidTier(name, low, min(high, state.remaining)))
    return tuple(tiers)


# -- points -------------------------------------------------------------------------------------


def fantasy_points(
    projections: Iterable[ProjectedStatLine],
    scoring_settings: Mapping[str, float],
    players: Mapping[str, Player],
) -> dict[str, float]:
    """Skill players scored with the league's rules; DEF and K at the source's own ``proj_pts``
    (skipped when the source gave none). Two projections for one player is an error."""
    points: dict[str, float] = {}
    for projection in projections:
        pid = projection.player_id
        if pid in points:
            raise ValueError(f"two projections for player {pid}; import one source")
        player = players.get(pid)
        position = player.position if player else None
        if position in MODELED_POSITIONS:
            stats = projection.stats.model_dump()
            points[pid] = score(stats, scoring_settings, position=position).total
        elif projection.projected_points is not None:
            points[pid] = projection.projected_points
    return points


# -- candidates ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reason:
    kind: ReasonKind
    detail: str
    source: str  # a URL, or a plain label for a file you imported


def free_agents(players: Mapping[str, Player], rosters: Iterable[Roster]) -> set[str]:
    rostered = {p for r in rosters for p in (*r.players, *r.reserve, *r.taxi)}
    return {
        pid
        for pid, p in players.items()
        if p.team is not None and p.position in WAIVER_POSITIONS and pid not in rostered
    }


def ros_leaders(
    free: Collection[str],
    ros_points: Mapping[str, float],
    players: Mapping[str, Player],
    *,
    per_position: int = 4,
    source: str = "rest-of-season projections",
) -> dict[str, Reason]:
    by_position: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for pid in free:
        if pid in ros_points and ros_points[pid] > 0:
            by_position[players[pid].position or "?"].append((ros_points[pid], pid))
    found: dict[str, Reason] = {}
    for position, entries in by_position.items():
        for rank, (value, pid) in enumerate(sorted(entries, reverse=True)[:per_position], 1):
            found[pid] = Reason(
                "ros_value",
                f"#{rank} free-agent {position} by rest-of-season projection ({value:.1f} points)",
                source,
            )
    return found


def trending_adds(
    free: Collection[str], trending: Sequence[TrendingPlayer], *, limit: int = 8
) -> dict[str, Reason]:
    found: dict[str, Reason] = {}
    for entry in trending:
        if entry.player_id in free and len(found) < limit:
            found[entry.player_id] = Reason(
                "trending",
                f"added in {entry.count:,} Sleeper leagues in the last 24 hours",
                TRENDING_URL,
            )
    return found


def injury_openings(
    free: Collection[str], players: Mapping[str, Player], *, per_injury: int = 2
) -> dict[str, Reason]:
    """Free-agent teammates at the same position of an injured depth-chart starter, nearest
    on the depth chart first."""
    found: dict[str, Reason] = {}
    for injured in players.values():
        if (
            injured.injury_status not in UNAVAILABLE_STATUSES
            or injured.team is None
            or injured.position not in MODELED_POSITIONS
            or injured.depth_chart_order != 1
        ):
            continue
        mates = sorted(
            (
                p
                for pid, p in players.items()
                if pid in free and p.team == injured.team and p.position == injured.position
            ),
            key=lambda p: (p.depth_chart_order or 99, p.player_id),
        )
        for mate in mates[:per_injury]:
            depth = f", depth chart #{mate.depth_chart_order}" if mate.depth_chart_order else ""
            found.setdefault(
                mate.player_id,
                Reason(
                    "injury_opening",
                    f"{injured.display_name} ({injured.team} {injured.position} starter) is "
                    f"listed {injured.injury_status}; same team and position{depth}",
                    SLEEPER_PLAYERS_URL,
                ),
            )
    return found


@dataclass(frozen=True)
class UsageChange:
    recent: float  # opportunities a game over the last USAGE_RECENT_WEEKS games
    before: float  # over the games before that


def usage_changes(weekly: Sequence[WeeklyActual]) -> dict[str, UsageChange]:
    """Targets plus carries per game, recent versus earlier, for every player with at least one
    game on each side."""
    by_player: dict[str, list[WeeklyActual]] = defaultdict(list)
    for row in weekly:
        by_player[row.player_id].append(row)
    changes: dict[str, UsageChange] = {}
    for pid, rows in by_player.items():
        rows.sort(key=lambda r: r.week)
        if len(rows) <= USAGE_RECENT_WEEKS:
            continue
        opportunities = [r.stats.rec_tgt + r.stats.rush_att for r in rows]
        changes[pid] = UsageChange(
            recent=statistics.fmean(opportunities[-USAGE_RECENT_WEEKS:]),
            before=statistics.fmean(opportunities[:-USAGE_RECENT_WEEKS]),
        )
    return changes


def usage_risers(free: Collection[str], changes: Mapping[str, UsageChange]) -> dict[str, Reason]:
    found: dict[str, Reason] = {}
    for pid, change in changes.items():
        if pid not in free:
            continue
        if change.recent - change.before >= USAGE_MIN_GAIN and change.recent >= (
            change.before * USAGE_MIN_RATIO
        ):
            found[pid] = Reason(
                "usage_up",
                f"targets + carries up to {change.recent:.1f} a game over his last "
                f"{USAGE_RECENT_WEEKS} games, from {change.before:.1f} before",
                USAGE_SOURCE,
            )
    return found


def merge_reasons(*sources: Mapping[str, Reason]) -> dict[str, tuple[Reason, ...]]:
    pool: dict[str, list[Reason]] = defaultdict(list)
    for source in sources:
        for pid, reason in source.items():
            pool[pid].append(reason)
    return {pid: tuple(reasons) for pid, reasons in pool.items()}


# -- valuation: the rest of the season -----------------------------------------------------------


@dataclass(frozen=True)
class SeasonModel:
    """Each player's rest-of-season points spread over his team's remaining games."""

    slots: tuple[str, ...]
    weeks: tuple[int, ...]
    rate: Mapping[str, float]  # points a game
    plays: Mapping[str, frozenset[int]]
    positions: Mapping[str, str]

    def points(self, roster: Collection[str]) -> float:
        """The best legal lineup's projected points, summed over every remaining week."""
        members = [p for p in roster if p in self.positions]
        total = 0.0
        for week in self.weeks:
            candidates = [
                RosterCandidate(
                    p,
                    self.positions[p],
                    self.rate.get(p, 0.0) if week in self.plays.get(p, frozenset()) else 0.0,
                )
                for p in members
            ]
            total += optimize_lineup(candidates, self.slots, objective="ev").expected_points
        return total


def season_model(
    ros_points: Mapping[str, float],
    players: Mapping[str, Player],
    games: Sequence[Game],
    *,
    from_week: int,
    slots: Sequence[str],
) -> SeasonModel:
    weeks = sorted({g.week for g in games if g.game_type == "REG" and g.week >= from_week})
    by_team: dict[str, set[int]] = defaultdict(set)
    for game in games:
        if game.week in weeks:
            for team in game.teams:
                by_team[team].add(game.week)
    plays: dict[str, frozenset[int]] = {}
    rate: dict[str, float] = {}
    positions: dict[str, str] = {}
    for pid, player in players.items():
        if player.team is None or player.position not in WAIVER_POSITIONS:
            continue
        positions[pid] = player.position
        plays[pid] = frozenset(by_team.get(player.team, set()))
        if pid in ros_points and plays[pid]:
            rate[pid] = ros_points[pid] / len(plays[pid])
    return SeasonModel(tuple(slots), tuple(weeks), rate, plays, positions)


# -- valuation: this week -------------------------------------------------------------------------


@dataclass(frozen=True)
class WeekModel:
    """This week's projections, simulated once for every player an option could start, against
    one sampled set of opponent totals (common random numbers)."""

    slots: tuple[str, ...]
    points: Mapping[str, float]
    positions: Mapping[str, str]
    unavailable: frozenset[str]
    columns: np.ndarray
    column_of: Mapping[str, int]
    opponent_totals: np.ndarray

    def lineup_points(self, roster: Collection[str]) -> tuple[list[str], float]:
        candidates = [
            RosterCandidate(
                p, self.positions[p], self.points.get(p, 0.0), available=p not in self.unavailable
            )
            for p in roster
            if p in self.positions
        ]
        lineup = optimize_lineup(candidates, self.slots, objective="ev")
        starters = [a.player_id for a in lineup.assignments if a.player_id is not None]
        return starters, lineup.expected_points

    def win_probability(self, roster: Collection[str]) -> float:
        starters, _ = self.lineup_points(roster)
        idx = [self.column_of[p] for p in starters if p in self.column_of]
        totals = self.columns[:, idx].sum(axis=1)
        return float(np.count_nonzero(totals > self.opponent_totals)) / len(totals)


def week_model(
    pool: Collection[str],
    *,
    players: Mapping[str, Player],
    points: Mapping[str, float],
    residuals: Mapping[str, Sequence[float]],
    unavailable: Collection[str],
    opponent: Sequence[str],
    slots: Sequence[str],
    n: int = 10_000,
    rng: np.random.Generator | None = None,
) -> WeekModel:
    rng = rng if rng is not None else np.random.default_rng()
    ids = sorted(p for p in pool if p in players)
    positions = {p: players[p].position or "?" for p in ids}

    def outcome(pid: str) -> PlayerOutcome:
        if pid in unavailable:
            return PlayerOutcome(pid, 0.0)
        return PlayerOutcome(pid, points.get(pid, 0.0), tuple(residuals.get(pid, ())))

    columns = sample_columns([outcome(p) for p in ids], n, rng)
    opponent_totals = sample_totals([outcome(p) for p in opponent], n, rng)
    return WeekModel(
        tuple(slots),
        points,
        positions,
        frozenset(unavailable),
        columns,
        {p: i for i, p in enumerate(ids)},
        opponent_totals,
    )


# -- options ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimOption:
    option_id: int
    kind: Literal["claim", "stream"]
    add: str
    drop: str | None  # None: an open roster spot
    reasons: tuple[Reason, ...]
    season_gain: float | None  # projected starting-lineup points over the rest of the season
    week_gain: float | None  # this week's best-lineup projected points
    win_before: float | None
    win_after: float | None


def drop_costs(
    roster: Collection[str], season: SeasonModel | None, week: WeekModel | None
) -> dict[str, float]:
    """What losing each player costs: season points if known, else this week's points."""
    if season is not None:
        base = season.points(roster)
        return {p: base - season.points([q for q in roster if q != p]) for p in roster}
    assert week is not None
    base = week.lineup_points(roster)[1]
    return {p: base - week.lineup_points([q for q in roster if q != p])[1] for p in roster}


def build_options(
    pool: Mapping[str, tuple[Reason, ...]],
    roster: Collection[str],
    *,
    players: Mapping[str, Player],
    season: SeasonModel | None,
    week: WeekModel | None,
    open_spots: int,
    droppable: Collection[str],
    streamers: Collection[str] = (),
    week_source: str = "weekly projections",
    drop_pool_size: int = 4,
    drops_per_add: int = 2,
    max_claims: int = 12,
) -> list[ClaimOption]:
    """Every candidate paired with its cheapest drops and valued, best season gain first; then
    one streaming option per QB/DEF/K when this week's best free agent in ``streamers`` beats
    my own. Options that gain nothing are left out: rule 3 — no reason to change, no option."""
    if season is None and week is None:
        return []
    roster = list(roster)
    costs = drop_costs(roster, season, week)
    cheapest = sorted((p for p in roster if p in droppable), key=lambda p: (costs[p], p))
    drop_pool = cheapest[:drop_pool_size]
    base_season = season.points(roster) if season is not None else None
    base_week = week.lineup_points(roster)[1] if week is not None else None
    base_win = week.win_probability(roster) if week is not None else None

    def value(add: str, drop: str | None) -> tuple[float | None, float | None, float | None]:
        after = [p for p in roster if p != drop] + [add]
        season_gain = (
            season.points(after) - base_season if season and base_season is not None else None
        )
        week_gain = (
            week.lineup_points(after)[1] - base_week if week and base_week is not None else None
        )
        win_after = week.win_probability(after) if week is not None else None
        return season_gain, week_gain, win_after

    claims: list[ClaimOption] = []
    for add, reasons in sorted(pool.items()):
        if add in roster:
            continue
        drops: list[str | None] = [None] if open_spots > 0 else list(drop_pool)
        scored = []
        for drop in drops:
            season_gain, week_gain, win_after = value(add, drop)
            key = season_gain if season_gain is not None else (week_gain or 0.0)
            if key > 0:
                scored.append((key, drop, season_gain, week_gain, win_after))
        scored.sort(key=lambda s: (-s[0], s[1] or ""))
        for _key, drop, season_gain, week_gain, win_after in scored[:drops_per_add]:
            claims.append(
                ClaimOption(
                    0, "claim", add, drop, reasons, season_gain, week_gain, base_win, win_after
                )
            )
    claims.sort(
        key=lambda o: (-(o.season_gain if o.season_gain is not None else o.week_gain or 0.0), o.add)
    )
    claims = claims[:max_claims]

    streams: list[ClaimOption] = []
    if week is not None and base_week is not None:
        free = [p for p in streamers if p not in roster and p in week.positions]
        for position in STREAM_POSITIONS:
            mine = [p for p in roster if week.positions.get(p) == position]
            best = max(
                (p for p in free if week.positions[p] == position and p not in week.unavailable),
                key=lambda p: (week.points.get(p, 0.0), p),
                default=None,
            )
            if best is None or week.points.get(best, 0.0) <= 0:
                continue
            drop = (
                None
                if open_spots > 0
                else min(mine, key=lambda p: (week.points.get(p, 0.0), p), default=None)
            )
            if drop is None and open_spots <= 0:
                continue
            _season_gain, week_gain, win_after = value(best, drop)
            if week_gain is None or week_gain <= 0:
                continue
            source_note = " (the source's own points)" if position in ("DEF", "K") else ""
            reason = Reason(
                "this_week",
                f"best free-agent {position} this week: {week.points[best]:.1f} projected"
                f"{source_note}",
                week_source,
            )
            streams.append(
                ClaimOption(
                    0, "stream", best, drop, (reason,), None, week_gain, base_win, win_after
                )
            )

    return [replace(o, option_id=i) for i, o in enumerate([*claims, *streams])]
