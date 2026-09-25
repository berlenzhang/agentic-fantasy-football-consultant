"""The Roster Auditor's deterministic checks: where my roster is weak, and the moves that exist.

All code (CLAUDE.md rule 1). Each check returns :class:`Finding`\\ s with the facts behind them and
the legal fixes, valued; the agent (``agents/auditor_agent.py``) only orders them, picks a fix,
and writes the sentence. Values are rest-of-season projected lineup points from an imported ROS
CSV spread over each team's remaining games (the waiver season model; rule 2: never our own
projection). The checks and their stated heuristics:

* ``thin`` — fewer players above replacement at a position than it starts, plus one backup.
  **Replacement level** is the best free agent's ROS rate at that position in this league.
* ``below_replacement`` — a full-strength starter projecting below that best free agent.
* ``injury_risk`` — a starter who missed at least :data:`INJURY_MIN_MISSED` games (and
  :data:`INJURY_MIN_SHARE` of the window) over last season and this one so far, with no backup
  above replacement. Missed games = team games minus games with an nflverse stat line: that counts
  injuries (IR included) but also inactives and benchings, and is labeled as such.
* ``usage_down`` — a starter whose targets + carries fell over his last two games (the mirror of
  the waiver usage rule).
* ``no_handcuff`` — a starting RB who is his team's depth-chart #1, whose #2 (Sleeper's depth
  chart) isn't on my roster.
* ``tough_schedule`` — a starter whose remaining opponents rank, on average, in the toughest
  quarter by fantasy points allowed to his position this season (this league's scoring, from
  nflverse actuals), once there are :data:`SOS_MIN_WEEKS` weeks of data. Descriptive, not a
  projection: it never changes a player's value here.
* ``bye_week`` — a problem week from the bye grid (``sim/byes.py``), folded in whole.

Fixes: ``waiver_add`` (the free agent at the position who adds the most season points, with the
drop that costs least), ``trade_target`` (the rival-rostered player who would, with his owner's
trading history), a named handcuff, or ``monitor``.
"""

import statistics
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.schedule import Game
from ffa.sim.byes import LONG_TERM, ByeGrid
from ffa.sim.lineup import RosterCandidate, optimize_lineup
from ffa.sim.scoring import score
from ffa.sim.scout import MODELED_POSITIONS
from ffa.sim.waivers import USAGE_RECENT_WEEKS, SeasonModel, UsageChange
from ffa.sleeper.models import Player, Roster

FindingKind = Literal[
    "thin",
    "below_replacement",
    "injury_risk",
    "usage_down",
    "no_handcuff",
    "tough_schedule",
    "bye_week",
]
FixKind = Literal["waiver_add", "trade_target", "monitor"]

INJURY_MIN_MISSED = 6
INJURY_MIN_SHARE = 0.3
REGULAR_SEASON_GAMES = 17  # every team's regular season since 2021
USAGE_MIN_DROP = 4.0
USAGE_MAX_RATIO = 0.75
SOS_MIN_WEEKS = 3
SOS_TOUGH_RANK = 24  # of 32: the toughest quarter (1 = allows the most)

SLEEPER_PLAYERS = "https://api.sleeper.app/v1/players/nfl"
USAGE_SOURCE = "https://github.com/nflverse/nflverse-data/releases/tag/stats_player"


@dataclass(frozen=True)
class Fix:
    fix_id: int
    kind: FixKind
    detail: str
    add: str | None = None
    drop: str | None = None
    owner: str | None = None  # team name, for a trade target
    season_gain: float | None = None


@dataclass(frozen=True)
class Finding:
    finding_id: int
    kind: FindingKind
    position: str
    headline: str  # code's one-line statement of the weakness
    facts: tuple[str, ...]
    players: tuple[str, ...]  # my players it's about
    fixes: tuple[Fix, ...]
    sources: tuple[str, ...]
    impact: float = 0.0  # season points the best fix recovers; the fallback's sort key


@dataclass
class AuditContext:
    """Everything the checks read, for one league."""

    roster: Sequence[str]  # my active players
    rosters: Sequence[Roster]  # everyone's
    my_roster_id: int
    players: Mapping[str, Player]
    slots: Sequence[str]
    season: SeasonModel  # ROS rates, byes
    free_agents: Collection[str]
    team_names: Mapping[int, str]  # roster id -> team name
    tendencies: Mapping[int, Mapping[str, Any]] = field(default_factory=dict)
    ros_source: str = "rest-of-season projections"

    def name(self, pid: str) -> str:
        player = self.players.get(pid)
        if player is None:
            return pid
        return f"{player.display_name} ({player.position or '?'}, {player.team or 'FA'})"

    def rate(self, pid: str) -> float:
        return self.season.rate.get(pid, 0.0)

    def position(self, pid: str) -> str:
        player = self.players.get(pid)
        return (player.position or "?") if player else "?"


# -- shared pieces ---------------------------------------------------------------------------------


def typical_starters(ctx: AuditContext) -> list[str]:
    """Who starts in a normal week at full strength (by ROS rate, byes ignored)."""
    candidates = [
        RosterCandidate(p, ctx.position(p), ctx.rate(p))
        for p in ctx.roster
        if ctx.position(p) != "?"
    ]
    lineup = optimize_lineup(candidates, ctx.slots, objective="ev")
    return [a.player_id for a in lineup.assignments if a.player_id is not None]


def replacement(ctx: AuditContext, position: str) -> tuple[str | None, float]:
    """The best free agent at ``position`` by ROS rate, and that rate (0 when there's none)."""
    best = max(
        (p for p in ctx.free_agents if ctx.position(p) == position),
        key=lambda p: (ctx.rate(p), p),
        default=None,
    )
    return best, ctx.rate(best) if best else 0.0


class Fixer:
    """Builds and values the fixes for a finding, caching season-point evaluations."""

    def __init__(self, ctx: AuditContext) -> None:
        self.ctx = ctx
        self.base = ctx.season.points(ctx.roster)
        costs = {
            p: self.base - ctx.season.points([q for q in ctx.roster if q != p]) for p in ctx.roster
        }
        self.cheapest = sorted(ctx.roster, key=lambda p: (costs[p], p))
        self._gain: dict[tuple[str, str | None], float] = {}

    def gain(self, add: str, drop: str | None) -> float:
        key = (add, drop)
        if key not in self._gain:
            after = [p for p in self.ctx.roster if p != drop] + [add]
            self._gain[key] = self.ctx.season.points(after) - self.base
        return self._gain[key]

    def best_drop(self, add: str, protect: Collection[str] = ()) -> str | None:
        options = [p for p in self.cheapest[:4] if p not in protect]
        return max(options, key=lambda d: (self.gain(add, d), d), default=None)

    def fixes(
        self,
        position: str,
        *,
        protect: Collection[str] = (),
        named: str | None = None,
    ) -> list[Fix]:
        """``waiver_add`` and ``trade_target`` for ``position`` (or for the ``named`` player,
        wherever he is), then ``monitor``. A move that adds no season points isn't offered,
        except a named handcuff, whose value is insurance the season model can't see."""
        ctx = self.ctx
        owner_of = {p: r.roster_id for r in ctx.rosters for p in r.players}
        fixes: list[Fix] = []

        def add_fix(kind: FixKind, pid: str, *, always: bool = False) -> None:
            drop = self.best_drop(pid, protect)
            gain = self.gain(pid, drop)
            if gain <= 0 and not always:
                return
            drop_text = f", dropping {ctx.name(drop)}" if drop else ""
            gain_text = f" ({gain:+.1f} projected lineup points rest of season)"
            if kind == "waiver_add":
                detail = f"add {ctx.name(pid)} from free agency{drop_text}{gain_text}"
                owner = None
            else:
                rid = owner_of[pid]
                owner = ctx.team_names.get(rid, f"Team {rid}")
                habit = _habits(ctx.tendencies.get(rid, {}))
                detail = (
                    f"trade for {ctx.name(pid)} from {owner}{habit} "
                    f"({gain:+.1f} projected lineup points rest of season, before what you'd "
                    "send back)"
                )
            fixes.append(
                Fix(
                    len(fixes),
                    kind,
                    detail,
                    pid,
                    drop if kind == "waiver_add" else None,
                    owner,
                    round(gain, 1),
                )
            )

        if named is not None:
            if named in ctx.free_agents:
                add_fix("waiver_add", named, always=True)
            elif owner_of.get(named) not in (None, ctx.my_roster_id):
                add_fix("trade_target", named, always=True)
        else:
            free = _top([p for p in ctx.free_agents if ctx.position(p) == position], ctx.rate)
            best_free = max(
                free, key=lambda p: (self.gain(p, self.best_drop(p, protect)), p), default=None
            )
            if best_free is not None:
                add_fix("waiver_add", best_free)
            rivals = _top(
                [
                    p
                    for r in ctx.rosters
                    if r.roster_id != ctx.my_roster_id
                    for p in r.players
                    if ctx.position(p) == position
                ],
                ctx.rate,
            )
            best_rival = max(
                rivals, key=lambda p: (self.gain(p, self.best_drop(p, protect)), p), default=None
            )
            if best_rival is not None:
                add_fix("trade_target", best_rival)
        fixes.append(Fix(len(fixes), "monitor", "no move now: keep an eye on it"))
        return fixes


CANDIDATES_PER_POSITION = 10  # nobody below the top 10 by projection can gain more


def _top(ids: Sequence[str], rate: Callable[[str], float]) -> list[str]:
    return sorted(ids, key=lambda p: (-rate(p), p))[:CANDIDATES_PER_POSITION]


def _habits(metrics: Mapping[str, Any]) -> str:
    if not metrics:
        return ""
    trades = metrics.get("trades", 0)
    activity = metrics.get("activity")
    parts = [f"{trades} trade{'s' if trades != 1 else ''} this season"]
    if activity:
        parts.append(f"{activity} activity")
    return f" ({', '.join(parts)})"


# -- the checks ----------------------------------------------------------------------------------


def thin_positions(ctx: AuditContext, fixer: Fixer, starters: Sequence[str]) -> list[Finding]:
    findings = []
    strict: dict[str, int] = defaultdict(int)
    for slot in ctx.slots:
        if slot in MODELED_POSITIONS:
            strict[slot] += 1
    for position, count in sorted(strict.items()):
        best_free, level = replacement(ctx, position)
        mine = sorted(
            (p for p in ctx.roster if ctx.position(p) == position), key=ctx.rate, reverse=True
        )
        above = [p for p in mine if ctx.rate(p) > level]
        facts = [
            f"Starting slots at {position}: {count}; players above replacement: {len(above)}",
            f"Replacement level: {ctx.name(best_free)} at {level:.1f} a game"
            if best_free
            else "Replacement level: no free agent with a projection",
            "Your "
            + position
            + "s: "
            + (", ".join(f"{ctx.name(p)} {ctx.rate(p):.1f}" for p in mine) or "none"),
        ]
        if len(above) < count + 1:
            findings.append(
                _finding(
                    "thin",
                    position,
                    f"Thin at {position}: {len(above)} above replacement for {count} starting "
                    f"slot{'s' if count > 1 else ''} plus a backup",
                    facts,
                    tuple(mine),
                    fixer.fixes(position, protect=starters),
                    (ctx.ros_source,),
                )
            )
        for p in mine:
            if p in starters and ctx.rate(p) < level:
                findings.append(
                    _finding(
                        "below_replacement",
                        position,
                        f"{ctx.name(p)} projects below a free agent",
                        (f"{ctx.name(p)}: {ctx.rate(p):.1f} a game", facts[1]),
                        (p,),
                        fixer.fixes(position),
                        (ctx.ros_source,),
                    )
                )
    return findings


def games_missed(
    pid: str,
    player: Player,
    actuals: Sequence[WeeklyActual],
    previous: Sequence[WeeklyActual],
    games: Sequence[Game],
    current_week: int,
) -> tuple[int, int]:
    """``(missed, window)`` over last season (when he has an NFL season behind him) and this
    season's games so far for his current team."""
    this_season = sum(
        1
        for g in games
        if g.game_type == "REG" and g.week < current_week and player.team in g.teams
    )
    played_now = len({a.week for a in actuals if a.player_id == pid})
    window = this_season
    missed = max(0, this_season - played_now)
    if (player.years_exp or 0) >= 1:
        played_before = len({a.week for a in previous if a.player_id == pid})
        window += REGULAR_SEASON_GAMES
        missed += max(0, REGULAR_SEASON_GAMES - played_before)
    return missed, window


def injury_risks(
    ctx: AuditContext,
    fixer: Fixer,
    starters: Sequence[str],
    actuals: Sequence[WeeklyActual],
    previous: Sequence[WeeklyActual],
    games: Sequence[Game],
    current_week: int,
) -> list[Finding]:
    findings = []
    for p in starters:
        player = ctx.players.get(p)
        position = ctx.position(p)
        if player is None or player.team is None or position not in MODELED_POSITIONS:
            continue
        missed, window = games_missed(p, player, actuals, previous, games, current_week)
        hurt_now = player.injury_status in LONG_TERM
        if not hurt_now and (missed < INJURY_MIN_MISSED or missed < INJURY_MIN_SHARE * window):
            continue
        _, level = replacement(ctx, position)
        backups = [
            q
            for q in ctx.roster
            if q not in starters and ctx.position(q) == position and ctx.rate(q) > level
        ]
        if backups:
            continue
        facts = [
            f"{ctx.name(p)}: no stat line in {missed} of his last {window} team games "
            "(injury, inactive, or benched)",
            f"No {position} backup projects above the best free agent ({level:.1f} a game)",
        ]
        if player.injury_status:
            facts.append(f"Currently listed {player.injury_status} on Sleeper")
        findings.append(
            _finding(
                "injury_risk",
                position,
                f"{ctx.name(p)} has missed time and has no real backup",
                facts,
                (p,),
                fixer.fixes(position, protect=starters),
                (USAGE_SOURCE, SLEEPER_PLAYERS, ctx.ros_source),
            )
        )
    return findings


def usage_declines(
    ctx: AuditContext, fixer: Fixer, starters: Sequence[str], changes: Mapping[str, UsageChange]
) -> list[Finding]:
    findings = []
    for p in starters:
        change = changes.get(p)
        if change is None:
            continue
        if (
            change.before - change.recent < USAGE_MIN_DROP
            or change.recent > change.before * USAGE_MAX_RATIO
        ):
            continue
        position = ctx.position(p)
        findings.append(
            _finding(
                "usage_down",
                position,
                f"{ctx.name(p)}'s role is shrinking",
                (
                    f"Targets + carries: {change.recent:.1f} a game over his last "
                    f"{USAGE_RECENT_WEEKS} games, down from {change.before:.1f}",
                ),
                (p,),
                fixer.fixes(position, protect=[q for q in starters if q != p]),
                (USAGE_SOURCE,),
            )
        )
    return findings


def missing_handcuffs(ctx: AuditContext, fixer: Fixer, starters: Sequence[str]) -> list[Finding]:
    findings = []
    for p in starters:
        player = ctx.players.get(p)
        if player is None or player.position != "RB" or player.depth_chart_order != 1:
            continue
        backup = next(
            (
                q
                for q, other in ctx.players.items()
                if other.team == player.team
                and other.position == "RB"
                and other.depth_chart_order == 2
            ),
            None,
        )
        if backup is None or backup in ctx.roster:
            continue
        owner = next((r.roster_id for r in ctx.rosters if backup in r.players), None)
        where = (
            "a free agent"
            if backup in ctx.free_agents
            else (
                f"on {ctx.team_names.get(owner, 'another team')}" if owner else "not in this league"
            )
        )
        fixes = fixer.fixes("RB", protect=starters, named=backup)
        findings.append(
            _finding(
                "no_handcuff",
                "RB",
                f"No handcuff for {ctx.name(p)}",
                (f"His backup on Sleeper's depth chart is {ctx.name(backup)}, {where}",),
                (p,),
                tuple(fixes),
                (SLEEPER_PLAYERS,),
            )
        )
    return findings


def points_allowed_ranks(
    actuals: Sequence[WeeklyActual], scoring: Mapping[str, float]
) -> tuple[dict[tuple[str, str], int], int]:
    """``(rank, weeks)``: each (defense, position) ranked 1..N by fantasy points allowed a game
    (1 = allows the most = easiest), and how many weeks of data that rests on."""
    total: dict[tuple[str, str], float] = defaultdict(float)
    weeks: dict[str, set[int]] = defaultdict(set)
    for a in actuals:
        if a.opponent is None or a.position not in MODELED_POSITIONS:
            continue
        total[(a.opponent, a.position)] += score(
            a.stats.model_dump(), scoring, position=a.position
        ).total
        weeks[a.opponent].add(a.week)
    ranks: dict[tuple[str, str], int] = {}
    for position in MODELED_POSITIONS:
        per_game = {
            d: total[(d, pos)] / len(weeks[d]) for (d, pos) in total if pos == position and weeks[d]
        }
        for rank, d in enumerate(sorted(per_game, key=lambda d: (-per_game[d], d)), start=1):
            ranks[(d, position)] = rank
    all_weeks = {w for ws in weeks.values() for w in ws}
    return ranks, len(all_weeks)


def tough_schedules(
    ctx: AuditContext,
    fixer: Fixer,
    starters: Sequence[str],
    actuals: Sequence[WeeklyActual],
    games: Sequence[Game],
    current_week: int,
    scoring: Mapping[str, float],
) -> list[Finding]:
    ranks, weeks = points_allowed_ranks(actuals, scoring)
    if weeks < SOS_MIN_WEEKS:
        return []
    findings = []
    for p in starters:
        player = ctx.players.get(p)
        position = ctx.position(p)
        if player is None or player.team is None or position not in MODELED_POSITIONS:
            continue
        opponents = [
            next(iter(g.teams - {player.team}))
            for g in games
            if g.game_type == "REG" and g.week >= current_week and player.team in g.teams
        ]
        known = [ranks[(o, position)] for o in opponents if (o, position) in ranks]
        if not known:
            continue
        average = statistics.fmean(known)
        if average < SOS_TOUGH_RANK:
            continue
        findings.append(
            _finding(
                "tough_schedule",
                position,
                f"{ctx.name(p)} faces a tough schedule the rest of the way",
                (
                    f"His {len(known)} remaining opponents rank {average:.0f} of 32 on average in "
                    f"fantasy points allowed to {position}s (1 = allows the most), from {weeks} "
                    "weeks of this season",
                ),
                (p,),
                fixer.fixes(position, protect=[q for q in starters if q != p]),
                (USAGE_SOURCE,),
            )
        )
    return findings


def bye_findings(ctx: AuditContext, fixer: Fixer, grid: ByeGrid) -> list[Finding]:
    """The bye grid's problem weeks, as findings with the auditor's own fixes."""
    findings = []
    for row in grid.rows:
        if row.week == grid.current_week or not row.is_problem():
            continue
        positions = [ctx.position(p) for p in row.missing] or ["?"]
        position = positions[0]
        facts = []
        if row.empty_slots:
            facts.append(f"Unfillable slots: {', '.join(row.empty_slots)}")
        if row.missing:
            facts.append("Missing starters: " + ", ".join(ctx.name(p) for p in row.missing))
        if row.points_lost is not None:
            facts.append(f"{row.points_lost:.1f} projected points short of full strength")
        findings.append(
            _finding(
                "bye_week",
                position,
                f"Week {row.week} is short-handed",
                tuple(facts),
                row.missing,
                tuple(fixer.fixes(position, protect=row.full_starters))
                if position != "?"
                else (Fix(0, "monitor", "no move now: keep an eye on it"),),
                ("https://github.com/nflverse/nflverse-data/releases/tag/schedules",),
            )
        )
    return findings


def _finding(
    kind: FindingKind,
    position: str,
    headline: str,
    facts: Sequence[str],
    players: Sequence[str],
    fixes: Sequence[Fix],
    sources: Sequence[str],
) -> Finding:
    impact = max((f.season_gain or 0.0 for f in fixes), default=0.0)
    return Finding(
        0,
        kind,
        position,
        headline,
        tuple(facts),
        tuple(players),
        tuple(fixes),
        tuple(sources),
        impact,
    )


def audit(
    ctx: AuditContext,
    *,
    actuals: Sequence[WeeklyActual],
    previous: Sequence[WeeklyActual],
    usage: Mapping[str, UsageChange],
    games: Sequence[Game],
    current_week: int,
    scoring: Mapping[str, float],
    grid: ByeGrid | None,
) -> list[Finding]:
    """Every check, findings numbered in order of impact (the agent reorders them)."""
    fixer = Fixer(ctx)
    starters = typical_starters(ctx)
    findings = [
        *thin_positions(ctx, fixer, starters),
        *injury_risks(ctx, fixer, starters, actuals, previous, games, current_week),
        *usage_declines(ctx, fixer, starters, usage),
        *missing_handcuffs(ctx, fixer, starters),
        *tough_schedules(ctx, fixer, starters, actuals, games, current_week, scoring),
        *(bye_findings(ctx, fixer, grid) if grid is not None else []),
    ]
    findings.sort(key=lambda f: (-f.impact, f.kind, f.headline))
    return [
        Finding(i, f.kind, f.position, f.headline, f.facts, f.players, f.fixes, f.sources, f.impact)
        for i, f in enumerate(findings)
    ]
