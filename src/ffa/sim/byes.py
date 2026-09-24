"""My roster, week by week: who is on bye, who is hurt, who can fill each slot, and what it costs.

All code (CLAUDE.md rule 1). For every week from now through :data:`LAST_WEEK`:

* each rostered player's **cell**: ``ok``, ``bye`` (his team has no game, from the schedule),
  ``out`` (injured; see below), ``flagged`` (Questionable/Doubtful: still counted as available),
  or ``no_team``;
* **viable starters per slot**: how many available players could fill each starting slot, and
  which slots the best legal lineup can't fill at all (``empty_slots``);
* **points lost versus full strength** (``points_lost``): the best lineup's projected points
  with everyone available, minus with byes and injuries removed. ``week_cost`` is the part beyond
  the roster's normal week, and decides whether a week is a problem. Each player's week is his
  rest-of-season
  projection spread over his team's remaining games (the waiver season model; rule 2: never our
  own projection). ``win_full``/``win_actual`` add the same comparison as simulated win
  probability against that week's Sleeper opponent, for the weeks worth a closer look.

**Injury durations are not in Sleeper's data**, so this is a stated rule, not a forecast: IR, PUP,
and Sus mean out for every week of the grid (return unknown); Out means out this week only;
Questionable and Doubtful players stay available and are only marked.

Flags: ``overlap`` — two or more full-strength starters on bye the same week; ``injured_bye`` — a
bye landing on a player who is already out (it costs nothing extra, but it matters for when to
stash or cut him).
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ffa.data.schedule import Game
from ffa.sim.distributions import PlayerOutcome, sample_columns, sample_totals
from ffa.sim.lineup import RosterCandidate, eligible_positions, optimize_lineup
from ffa.sleeper.models import Player

LAST_WEEK = 17  # most fantasy seasons end here; NFL byes are over well before
LONG_TERM = frozenset({"IR", "PUP", "Sus"})  # out for the whole grid
SHORT_TERM = frozenset({"Out"})  # out this week only
MARKED = frozenset({"Questionable", "Doubtful"})  # available, but shown
MIN_POINTS_LOST = 3.0  # a week losing less than this isn't a problem worth a message

CellStatus = Literal["ok", "bye", "out", "flagged", "no_team"]
FixKind = Literal["stash_now", "add_week_before", "trade_before_deadline", "accept"]


@dataclass(frozen=True)
class Cell:
    status: CellStatus
    note: str = ""  # e.g. "IR", "bye"


@dataclass(frozen=True)
class WeekRow:
    week: int
    cells: Mapping[str, Cell]
    viable: Mapping[str, int]  # slot type -> available players who could fill it
    empty_slots: tuple[str, ...]  # slots the best available lineup can't fill
    full_points: float | None
    actual_points: float | None
    full_starters: tuple[str, ...]  # who would start at full strength
    overlap: tuple[str, ...]  # full-strength starters on bye, when two or more
    injured_byes: tuple[str, ...]  # players already out whose bye is this week
    # the best lineup with only the season-long injured (IR/PUP/Sus) removed: the roster's
    # normal week now, so a week is judged on what *it* adds, not on an injury every week shares
    baseline_points: float | None = None
    win_full: float | None = None
    win_actual: float | None = None

    @property
    def points_lost(self) -> float | None:
        if self.full_points is None or self.actual_points is None:
            return None
        return self.full_points - self.actual_points

    @property
    def missing(self) -> tuple[str, ...]:
        """Full-strength starters unavailable this week (bye or out)."""
        return tuple(p for p in self.full_starters if self.cells[p].status in ("bye", "out"))

    @property
    def week_cost(self) -> float | None:
        """Points this week loses beyond the roster's normal week (byes, this week's Out)."""
        if self.baseline_points is None or self.actual_points is None:
            return None
        return self.baseline_points - self.actual_points

    def is_problem(self, min_points_lost: float = MIN_POINTS_LOST) -> bool:
        """Worth a heads-up: a slot that can't be filled, starters on bye together, or a week
        at least ``min_points_lost`` below the roster's normal week. A long-term injury alone
        isn't: it costs every week the same, so no week is the one to plan around."""
        cost = self.week_cost
        return bool(
            self.empty_slots or self.overlap or (cost is not None and cost >= min_points_lost)
        )


@dataclass(frozen=True)
class ByeGrid:
    players: tuple[str, ...]  # my roster, grouped by position
    rows: tuple[WeekRow, ...]
    current_week: int
    has_projections: bool
    positions: Mapping[str, str] = field(default_factory=dict)

    def row(self, week: int) -> WeekRow:
        return next(r for r in self.rows if r.week == week)


def team_weeks(games: Sequence[Game], weeks: Collection[int]) -> dict[str, frozenset[int]]:
    """Which of ``weeks`` each team plays in (regular-season games only)."""
    plays: dict[str, set[int]] = {}
    for g in games:
        if g.game_type == "REG" and g.week in weeks:
            for team in g.teams:
                plays.setdefault(team, set()).add(g.week)
    return {team: frozenset(w) for team, w in plays.items()}


def cell(
    player: Player | None, week: int, current_week: int, plays: Mapping[str, frozenset[int]]
) -> Cell:
    if player is None or player.team is None:
        return Cell("no_team", "no NFL team")
    status = player.injury_status
    if status in LONG_TERM or (status in SHORT_TERM and week == current_week):
        return Cell("out", status or "")
    if week not in plays.get(player.team, frozenset()):
        return Cell("bye", "bye")
    if status in MARKED and week == current_week:
        return Cell("flagged", status or "")
    return Cell("ok")


def build_grid(
    roster: Sequence[str],
    players: Mapping[str, Player],
    games: Sequence[Game],
    slots: Sequence[str],
    *,
    current_week: int,
    rates: Mapping[str, float] | None,
    last_week: int = LAST_WEEK,
) -> ByeGrid:
    """The grid for ``roster`` from ``current_week`` through ``last_week`` (or the schedule's
    last regular-season week, whichever is first). ``rates`` are projected points a game; None
    means no projections, and the grid still shows byes, injuries, and empty slots."""
    roster = list(dict.fromkeys(roster))  # one row per player, whatever the input repeats
    reg_weeks = sorted({g.week for g in games if g.game_type == "REG"})
    weeks = [w for w in reg_weeks if current_week <= w <= last_week]
    plays = team_weeks(games, weeks)
    positions = {p: (players[p].position or "?") if p in players else "?" for p in roster}
    order = sorted(
        roster, key=lambda p: (_position_order(positions[p]), -(rates or {}).get(p, 0), p)
    )
    slot_types = list(dict.fromkeys(slots))

    def lineup(pool: Collection[str]) -> tuple[float, list[str | None]]:
        """The best lineup from ``pool`` (everyone else unavailable) and its points."""
        candidates = [
            RosterCandidate(p, positions[p], (rates or {}).get(p, 0.0), available=p in pool)
            for p in roster
            if positions[p] != "?"
        ]
        result = optimize_lineup(candidates, slots, objective="ev")
        return result.expected_points, [a.player_id for a in result.assignments]

    rows = []
    for week in weeks:
        cells = {p: cell(players.get(p), week, current_week, plays) for p in roster}
        available = {p for p, c in cells.items() if c.status in ("ok", "flagged")}
        viable = {s: sum(1 for p in available if _fits(positions[p], s)) for s in slot_types}

        # full strength: everyone available and every game counted
        full_points, full_lineup = lineup(roster)
        actual_points, actual_lineup = lineup(available)
        healthy = [
            p for p in roster if players.get(p) is None or players[p].injury_status not in LONG_TERM
        ]
        baseline_points, _ = lineup(healthy)
        full_starters = tuple(p for p in full_lineup if p is not None)
        on_bye = [p for p in full_starters if cells[p].status == "bye"]
        rows.append(
            WeekRow(
                week=week,
                cells=cells,
                viable=viable,
                empty_slots=tuple(
                    s for s, p in zip(slots, actual_lineup, strict=True) if p is None
                ),
                full_points=full_points if rates is not None else None,
                actual_points=actual_points if rates is not None else None,
                full_starters=full_starters,
                baseline_points=baseline_points if rates is not None else None,
                overlap=tuple(on_bye) if len(on_bye) >= 2 else (),
                injured_byes=tuple(
                    p
                    for p in roster
                    if players.get(p) is not None
                    and players[p].injury_status in LONG_TERM
                    and players[p].team is not None
                    and week not in plays.get(players[p].team or "", frozenset())
                ),
            )
        )
    return ByeGrid(tuple(order), tuple(rows), current_week, rates is not None, positions)


def _fits(position: str, slot: str) -> bool:
    try:
        return position in eligible_positions(slot)
    except ValueError:
        return False


def _position_order(position: str) -> int:
    order = ["QB", "RB", "WR", "TE", "K", "DEF"]
    return order.index(position) if position in order else len(order)


# -- win probability for the weeks worth a closer look -------------------------------------------


def week_win_probabilities(
    row: WeekRow,
    *,
    roster: Sequence[str],
    opponent: Sequence[str],
    opponent_cells: Mapping[str, Cell],
    positions: Mapping[str, str],
    rates: Mapping[str, float],
    residuals: Mapping[str, Sequence[float]],
    slots: Sequence[str],
    n: int = 4_000,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """``(win_full, win_actual)``: my best lineup at full strength and as the week really is,
    against the opponent's best available lineup, on the same simulated draws."""
    rng = rng if rng is not None else np.random.default_rng()

    def best(pool: Sequence[str], available: Collection[str]) -> list[str]:
        candidates = [
            RosterCandidate(p, positions.get(p, "?"), rates.get(p, 0.0), available=p in available)
            for p in pool
            if positions.get(p, "?") != "?"
        ]
        result = optimize_lineup(candidates, slots, objective="ev")
        return [a.player_id for a in result.assignments if a.player_id is not None]

    available = {p for p in roster if row.cells[p].status in ("ok", "flagged")}
    their = best(opponent, {p for p in opponent if opponent_cells[p].status in ("ok", "flagged")})
    ids = sorted(set(roster))
    column = {p: i for i, p in enumerate(ids)}
    columns = sample_columns(
        [PlayerOutcome(p, rates.get(p, 0.0), tuple(residuals.get(p, ()))) for p in ids], n, rng
    )
    opp = sample_totals(
        [PlayerOutcome(p, rates.get(p, 0.0), tuple(residuals.get(p, ()))) for p in their], n, rng
    )

    def win(starters: Sequence[str]) -> float:
        totals = columns[:, [column[p] for p in starters]].sum(axis=1)
        return float(np.count_nonzero(totals > opp)) / n

    return win(best(roster, roster)), win(best(roster, available))


# -- fix options, for the agent to choose among ---------------------------------------------------


@dataclass(frozen=True)
class FixOption:
    option_id: int
    kind: FixKind
    detail: str
    player: str | None = None  # the free agent a stash would add


def needed_positions(row: WeekRow, positions: Mapping[str, str]) -> list[str]:
    """Positions that would fix the week: those eligible for its empty slots first, then the
    positions of its missing full-strength starters."""
    needed: list[str] = []
    for slot in row.empty_slots:
        try:
            eligible = sorted(eligible_positions(slot))
        except ValueError:
            continue
        needed += [p for p in eligible if p not in needed]
    for p in row.missing:
        if positions.get(p) not in needed:
            needed.append(positions[p])
    return needed or [positions[p] for p in row.missing[:1]]


def fix_options(
    row: WeekRow,
    *,
    current_week: int,
    trade_deadline_week: int | None,
    needed: Sequence[str],
    free_agents: Sequence[str],
    players: Mapping[str, Player],
    rates: Mapping[str, float],
    plays: Mapping[str, frozenset[int]],
) -> list[FixOption]:
    """The legal ways to handle a problem week, each with the facts it rests on. The agent picks
    among these; it never invents a move."""
    options: list[FixOption] = []
    position_text = "/".join(needed) or "starter"
    candidates = [
        p
        for p in free_agents
        if p in players
        and players[p].position in needed
        and players[p].injury_status not in LONG_TERM
        and row.week in plays.get(players[p].team or "", frozenset())
    ]
    best = max(candidates, key=lambda p: (rates.get(p, 0.0), p), default=None)
    if best is not None and rates.get(best, 0.0) > 0:
        who = players[best]
        options.append(
            FixOption(
                len(options),
                "stash_now",
                f"add {who.display_name} ({who.position}, {who.team}) now: plays week "
                f"{row.week}, {rates[best]:.1f} projected points a game",
                best,
            )
        )
    if row.week - 1 > current_week:
        options.append(
            FixOption(
                len(options),
                "add_week_before",
                f"wait, and add a {position_text} on waivers in week {row.week - 1}",
            )
        )
    if trade_deadline_week is not None and current_week <= trade_deadline_week:
        options.append(
            FixOption(
                len(options),
                "trade_before_deadline",
                f"trade for a {position_text} before the week {trade_deadline_week} deadline",
            )
        )
    lost = row.points_lost
    cost = (
        f"{lost:.1f} projected points short of full strength"
        if lost is not None
        else "a short week"
    )
    options.append(FixOption(len(options), "accept", f"ride it out: {cost}"))
    return options
