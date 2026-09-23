"""Live leverage: mid-week, which not-yet-started starter to swap for a bench player to chase a
deficit.

All code (rule 1): the options are every legal single swap between a starter and a bench
player whose games haven't kicked off (Sleeper locks everyone else), and each is scored by
simulated win probability against the opponent's current lineup, on common random numbers
(the same draws for every option, as in ``sim/scout.py``). A swap is recommended only when
the current lineup is an underdog (below :data:`TRAILING`) and the swap raises win probability
by at least ``min_gain`` — otherwise the answer is no swap.

**Games in progress.** Sleeper's live points say what a player has scored so far, not what's
left. A player whose game is under way is modeled as his points so far plus the remaining
share of his external projection, pro-rated by wall-clock time since kickoff (``fraction_left``,
from ``data/schedule.py``'s ``GAME_LENGTH``), with his residual spread shrunk by the same share.
That is a stated heuristic around the projection (rule 2 allows modeling uncertainty around
it), not a live game model: it doesn't know the score, the quarter, or garbage time. Players
whose games are over count exactly what they scored.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ffa.sim.distributions import PlayerOutcome, sample_columns, sample_totals
from ffa.sim.lineup import RosterCandidate, seat_lineup

TRAILING = 0.5  # only chase when the current lineup wins less often than this
DEFAULT_MIN_GAIN = 0.03  # a swap must add at least 3 points of win probability


@dataclass(frozen=True)
class LivePlayer:
    """One player's state mid-week. ``fraction_left`` is 1 before kickoff, 0 once the game is
    over, and in between while it's being played."""

    player_id: str
    position: str
    projection: float  # full-game, external (0 when there is none)
    residuals: tuple[float, ...]
    points: float  # scored so far (Sleeper's live players_points)
    fraction_left: float
    available: bool = True  # False: out, on bye, IR — decided by the caller

    @property
    def started(self) -> bool:
        return self.fraction_left < 1.0

    def outcome(self) -> PlayerOutcome:
        if self.fraction_left <= 0.0:
            return PlayerOutcome(self.player_id, self.points, (), actual_points=self.points)
        share = self.fraction_left
        return PlayerOutcome(
            self.player_id,
            self.points + self.projection * share,
            tuple(r * share for r in self.residuals),
        )


@dataclass(frozen=True)
class Swap:
    bench: str  # the starter to take out
    start: str  # the bench player to put in
    win_probability: float


@dataclass(frozen=True)
class LeverageResult:
    win_probability: float  # the current lineup's
    best: Swap | None  # None: no swap clears the bar (or I'm not trailing)
    options: int  # how many legal swaps were scored


def evaluate_leverage(
    players: Sequence[LivePlayer],
    starters: Sequence[tuple[str, str | None]],  # (slot, player id) as set in Sleeper
    opponent: Sequence[LivePlayer],
    *,
    min_gain: float = DEFAULT_MIN_GAIN,
    n: int = 10_000,
    rng: np.random.Generator | None = None,
) -> LeverageResult:
    rng = rng if rng is not None else np.random.default_rng()
    slots = [slot for slot, _ in starters]
    current = {pid for _, pid in starters if pid is not None}
    by_id = {p.player_id: p for p in players}
    slot_of = {pid: slot for slot, pid in starters if pid is not None}

    roster = [
        RosterCandidate(
            p.player_id,
            p.position,
            p.projection,
            available=p.available,
            locked=p.started,  # kicked off: pinned where Sleeper has him, starter or bench
            locked_slot=slot_of.get(p.player_id) if p.started else None,
        )
        for p in players
    ]
    column = {p.player_id: i for i, p in enumerate(players)}
    columns = sample_columns([p.outcome() for p in players], n, rng)
    opp_totals = sample_totals([p.outcome() for p in opponent], n, rng)

    def win_probability(ids: set[str]) -> float:
        totals = columns[:, [column[p] for p in sorted(ids) if p in column]].sum(axis=1)
        return float(np.count_nonzero(totals > opp_totals)) / n

    now_wp = win_probability(current)
    swappable = sorted(p for p in current if p in by_id and not by_id[p].started)
    bench = sorted(
        p.player_id
        for p in players
        if p.player_id not in current and not p.started and p.available and p.projection > 0
    )
    best: Swap | None = None
    options = 0
    for out in swappable:
        for into in bench:
            candidate = (current - {out}) | {into}
            if seat_lineup(candidate, roster, slots) is None:
                continue
            options += 1
            wp = win_probability(candidate)
            if best is None or wp > best.win_probability:
                best = Swap(out, into, wp)
    if now_wp >= TRAILING or best is None or best.win_probability - now_wp < min_gain:
        best = None
    return LeverageResult(now_wp, best, options)


def fraction_left(elapsed_minutes: float, game_minutes: float) -> float:
    """Share of a game still to be played, by wall clock: 1 before kickoff, 0 after."""
    return min(1.0, max(0.0, 1.0 - elapsed_minutes / game_minutes))


def live_players(
    player_ids: Sequence[str],
    *,
    positions: Mapping[str, str],
    projections: Mapping[str, float],
    residuals: Mapping[str, Sequence[float]],
    points: Mapping[str, float],
    fractions: Mapping[str, float],
    unavailable: frozenset[str] = frozenset(),
) -> list[LivePlayer]:
    """:class:`LivePlayer`\\ s for ``player_ids``. A player with no game this week (bye, or no
    team) has no entry in ``fractions`` and is treated as done with what he has (zero)."""
    return [
        LivePlayer(
            player_id=pid,
            position=positions.get(pid, "?"),
            projection=projections.get(pid, 0.0),
            residuals=tuple(residuals.get(pid, ())),
            points=points.get(pid, 0.0),
            fraction_left=fractions.get(pid, 0.0),
            available=pid not in unavailable and pid in fractions,
        )
        for pid in player_ids
    ]
