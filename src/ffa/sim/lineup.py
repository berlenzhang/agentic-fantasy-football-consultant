"""Choosing which roster players start, for either objective CLAUDE.md rule 1 allows: code
enumerates the legal options and picks among them by a stated rule — nothing here is a model's
judgment call.

Slot names follow Sleeper's own ``roster_positions`` vocabulary (confirmed live against
Sleeper's API and public documentation, not guessed): a strict slot's name is the position it
requires (``QB``, ``RB``, ``WR``, ``TE``, ``DEF``, ``K``); a flexible slot accepts one of a
fixed set of positions (``FLEX``: RB/WR/TE; ``SUPER_FLEX``: QB/RB/WR/TE; ``WRRB_FLEX``: RB/WR;
``REC_FLEX``: WR/TE). Bench, IR, and taxi slots never appear here — ``League.starter_slots``
(``sleeper/models.py``) already filters them out before this module sees a slot list.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np

from ffa.sim.distributions import PlayerOutcome
from ffa.sim.simulate import DEFAULT_PERCENTILES, simulate_matchup

_STRICT_SLOTS = frozenset({"QB", "RB", "WR", "TE", "DEF", "K"})

# Slot name -> the positions eligible to fill it. Extend this table (never special-case a slot
# name elsewhere) if a league uses a flex variant not listed here — Sleeper has a few more
# (e.g. IDP flex slots), left out because this system doesn't model IDP or K scoring yet.
_FLEX_ELIGIBILITY: Mapping[str, frozenset[str]] = {
    "FLEX": frozenset({"RB", "WR", "TE"}),
    "SUPER_FLEX": frozenset({"QB", "RB", "WR", "TE"}),
    "WRRB_FLEX": frozenset({"RB", "WR"}),
    "REC_FLEX": frozenset({"WR", "TE"}),
}

Objective = Literal["ev", "win_prob"]


def eligible_positions(slot: str) -> frozenset[str]:
    """The positions that may fill ``slot``. An unknown slot name raises ``ValueError``."""
    if slot in _STRICT_SLOTS:
        return frozenset({slot})
    if slot in _FLEX_ELIGIBILITY:
        return _FLEX_ELIGIBILITY[slot]
    raise ValueError(f"unknown roster slot {slot!r}: add it to _STRICT_SLOTS or _FLEX_ELIGIBILITY")


@dataclass(frozen=True)
class RosterCandidate:
    """One rostered player, as an input to :func:`optimize_lineup`.

    Sourcing ``available`` (byes, inactives) and ``locked`` (has this player's game already
    started?) is a data concern this module deliberately doesn't take on — CLAUDE.md rule 1
    says code enumerates the legal choices first, and "legal this week" depends on real-time
    facts (schedules, injury reports) that belong in ``ffa.data``, not in ``ffa.sim``. This
    dataclass is where that data comes in, once something upstream supplies it.
    """

    player_id: str
    position: str
    mean: float
    residuals: Sequence[float] = ()
    available: bool = True  # False: bye week, inactive, etc. — decided by the caller
    locked: bool = False  # already started playing: cannot be benched or moved
    locked_slot: str | None = None  # the slot they occupy, required when locked and starting
    actual_points: float | None = None  # already played; used instead of mean/residuals

    def to_outcome(self) -> PlayerOutcome:
        return PlayerOutcome(self.player_id, self.mean, self.residuals, self.actual_points)

    @property
    def points(self) -> float:
        """The number this candidate contributes to an expected-points total: their actual
        score if they've already played, else their projection's mean."""
        return self.actual_points if self.actual_points is not None else self.mean


@dataclass(frozen=True)
class SlotAssignment:
    slot: str
    player_id: str | None  # None: no eligible, available candidate was left to fill this slot


@dataclass(frozen=True)
class LineupAssignment:
    assignments: tuple[SlotAssignment, ...]
    objective: Objective
    expected_points: float
    win_probability: float | None = None  # set only when objective == "win_prob"

    def slot_for(self, player_id: str) -> str | None:
        return next((a.slot for a in self.assignments if a.player_id == player_id), None)


def _augment(
    player_id: str,
    eligible: Mapping[str, Sequence[int]],
    slot_owner: list[str | None],
    visited: list[bool],
) -> bool:
    """Kuhn's algorithm's augmenting-path step: try to seat ``player_id`` in one of its
    eligible slots, re-homing whoever already holds one if that frees up a spot for them
    elsewhere. This (run in decreasing value order over candidates) is what makes the overall
    assignment provably value-maximizing rather than a heuristic: a naive greedy that commits
    each candidate to a specific slot immediately can get stuck when flex-slot eligibility
    overlaps only partially (SUPER_FLEX/WRRB_FLEX/REC_FLEX competing for the same players) —
    this can un-stick it by moving an earlier pick rather than only ever adding new ones.
    """
    for slot_idx in eligible[player_id]:
        if visited[slot_idx]:
            continue
        visited[slot_idx] = True
        occupant = slot_owner[slot_idx]
        if occupant is None or _augment(occupant, eligible, slot_owner, visited):
            slot_owner[slot_idx] = player_id
            return True
    return False


def _max_value_assignment(
    candidates: Sequence[RosterCandidate], slots: Sequence[str]
) -> list[str | None]:
    """The slot assignment that maximizes total ``points`` among ``candidates`` who get a slot
    at all — matroid greedy (process by decreasing value) plus augmenting-path matching, which
    together are provably optimal for this "assign weighted items, each eligible for a subset
    of slots" problem (a transversal matroid), unlike naive greedy slot-commitment."""
    eligible = {
        c.player_id: [i for i, slot in enumerate(slots) if c.position in eligible_positions(slot)]
        for c in candidates
    }
    slot_owner: list[str | None] = [None] * len(slots)
    for candidate in sorted(candidates, key=lambda c: c.points, reverse=True):
        if not eligible[candidate.player_id]:
            continue
        visited = [False] * len(slots)
        _augment(candidate.player_id, eligible, slot_owner, visited)
    return slot_owner


def _assign_locked(
    slots: Sequence[str], roster: Sequence[RosterCandidate]
) -> tuple[list[str | None], list[bool]]:
    """Seat every locked, currently-starting player first. Returns the partial assignment and
    which slot indices are now closed to the optimizer."""
    owner: list[str | None] = [None] * len(slots)
    closed = [False] * len(slots)
    for candidate in roster:
        if not candidate.locked or candidate.locked_slot is None:
            continue
        for i, slot in enumerate(slots):
            if slot == candidate.locked_slot and not closed[i]:
                owner[i] = candidate.player_id
                closed[i] = True
                break
    return owner, closed


def _ev_assignment(roster: Sequence[RosterCandidate], slots: Sequence[str]) -> list[SlotAssignment]:
    owner, closed = _assign_locked(slots, roster)
    open_slots = [slot for slot, shut in zip(slots, closed, strict=True) if not shut]
    open_indices = [i for i, shut in enumerate(closed) if not shut]

    pool = [c for c in roster if c.available and not c.locked]
    filled = _max_value_assignment(pool, open_slots)
    for open_pos, slot_idx in enumerate(open_indices):
        owner[slot_idx] = filled[open_pos]
    return [SlotAssignment(slots[i], owner[i]) for i in range(len(slots))]


def _lineup_outcomes(
    assignment: Sequence[SlotAssignment], roster: Sequence[RosterCandidate]
) -> list[PlayerOutcome]:
    by_id = {c.player_id: c for c in roster}
    return [by_id[a.player_id].to_outcome() for a in assignment if a.player_id is not None]


def _expected_points(
    assignment: Sequence[SlotAssignment], roster: Sequence[RosterCandidate]
) -> float:
    by_id = {c.player_id: c for c in roster}
    return sum(by_id[a.player_id].points for a in assignment if a.player_id is not None)


def optimize_lineup(
    roster: Sequence[RosterCandidate],
    slots: Sequence[str],
    *,
    objective: Objective = "ev",
    opponent: Sequence[PlayerOutcome] | None = None,
    n: int = 10_000,
    search_n: int = 2_000,
    max_search_passes: int = 5,
    rng: np.random.Generator | None = None,
) -> LineupAssignment:
    """The best legal lineup for ``objective``, given ``slots`` (a league's real
    ``League.starter_slots``, in order) and every player available to fill them.

    ``objective="ev"`` maximizes the sum of expected points and is exact (see
    :func:`_max_value_assignment`) — the sum is separable across players, so a global optimum
    is cheap to compute directly.

    ``objective="win_prob"`` requires ``opponent`` and is **not** exact: win probability is a
    property of the whole simulated matchup, not a sum of per-player numbers, so no equivalent
    direct algorithm exists. This starts from the EV-optimal lineup and hill-climbs — trying
    every (starting slot, eligible bench alternative) swap, keeping any that raises the
    simulated win probability, repeating until a pass finds no improving swap or
    ``max_search_passes`` is reached. Search evaluations use the cheaper ``search_n`` for speed;
    the returned ``win_probability`` is one final simulation at the full ``n``. This is a
    documented local search, not a guaranteed global optimum — with enough overlapping
    flex-eligible bench options, a different starting point could climb to a different peak.
    """
    if objective == "win_prob" and opponent is None:
        raise ValueError("objective='win_prob' requires an opponent lineup")
    rng = rng if rng is not None else np.random.default_rng()

    assignment = _ev_assignment(roster, slots)
    expected_points = _expected_points(assignment, roster)
    if objective == "ev":
        return LineupAssignment(tuple(assignment), "ev", expected_points)

    assert opponent is not None  # for mypy; guaranteed by the check above
    assignment = _hill_climb_win_prob(
        assignment, roster, opponent, n=search_n, max_passes=max_search_passes, rng=rng
    )
    expected_points = _expected_points(assignment, roster)
    final = simulate_matchup(
        _lineup_outcomes(assignment, roster),
        opponent,
        n=n,
        percentiles=DEFAULT_PERCENTILES,
        rng=rng,
    )
    return LineupAssignment(tuple(assignment), "win_prob", expected_points, final.win_probability)


def _hill_climb_win_prob(
    assignment: list[SlotAssignment],
    roster: Sequence[RosterCandidate],
    opponent: Sequence[PlayerOutcome],
    *,
    n: int,
    max_passes: int,
    rng: np.random.Generator,
) -> list[SlotAssignment]:
    locked_slots = {c.locked_slot for c in roster if c.locked and c.locked_slot is not None}

    def win_prob(candidate_assignment: Sequence[SlotAssignment]) -> float:
        return simulate_matchup(
            _lineup_outcomes(candidate_assignment, roster), opponent, n=n, rng=rng
        ).win_probability

    best = list(assignment)
    best_score = win_prob(best)
    for _ in range(max_passes):
        improved = False
        starting_ids = {a.player_id for a in best if a.player_id is not None}
        bench = [
            c for c in roster if c.available and not c.locked and c.player_id not in starting_ids
        ]
        for slot_idx, slot_assignment in enumerate(best):
            if slot_assignment.slot in locked_slots:
                continue
            allowed = eligible_positions(slot_assignment.slot)
            for candidate in bench:
                if candidate.position not in allowed:
                    continue
                trial = list(best)
                trial[slot_idx] = SlotAssignment(slot_assignment.slot, candidate.player_id)
                trial_score = win_prob(trial)
                if trial_score > best_score:
                    best, best_score, improved = trial, trial_score, True
                    starting_ids = {a.player_id for a in best if a.player_id is not None}
                    bench = [
                        c
                        for c in roster
                        if c.available and not c.locked and c.player_id not in starting_ids
                    ]
        if not improved:
            break
    return best


def _seat_all(
    player_ids: Sequence[str], positions: Mapping[str, str], slots: Sequence[str]
) -> list[str | None] | None:
    """A slot for every one of ``player_ids``, or None if no legal way to seat them all exists
    (Kuhn's matching finds one whenever one exists, whatever order it tries players in)."""
    eligible = {
        pid: [i for i, slot in enumerate(slots) if positions[pid] in eligible_positions(slot)]
        for pid in player_ids
    }
    slot_owner: list[str | None] = [None] * len(slots)
    for pid in player_ids:
        if not _augment(pid, eligible, slot_owner, [False] * len(slots)):
            return None
    return slot_owner


def is_legal_lineup(starters: Mapping[str, str], slots: Sequence[str]) -> bool:
    """Whether ``starters`` (player id -> position) can all start at once under ``slots``: no
    more players than slots, and some assignment gives each one a slot their position is
    eligible for. Empty slots are legal (Sleeper allows them); over-filled ones are not."""
    if len(starters) > len(slots):
        return False
    return _seat_all(sorted(starters), starters, slots) is not None


def seat_lineup(
    starters: Collection[str], roster: Sequence[RosterCandidate], slots: Sequence[str]
) -> tuple[SlotAssignment, ...] | None:
    """Slot assignments that start exactly ``starters``, or None if that set isn't a legal
    lineup for this roster: a player not on it, one unavailable or locked on the bench, a
    locked starter left out, or no way to fit everyone into ``slots``."""
    by_id = {c.player_id: c for c in roster}
    if any(pid not in by_id for pid in starters):
        return None
    owner, closed = _assign_locked(slots, roster)
    locked_starting = {pid for pid in owner if pid is not None}
    if not locked_starting <= set(starters):
        return None
    free = sorted(set(starters) - locked_starting)
    if any(not by_id[pid].available or by_id[pid].locked for pid in free):
        return None
    open_indices = [i for i, shut in enumerate(closed) if not shut]
    seated = _seat_all(
        free, {pid: by_id[pid].position for pid in free}, [slots[i] for i in open_indices]
    )
    if seated is None:
        return None
    for open_pos, slot_idx in enumerate(open_indices):
        owner[slot_idx] = seated[open_pos]
    return tuple(SlotAssignment(slots[i], owner[i]) for i in range(len(slots)))


def enumerate_lineups(
    roster: Sequence[RosterCandidate], slots: Sequence[str], *, max_swaps: int = 2
) -> list[tuple[SlotAssignment, ...]]:
    """Legal lineups near the EV-optimal one, for something else to rank (CLAUDE.md rule 1:
    code enumerates the legal choices, and whatever picks among them only ever picks).

    The EV-optimal lineup comes first, followed by every legal lineup reachable by benching up
    to ``max_swaps`` of its unlocked starters for the same number of available bench players
    (any re-seating across flex slots that makes the swap fit is found by the matching). Each
    distinct set of starters appears once. Not every legal lineup — a roster of 16 has far
    more — but every one within ``max_swaps`` changes of the best projection, which is where a
    real start/sit decision lives."""
    base = _ev_assignment(roster, slots)
    base_ids = frozenset(a.player_id for a in base if a.player_id is not None)
    by_id = {c.player_id: c for c in roster}
    swappable = sorted(pid for pid in base_ids if not by_id[pid].locked)
    bench = sorted(
        c.player_id for c in roster if c.available and not c.locked and c.player_id not in base_ids
    )
    lineups: list[tuple[SlotAssignment, ...]] = [tuple(base)]
    for k in range(1, max_swaps + 1):
        for out in combinations(swappable, k):
            for into in combinations(bench, k):
                seated = seat_lineup((base_ids - set(out)) | set(into), roster, slots)
                if seated is not None:
                    lineups.append(seated)
    return lineups
