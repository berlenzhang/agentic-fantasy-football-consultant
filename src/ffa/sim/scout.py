"""The Matchup Scout: this week's opponent, my win probability, and the risk posture that
follows from it — then the handful of legal lineups worth choosing between.

All of it is deterministic (CLAUDE.md rule 1). Predicting a lineup, simulating a matchup, and
turning a win probability into a posture are math and fixed rules, so none of it is an agent's
job; :mod:`ffa.agents.lineup_agent` only ever picks among the candidates this module ranks.

**The opponent's likely lineup** is the lineup they have set in Sleeper, with each hole filled
the way a manager paying attention would fill it: an empty slot, a starter who can't play
(``unavailable``), or a skill-position starter with no projection (likely a bye, or out) is
replaced by their best-projected eligible bench player. This is a prediction, not a fact, and
it assumes an attentive opponent; the substitutions it made are reported, never hidden.

**Posture** comes from the win probability of *my EV-optimal lineup*, not the lineup I have set:
a lineup still starting a player who is out would read as an underdog and push toward ceiling
plays, when the real fix is just to start someone who's playing. Above
``favorite_threshold`` the posture is ``floor`` (protect a likely win: rank candidates by their
10th-percentile score); below ``underdog_threshold`` it is ``ceiling`` (rank by the
90th-percentile score, the upside a likely loss needs); otherwise ``ev`` (expected points).

**Common random numbers.** Every candidate is scored against the same simulated weeks — the
same draws for each of my players and the same opponent totals — so the difference between two
candidates' win probabilities reflects the lineups, not sampling noise. That is what makes a
"toss-up" call (a small gap) trustworthy rather than an artifact of two independent runs.

**What isn't modeled.** Projections cover offensive skill positions only
(``ffa.data.projections.StatLine``), so a starter at any other position (DEF, K) is kept exactly
as set, contributes zero to every lineup on both sides, and is listed in ``unmodeled``. A
skill-position player with no projection is treated as projecting zero (listed in
``unprojected``) — nothing here invents a number for him (rule 2). Byes are the caller's to
pass in ``unavailable`` (``jobs/steps.py`` reads them off the schedule); a bye-week player also
normally has no projection.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

import numpy as np

from ffa.config import Settings
from ffa.data.projections import ProjectedStatLine
from ffa.sim.distributions import PlayerOutcome, sample_columns, sample_totals
from ffa.sim.lineup import RosterCandidate, SlotAssignment, enumerate_lineups, optimize_lineup
from ffa.sim.scoring import score
from ffa.sim.variance import POSITION_POOLED_TIER, tier_for
from ffa.sleeper.models import League, Matchup, Player, Roster
from ffa.sleeper.roster_view import EMPTY_SLOTS

Posture = Literal["floor", "ev", "ceiling"]
CloseCallConfidence = Literal["toss_up", "close"]

FLOOR_PERCENTILE = 10
CEILING_PERCENTILE = 90

# Positions a projection (ffa.data.projections.StatLine) can describe. Anything else is kept as
# set and left out of the math rather than guessed at.
MODELED_POSITIONS = frozenset({"QB", "RB", "WR", "TE"})

# Sleeper injury statuses that mean "will not play this week". Questionable and Doubtful are
# deliberately absent: those players may play, and weighing that is what news is for. `NA` is
# undocumented (CLAUDE.md), so it isn't treated as out.
UNAVAILABLE_STATUSES = frozenset({"Out", "IR", "PUP", "Sus"})


class ScoutError(Exception):
    """The matchup can't be scouted as given (no opponent this week, inconsistent data)."""


@dataclass(frozen=True)
class ScoutConfig:
    """User-tunable thresholds (``Settings``: ``SCOUT_*`` and ``LINEUP_*``)."""

    favorite_threshold: float = 0.65
    underdog_threshold: float = 0.40
    toss_up_gap: float = 0.02
    close_call_gap: float = 0.05
    n_candidates: int = 5

    def __post_init__(self) -> None:
        if not 0.0 < self.underdog_threshold < self.favorite_threshold < 1.0:
            raise ValueError(
                "thresholds must satisfy 0 < underdog < favorite < 1, got "
                f"underdog={self.underdog_threshold}, favorite={self.favorite_threshold}"
            )
        if not 0.0 < self.toss_up_gap <= self.close_call_gap < 1.0:
            raise ValueError(
                "gaps must satisfy 0 < toss_up_gap <= close_call_gap < 1, got "
                f"toss_up_gap={self.toss_up_gap}, close_call_gap={self.close_call_gap}"
            )
        if self.n_candidates < 1:
            raise ValueError(f"n_candidates must be at least 1, got {self.n_candidates}")

    @classmethod
    def from_settings(cls, settings: Settings) -> "ScoutConfig":
        return cls(
            favorite_threshold=settings.scout_favorite_threshold,
            underdog_threshold=settings.scout_underdog_threshold,
            toss_up_gap=settings.lineup_toss_up_gap,
            close_call_gap=settings.lineup_close_call_gap,
            n_candidates=settings.lineup_candidates,
        )


def with_risk_shift(config: ScoutConfig, shift: float) -> ScoutConfig:
    """Both posture thresholds moved by ``shift`` (a risk tolerance, ``ffa.preferences``),
    kept inside (0.05, 0.95) and apart. Negative: floor sooner, ceiling later."""
    if shift == 0:
        return config
    favorite = min(0.95, max(0.10, config.favorite_threshold + shift))
    underdog = min(favorite - 0.05, max(0.05, config.underdog_threshold + shift))
    return replace(config, favorite_threshold=favorite, underdog_threshold=underdog)


def risk_posture(win_probability: float, config: ScoutConfig) -> Posture:
    """Favorite (strictly above the threshold): floor. Underdog (strictly below): ceiling."""
    if win_probability > config.favorite_threshold:
        return "floor"
    if win_probability < config.underdog_threshold:
        return "ceiling"
    return "ev"


@dataclass(frozen=True)
class EvaluatedLineup:
    """One lineup, scored against the simulated opponent. ``candidate_id`` is its rank among
    the optimizer's candidates (0 = the optimizer's pick), or None for the lineup currently set
    in Sleeper when that isn't a candidate itself."""

    candidate_id: int | None
    assignments: tuple[SlotAssignment, ...]
    expected_points: float
    win_probability: float
    floor: float  # FLOOR_PERCENTILE of simulated totals
    ceiling: float  # CEILING_PERCENTILE of simulated totals

    @property
    def starters(self) -> frozenset[str]:
        return frozenset(a.player_id for a in self.assignments if a.player_id is not None)


@dataclass(frozen=True)
class CloseCall:
    """A candidate whose win probability is within ``close_call_gap`` of candidate 0's."""

    candidate_id: int
    win_probability_gap: float  # candidate 0's win probability minus this one's (signed)
    confidence: CloseCallConfidence  # toss_up: within toss_up_gap; close: within close_call_gap
    note: str


@dataclass(frozen=True)
class ScoutReport:
    league_id: str
    week: int
    my_roster_id: int
    opponent_roster_id: int
    posture: Posture
    baseline_win_probability: float  # my EV-optimal lineup's: what the posture was chosen from
    candidates: tuple[EvaluatedLineup, ...]  # ranked for the posture; [0] is the optimizer's pick
    current: EvaluatedLineup  # the lineup set in Sleeper right now
    opponent_lineup: tuple[SlotAssignment, ...]
    opponent_substitutions: tuple[str, ...]  # players predicted in who they haven't started
    opponent_expected_points: float
    close_calls: tuple[CloseCall, ...]
    unprojected: tuple[str, ...]  # skill-position players with no projection (count as zero)
    unmodeled: tuple[str, ...]  # starters at positions projections don't cover (count as zero)
    config: ScoutConfig
    n: int
    positions: Mapping[str, str] = field(default_factory=dict)  # every player id named above

    @property
    def top(self) -> EvaluatedLineup:
        return self.candidates[0]

    @property
    def current_candidate_id(self) -> int | None:
        """Which candidate the current lineup is, if it is one."""
        return next(
            (c.candidate_id for c in self.candidates if c.starters == self.current.starters), None
        )


# -- inputs --------------------------------------------------------------------------------


def projected_points(
    projections: Iterable[ProjectedStatLine],
    scoring_settings: Mapping[str, float],
    players: Mapping[str, Player],
) -> dict[str, float]:
    """Each projected player's points under this league's scoring (``sim.scoring`` does the
    math; rule 1). Two projections for one player is an error, not a silent pick."""
    points: dict[str, float] = {}
    for projection in projections:
        if projection.player_id in points:
            raise ScoutError(
                f"two projections for player {projection.player_id} "
                f"(week {projection.week}); import one consensus source per week"
            )
        player = players.get(projection.player_id)
        position = player.position if player else None
        stats = projection.stats.model_dump()
        points[projection.player_id] = score(stats, scoring_settings, position=position).total
    return points


class Bucket(Protocol):
    """A spread estimate: ``sim.variance.BucketDistribution`` or the stored
    ``store.state.DistributionParams``."""

    @property
    def position(self) -> str: ...
    @property
    def tier(self) -> str: ...
    @property
    def role(self) -> str | None: ...
    @property
    def payload(self) -> Any: ...


def residuals_by_player(
    points: Mapping[str, float], players: Mapping[str, Player], buckets: Sequence[Bucket]
) -> dict[str, tuple[float, ...]]:
    """The residual pool each projected player should be simulated with.

    A player's tier is his rank by *projected* points among projected players at his position,
    through the same cutoffs ``sim.variance`` used to build the buckets (there, the rank was by
    trailing actual points — a documented heuristic mapping, not an identity). An RB's role
    isn't known from a projection, so an RB tier split by role uses both roles' residuals.
    Fallback: the position's pooled ``ALL`` bucket, then no spread at all (a point estimate;
    see ``sim.distributions``).
    """
    pools: dict[tuple[str, str], list[float]] = {}
    for bucket in buckets:
        pool = pools.setdefault((bucket.position, bucket.tier), [])
        pool.extend(float(r) for r in bucket.payload.get("residuals", []))

    by_position: dict[str, list[tuple[str, float]]] = {}
    for player_id, value in points.items():
        player = players.get(player_id)
        if player is not None and player.position in MODELED_POSITIONS:
            by_position.setdefault(player.position, []).append((player_id, value))

    residuals: dict[str, tuple[float, ...]] = {}
    for position, entries in by_position.items():
        ranked = sorted(entries, key=lambda entry: (-entry[1], entry[0]))
        for rank, (player_id, _) in enumerate(ranked, start=1):
            pool = pools.get((position, tier_for(position, rank))) or pools.get(
                (position, POSITION_POOLED_TIER), []
            )
            residuals[player_id] = tuple(pool)
    return residuals


def unavailable_players(players: Mapping[str, Player], rosters: Iterable[Roster]) -> set[str]:
    """Rostered players who cannot start this week, from Sleeper's own data: an injury status
    in :data:`UNAVAILABLE_STATUSES`, no NFL team (released), or parked on IR/taxi."""
    out: set[str] = set()
    for roster in rosters:
        out.update(roster.reserve, roster.taxi)
        for player_id in roster.players:
            player = players.get(player_id)
            if player is None:
                continue
            if player.injury_status in UNAVAILABLE_STATUSES or player.team is None:
                out.add(player_id)
    return out


# -- scouting ------------------------------------------------------------------------------


def scout_matchup(
    *,
    league: League,
    week: int,
    matchups: Sequence[Matchup],
    my_roster_id: int,
    players: Mapping[str, Player],
    points: Mapping[str, float],
    residuals: Mapping[str, Sequence[float]],
    unavailable: Collection[str] = frozenset(),
    cover: Collection[str] = frozenset(),
    locked: Collection[str] = frozenset(),
    config: ScoutConfig | None = None,
    n: int = 10_000,
    rng: np.random.Generator | None = None,
) -> ScoutReport:
    """Scout ``my_roster_id``'s matchup this ``week`` and rank the lineups worth choosing from.

    ``points`` are projected points per player (see :func:`projected_points`), ``residuals``
    each player's spread (see :func:`residuals_by_player`), and ``unavailable`` who can't play
    (see :func:`unavailable_players`) — all computed by the caller from sourced data.

    The candidates are the top ``config.n_candidates`` for the posture, plus, for each player
    in ``cover`` (players there is new information about), the best-ranked lineup that flips
    his status — benches him if the top lineup starts him, starts him if it doesn't — when
    that lineup didn't already make the cut. A late scratch's best replacement lineup can rank
    well below the top few on projections alone; without this, whoever chooses among the
    candidates would have no legal way to act on the news. Candidate ids stay in rank order.

    ``locked`` are my players whose games have already kicked off: every candidate keeps each
    of them exactly where the current lineup has him (starting in his slot, or on the bench).
    """
    config = config if config is not None else ScoutConfig()
    rng = rng if rng is not None else np.random.default_rng()
    slots = league.starter_slots
    mine, theirs = _find_opponent(matchups, my_roster_id)

    def position(player_id: str) -> str | None:
        player = players.get(player_id)
        return player.position if player else None

    def modeled(player_id: str) -> bool:
        return position(player_id) in MODELED_POSITIONS

    # -- opponent ---------------------------------------------------------------------------
    their_starters = _starters_by_slot(theirs, slots)
    opp_roster: list[RosterCandidate] = []
    opp_unprojected: set[str] = set()
    for slot, player_id in zip(slots, their_starters, strict=True):
        if player_id is None or player_id in unavailable:
            continue
        if modeled(player_id) and player_id not in points:
            opp_unprojected.add(player_id)  # most likely a bye: predicted to be swapped out
            continue
        opp_roster.append(_candidate(player_id, position(player_id), points, residuals, slot))
    for player_id in theirs.bench:
        if modeled(player_id) and player_id in points and player_id not in unavailable:
            opp_roster.append(_candidate(player_id, position(player_id), points, residuals))
    opp_lineup = optimize_lineup(opp_roster, slots, objective="ev").assignments
    set_by_them = {p for p in their_starters if p is not None}
    opp_ids = [a.player_id for a in opp_lineup if a.player_id is not None]
    substitutions = tuple(p for p in opp_ids if p not in set_by_them)
    # every modeled opponent starter has a projection by now; unmodeled ones count as zero on
    # both sides, never sampled
    opp_outcomes = [
        PlayerOutcome(p, points[p], tuple(residuals.get(p, ())))
        if modeled(p)
        else PlayerOutcome(p, 0.0)
        for p in opp_ids
    ]

    # -- me ---------------------------------------------------------------------------------
    my_starters = _starters_by_slot(mine, slots)
    my_roster: list[RosterCandidate] = []
    for player_id in mine.players:
        if player_id in locked and modeled(player_id):
            pinned = slots[my_starters.index(player_id)] if player_id in my_starters else None
            my_roster.append(
                RosterCandidate(
                    player_id,
                    position(player_id) or "?",
                    points.get(player_id, 0.0),
                    tuple(residuals.get(player_id, ())),
                    locked=True,
                    locked_slot=pinned,
                )
            )
        elif modeled(player_id):
            my_roster.append(
                _candidate(
                    player_id,
                    position(player_id),
                    points,
                    residuals,
                    available=player_id not in unavailable,
                )
            )
        elif player_id in my_starters:
            # kept exactly where it is: this package has no projection to judge it by
            slot = slots[my_starters.index(player_id)]
            my_roster.append(_candidate(player_id, position(player_id), {}, {}, slot))
    unmodeled = sorted(
        {p for p in my_starters if p is not None and not modeled(p)}
        | {p for p in opp_ids if not modeled(p)}
    )
    unprojected = sorted(
        {c.player_id for c in my_roster if modeled(c.player_id) and c.player_id not in points}
        | opp_unprojected
    )

    # -- simulate every lineup on the same draws ---------------------------------------------
    column_ids = list(mine.players)
    column_of = {player_id: i for i, player_id in enumerate(column_ids)}
    value = {c.player_id: c.mean if c.available else 0.0 for c in my_roster}

    def outcome(player_id: str) -> PlayerOutcome:
        if not modeled(player_id) or player_id in unavailable:
            return PlayerOutcome(player_id, 0.0)  # can't play, or not modeled: zero, no spread
        return PlayerOutcome(player_id, points.get(player_id, 0.0), residuals.get(player_id, ()))

    columns = sample_columns([outcome(p) for p in column_ids], n, rng)
    opp_totals = sample_totals(opp_outcomes, n, rng)

    def evaluate(
        assignments: Sequence[SlotAssignment], candidate_id: int | None
    ) -> EvaluatedLineup:
        ids = [a.player_id for a in assignments if a.player_id is not None]
        totals = columns[:, [column_of[p] for p in ids]].sum(axis=1)
        low, high = np.percentile(totals, [FLOOR_PERCENTILE, CEILING_PERCENTILE])
        return EvaluatedLineup(
            candidate_id=candidate_id,
            assignments=tuple(assignments),
            expected_points=sum(value.get(p, 0.0) for p in ids),
            win_probability=float(np.count_nonzero(totals > opp_totals)) / n,
            floor=float(low),
            ceiling=float(high),
        )

    pool = [evaluate(assignment, None) for assignment in enumerate_lineups(my_roster, slots)]
    baseline = pool[0]  # enumerate_lineups puts the EV-optimal lineup first
    posture = risk_posture(baseline.win_probability, config)
    ranked = sorted(
        pool,
        key=lambda e: (-_posture_metric(e, posture), -e.win_probability, -e.expected_points),
    )  # stable: the enumeration order breaks any remaining tie
    keep = set(range(min(config.n_candidates, len(ranked))))
    for player_id in sorted(cover):
        starts_in_top = player_id in ranked[0].starters
        flipped = next(
            (i for i, e in enumerate(ranked) if (player_id in e.starters) != starts_in_top), None
        )
        if flipped is not None:
            keep.add(flipped)
    candidates = tuple(
        EvaluatedLineup(i, e.assignments, e.expected_points, e.win_probability, e.floor, e.ceiling)
        for i, e in enumerate(ranked[k] for k in sorted(keep))
    )
    current = evaluate(
        [SlotAssignment(slot, p) for slot, p in zip(slots, my_starters, strict=True)], None
    )

    named = {*column_ids, *opp_ids, *opp_unprojected}
    return ScoutReport(
        league_id=league.league_id,
        week=week,
        my_roster_id=my_roster_id,
        opponent_roster_id=theirs.roster_id,
        posture=posture,
        baseline_win_probability=baseline.win_probability,
        candidates=candidates,
        current=current,
        opponent_lineup=opp_lineup,
        opponent_substitutions=substitutions,
        opponent_expected_points=sum(o.mean for o in opp_outcomes),
        close_calls=close_calls(candidates, config),
        unprojected=tuple(unprojected),
        unmodeled=tuple(unmodeled),
        config=config,
        n=n,
        positions={p: position(p) or "?" for p in named},
    )


def close_calls(
    candidates: Sequence[EvaluatedLineup], config: ScoutConfig
) -> tuple[CloseCall, ...]:
    """Every candidate whose win probability is within ``close_call_gap`` of candidate 0's,
    phrased plainly (the wording is a fixed rule applied to a number, so it's code's job)."""
    if not candidates:
        return ()
    top = candidates[0]
    calls: list[CloseCall] = []
    for other in candidates[1:]:
        assert other.candidate_id is not None
        gap = top.win_probability - other.win_probability
        points_apart = abs(gap) * 100
        both = f"{top.win_probability:.1%} vs {other.win_probability:.1%}"
        if abs(gap) < config.toss_up_gap:
            calls.append(
                CloseCall(
                    other.candidate_id,
                    gap,
                    "toss_up",
                    f"Toss-up: lineups 0 and {other.candidate_id} are {points_apart:.1f} "
                    f"percentage points apart in win probability ({both}). The simulation "
                    "can't meaningfully separate them.",
                )
            )
        elif abs(gap) < config.close_call_gap:
            calls.append(
                CloseCall(
                    other.candidate_id,
                    gap,
                    "close",
                    f"Close call: lineups 0 and {other.candidate_id} are {points_apart:.1f} "
                    f"percentage points apart in win probability ({both}).",
                )
            )
    return tuple(calls)


def _posture_metric(lineup: EvaluatedLineup, posture: Posture) -> float:
    if posture == "floor":
        return lineup.floor
    if posture == "ceiling":
        return lineup.ceiling
    return lineup.expected_points


def _candidate(
    player_id: str,
    position: str | None,
    points: Mapping[str, float],
    residuals: Mapping[str, Sequence[float]],
    locked_slot: str | None = None,
    *,
    available: bool = True,
) -> RosterCandidate:
    """A roster candidate; ``locked_slot`` pins it there (an opponent's own choice, kept)."""
    return RosterCandidate(
        player_id,
        position or "?",
        points.get(player_id, 0.0),
        tuple(residuals.get(player_id, ())),
        available=available,
        locked=locked_slot is not None,
        locked_slot=locked_slot,
    )


def _find_opponent(matchups: Sequence[Matchup], my_roster_id: int) -> tuple[Matchup, Matchup]:
    mine = next((m for m in matchups if m.roster_id == my_roster_id), None)
    if mine is None:
        raise ScoutError(f"roster {my_roster_id} has no matchup entry this week")
    if mine.matchup_id is None:
        raise ScoutError(f"roster {my_roster_id} has no opponent this week")
    opponents = [
        m for m in matchups if m.matchup_id == mine.matchup_id and m.roster_id != my_roster_id
    ]
    if len(opponents) != 1:
        raise ScoutError(
            f"matchup {mine.matchup_id} should pair roster {my_roster_id} with exactly one "
            f"opponent, found {len(opponents)}"
        )
    return mine, opponents[0]


def _starters_by_slot(matchup: Matchup, slots: Sequence[str]) -> list[str | None]:
    """``matchup.starters`` lined up with ``slots`` (Sleeper orders them the same way), with
    Sleeper's empty-slot markers as None. No starters at all means nothing set yet."""
    if not matchup.starters:
        return [None] * len(slots)
    if len(matchup.starters) != len(slots):
        raise ScoutError(
            f"roster {matchup.roster_id} has {len(matchup.starters)} starters for "
            f"{len(slots)} starting slots"
        )
    return [None if p in EMPTY_SLOTS else p for p in matchup.starters]
