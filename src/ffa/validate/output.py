"""The last gate before the Editor: is this recommendation something I can actually do?

``validate/lineup.py`` checks that the Lineup agent chose one of the optimizer's candidates.
This module checks the result against the league as it stands right now, because a candidate
can be a legal lineup on paper and still be impossible or wrong to act on: the Scout doesn't
know byes, whose game has already kicked off, or whether a free agent was just claimed.

Rules (each a :data:`Rule` code on a :class:`Violation`):

* ``not_on_roster``: a starter isn't on my roster (or is parked on my IR/taxi), and isn't being
  added in the same recommendation.
* ``ineligible_slot``: a starter's positions don't fit the slot (Sleeper's ``fantasy_positions``
  count, so a QB/TE can play TE), or the player isn't in Sleeper's player index at all.
* ``on_bye``: a starter's team is on bye this week.
* ``locked``: a player whose game has started is moved — benched, started, or put in a
  different slot. Locked players stay exactly where they are.
* ``free_agent_unavailable``: a player to add is already on a roster in this league.
* ``inactive_without_flag``: a starter is listed Out/IR (or PUP, Sus, or has no NFL team, the
  same "can't play" set the Scout uses) and the recommendation doesn't name him in its explicit
  flag list.
* ``duplicate``: a player fills two slots, or is listed to add twice.
* ``malformed``: the lineup's slots aren't the league's starting slots, in order.
* ``untouchable``: a trade would send away a player on UNTOUCHABLE_PLAYERS
  (:func:`validate_trade`, which also checks both rosters, locks, and duplicates).

:func:`approve_lineup` is how a lineup recommendation reaches the Editor: validate; on a
rejection, log it in the store and give the agent one retry with the rejection message; if that
is rejected too (or the agent fails), fall back to the deterministic best lineup by projected
points (:func:`fallback_lineup`), which is validated as well. Every rejection is logged in the
store's ``output_rejections`` (CLAUDE.md rule 5: per league, per run).
"""

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Literal

from ffa.agents.base import AgentError
from ffa.agents.lineup_agent import AGENT_NAME as LINEUP_AGENT
from ffa.agents.lineup_agent import LineupRecommendation
from ffa.sim.lineup import RosterCandidate, eligible_positions, optimize_lineup
from ffa.sim.scout import UNAVAILABLE_STATUSES
from ffa.sleeper.models import League, Player, Roster
from ffa.sleeper.roster_view import EMPTY_SLOTS
from ffa.store.state import StateStore

log = logging.getLogger(__name__)

Rule = Literal[
    "not_on_roster",
    "ineligible_slot",
    "on_bye",
    "locked",
    "free_agent_unavailable",
    "inactive_without_flag",
    "duplicate",
    "malformed",
    "untouchable",
]


@dataclass(frozen=True)
class Violation:
    rule: Rule
    message: str
    player_id: str | None = None
    slot: str | None = None


class FallbackInvalid(RuntimeError):
    """The deterministic fallback lineup failed validation. It is built to satisfy every rule,
    so this means the league data contradicts itself; nothing is sent rather than a bad lineup."""


@dataclass(frozen=True)
class RosterFacts:
    """What a recommendation is checked against, for one league (rule 5) and one week.

    ``bye_teams`` and ``locked`` (player ids whose games have started) come from whoever has a
    schedule; this package has no schedule source yet, so the caller supplies them.
    """

    league_id: str
    slots: tuple[str, ...]
    roster: Roster  # mine
    rosters: tuple[Roster, ...]  # every roster in the league, mine included
    players: Mapping[str, Player]
    current_starters: tuple[str | None, ...]  # aligned with ``slots``; None is an empty slot
    bye_teams: frozenset[str] = frozenset()
    locked: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if len(self.current_starters) != len(self.slots):
            raise ValueError(
                f"{len(self.current_starters)} current starters for {len(self.slots)} slots"
            )

    @classmethod
    def from_sleeper(
        cls,
        league: League,
        roster: Roster,
        rosters: Sequence[Roster],
        players: Mapping[str, Player],
        *,
        bye_teams: Collection[str] = (),
        locked: Collection[str] = (),
    ) -> "RosterFacts":
        slots = tuple(league.starter_slots)
        starters = [None if p in EMPTY_SLOTS else p for p in roster.starters]
        return cls(
            league_id=league.league_id,
            slots=slots,
            roster=roster,
            rosters=tuple(rosters),
            players=players,
            current_starters=tuple(starters) if starters else (None,) * len(slots),
            bye_teams=frozenset(bye_teams),
            locked=frozenset(locked),
        )


@dataclass(frozen=True)
class ProposedLineup:
    """A lineup recommendation reduced to what can be checked: who goes in which slot, who is
    being added from free agency to make that possible, and which starters were flagged as
    deliberately kept despite an Out/IR-type status."""

    lineup: tuple[tuple[str, str | None], ...]  # (slot, player id or None for empty), in order
    adds: tuple[str, ...] = ()
    flagged: frozenset[str] = frozenset()

    @classmethod
    def from_recommendation(cls, recommendation: LineupRecommendation) -> "ProposedLineup":
        return cls(
            lineup=tuple((p.slot, p.player_id) for p in recommendation.recommended_lineup),
            flagged=frozenset(recommendation.flagged_starters),
        )


def validate_lineup(proposal: ProposedLineup, facts: RosterFacts) -> list[Violation]:
    """Every rule ``proposal`` breaks against ``facts``; empty means it may go to the Editor."""
    violations: list[Violation] = []
    slots = tuple(slot for slot, _ in proposal.lineup)
    if slots != facts.slots:
        violations.append(
            Violation(
                "malformed",
                f"lineup slots {list(slots)} are not the league's "
                f"starting slots {list(facts.slots)}",
            )
        )

    starters = [(slot, pid) for slot, pid in proposal.lineup if pid is not None]
    seen: set[str] = set()
    for slot, pid in starters:
        if pid in seen:
            violations.append(Violation("duplicate", f"{pid} fills more than one slot", pid, slot))
        seen.add(pid)
    if len(set(proposal.adds)) != len(proposal.adds):
        repeated = sorted({p for p in proposal.adds if proposal.adds.count(p) > 1})
        violations.append(Violation("duplicate", f"{repeated} listed to add more than once"))

    violations.extend(_add_violations(proposal, facts))
    for slot, pid in starters:
        violations.extend(_starter_violations(slot, pid, proposal, facts))
    violations.extend(_locked_violations(proposal, facts))
    return violations


def _add_violations(proposal: ProposedLineup, facts: RosterFacts) -> list[Violation]:
    owner = {pid: r.roster_id for r in facts.rosters for pid in r.players}
    out: list[Violation] = []
    for pid in dict.fromkeys(proposal.adds):
        if pid in facts.roster.players:
            out.append(Violation("free_agent_unavailable", f"{pid} is already on your roster", pid))
        elif pid in owner:
            out.append(
                Violation(
                    "free_agent_unavailable",
                    f"{pid} is no longer a free agent: he is on roster {owner[pid]}",
                    pid,
                )
            )
    return out


def _starter_violations(
    slot: str, pid: str, proposal: ProposedLineup, facts: RosterFacts
) -> list[Violation]:
    out: list[Violation] = []
    parked = {*facts.roster.reserve, *facts.roster.taxi}
    if pid in parked:
        out.append(
            Violation(
                "not_on_roster", f"{pid} is on your IR/taxi, not your active roster", pid, slot
            )
        )
    elif pid not in facts.roster.players and pid not in proposal.adds:
        out.append(Violation("not_on_roster", f"{pid} is not on your roster", pid, slot))

    player = facts.players.get(pid)
    if player is None:
        out.append(
            Violation(
                "ineligible_slot", f"{pid} is not a known player; can't check {slot}", pid, slot
            )
        )
        return out
    name = player.display_name
    positions = {p for p in (player.position, *player.fantasy_positions) if p}
    try:
        allowed = eligible_positions(slot)
    except ValueError:
        allowed = frozenset()
    if not positions & allowed:
        out.append(
            Violation(
                "ineligible_slot",
                f"{name} ({'/'.join(sorted(positions)) or 'no position'}) can't play {slot}",
                pid,
                slot,
            )
        )
    if player.team is not None and player.team in facts.bye_teams:
        out.append(Violation("on_bye", f"{name}'s team ({player.team}) is on bye", pid, slot))
    status = _cannot_play(player)
    if status is not None and pid not in proposal.flagged:
        out.append(
            Violation(
                "inactive_without_flag",
                f"{name} is {status} but starts at {slot} without an explicit flag",
                pid,
                slot,
            )
        )
    return out


def _locked_violations(proposal: ProposedLineup, facts: RosterFacts) -> list[Violation]:
    before = {
        pid: slot
        for slot, pid in zip(facts.slots, facts.current_starters, strict=True)
        if pid is not None
    }
    after = {pid: slot for slot, pid in proposal.lineup if pid is not None}
    out: list[Violation] = []
    for pid in sorted(facts.locked & {*facts.roster.players, *before, *after}):
        was, now = before.get(pid), after.get(pid)
        if was == now:
            continue
        where = f"in {was}" if was is not None else "on the bench"
        out.append(
            Violation("locked", f"{pid}'s game has started: he must stay {where}", pid, now or was)
        )
    return out


def validate_claim(add: str, drop: str | None, facts: RosterFacts) -> list[Violation]:
    """A waiver claim (add a free agent, drop one of mine) checked by the same rules as a
    lineup: the add must still be a free agent, the drop on my roster and not locked."""
    violations: list[Violation] = []
    if add == drop:
        violations.append(Violation("duplicate", f"{add} is both the add and the drop", add))
    if add not in facts.players:
        violations.append(Violation("free_agent_unavailable", f"{add} is not a known player", add))
    violations.extend(_add_violations(ProposedLineup(lineup=(), adds=(add,)), facts))
    if drop is not None:
        if drop not in facts.roster.players:
            violations.append(Violation("not_on_roster", f"{drop} is not on your roster", drop))
        if drop in facts.locked:
            violations.append(
                Violation("locked", f"{drop}'s game has started: he can't be dropped yet", drop)
            )
    return violations


def validate_trade(
    give: Sequence[str],
    get: Sequence[str],
    partner: Roster,
    facts: RosterFacts,
    untouchable: Collection[str],
) -> list[Violation]:
    """A trade proposal: I send ``give`` (mine, never an untouchable), I get ``get`` (theirs);
    nobody locked, nobody twice, and something on both sides."""
    violations: list[Violation] = []
    if not give or not get:
        violations.append(Violation("malformed", "a trade needs a player on each side"))
    both = [*give, *get]
    for pid in sorted({p for p in both if both.count(p) > 1}):
        violations.append(Violation("duplicate", f"{pid} appears more than once", pid))
    for pid in give:
        if pid in untouchable:
            violations.append(Violation("untouchable", f"{pid} is on your untouchable list", pid))
        if pid not in facts.roster.players:
            violations.append(Violation("not_on_roster", f"{pid} is not on your roster", pid))
    for pid in get:
        if pid not in partner.players:
            violations.append(
                Violation("not_on_roster", f"{pid} is not on roster {partner.roster_id}", pid)
            )
    for pid in both:
        if pid in facts.locked:
            violations.append(Violation("locked", f"{pid}'s game has started", pid))
    return violations


def _cannot_play(player: Player) -> str | None:
    if player.team is None:
        return "without an NFL team"
    if player.injury_status in UNAVAILABLE_STATUSES:
        return f"listed {player.injury_status}"
    return None


def describe(violations: Sequence[Violation]) -> str:
    """The rejection message an agent's retry is shown."""
    return "\n".join(f"- [{v.rule}] {v.message}" for v in violations)


# -- fallback -------------------------------------------------------------------------------


def fallback_lineup(facts: RosterFacts, points: Mapping[str, float]) -> ProposedLineup:
    """The best lineup by projected points (``points``: already scored, from an external
    projection — rule 2) that every rule above allows, built without any agent.

    Locked players stay exactly where they are (a locked starter who is now listed Out is kept,
    and flagged, since he can't be moved). Nobody on bye, Out/IR-type, on IR/taxi, or unknown to
    Sleeper's index is started. Ties — including every player without a projection, such as a
    defense or kicker — go to whoever is already starting, so an unprojected slot keeps its
    current starter rather than switching arbitrarily.
    """
    current = {
        pid: slot
        for slot, pid in zip(facts.slots, facts.current_starters, strict=True)
        if pid is not None
    }
    parked = {*facts.roster.reserve, *facts.roster.taxi}
    order = [p for p in facts.current_starters if p is not None]
    order += [p for p in facts.roster.players if p not in current]

    candidates: list[RosterCandidate] = []
    flagged: list[str] = []
    for pid in dict.fromkeys(order):
        player = facts.players.get(pid)
        if player is None or pid not in facts.roster.players:
            continue
        position = player.position or "?"
        if pid in facts.locked:
            slot = current.get(pid)
            candidates.append(
                RosterCandidate(pid, position, points.get(pid, 0.0), locked=True, locked_slot=slot)
            )
            if slot is not None and _cannot_play(player) is not None:
                flagged.append(pid)
            continue
        playable = (
            pid not in parked
            and _cannot_play(player) is None
            and player.team not in facts.bye_teams
        )
        candidates.append(RosterCandidate(pid, position, points.get(pid, 0.0), available=playable))
    assignment = optimize_lineup(candidates, facts.slots, objective="ev")
    return ProposedLineup(
        lineup=tuple((a.slot, a.player_id) for a in assignment.assignments),
        flagged=frozenset(flagged),
    )


# -- the gate -------------------------------------------------------------------------------


@dataclass(frozen=True)
class ApprovedLineup:
    """A lineup that passed :func:`validate_lineup` — the only lineup shape meant for the
    Editor. ``source`` says whether it is the agent's recommendation or the fallback."""

    league_id: str
    week: int
    lineup: tuple[tuple[str, str | None], ...]
    source: Literal["agent", "fallback"]
    flagged: frozenset[str]
    recommendation: LineupRecommendation | None  # the agent's, when source == "agent"
    rejections: tuple[str, ...] = ()  # each rejected attempt's message, in order
    note: str | None = None  # why the fallback was used, in plain words


def approve_lineup(
    facts: RosterFacts,
    *,
    week: int,
    points: Mapping[str, float],
    recommend: Callable[[str | None], LineupRecommendation],
    store: StateStore,
    run_id: str,
    agent: str = LINEUP_AGENT,
) -> ApprovedLineup:
    """Get a lineup recommendation past :func:`validate_lineup`, or fall back.

    ``recommend(feedback)`` produces the agent's recommendation — ``feedback`` is None the
    first time and the rejection message on the one retry (for example
    ``lambda fb: recommend_lineup(..., feedback=fb)``). No retry is attempted when the first
    recommendation didn't come from a model (``agent_called`` false: nothing was asked, so
    asking again can't change the answer); that goes straight to the fallback. Raises
    :class:`FallbackInvalid` only if the fallback itself fails validation.
    """
    rejections: list[str] = []
    feedback: str | None = None
    for attempt in (1, 2):
        try:
            recommendation = recommend(feedback)
        except AgentError as exc:
            log.warning("%s: %s failed on attempt %d: %s", facts.league_id, agent, attempt, exc)
            return _fallback(facts, week, points, rejections, f"The {agent} agent failed: {exc}")

        proposal = ProposedLineup.from_recommendation(recommendation)
        violations = validate_lineup(proposal, facts)
        if not violations:
            return ApprovedLineup(
                league_id=facts.league_id,
                week=week,
                lineup=proposal.lineup,
                source="agent",
                flagged=proposal.flagged,
                recommendation=recommendation,
                rejections=tuple(rejections),
            )

        feedback = describe(violations)
        rejections.append(feedback)
        store.log_rejection(
            league_id=facts.league_id,
            run_id=run_id,
            agent=agent,
            attempt=attempt,
            payload=recommendation.model_dump(mode="json"),
            violations=[asdict(v) for v in violations],
        )
        log.warning(
            "%s: %s recommendation rejected (attempt %d):\n%s",
            facts.league_id,
            agent,
            attempt,
            feedback,
        )
        if not recommendation.agent_called:
            break
    return _fallback(
        facts,
        week,
        points,
        rejections,
        f"The {agent} agent's recommendation was rejected by output validation.",
    )


def _fallback(
    facts: RosterFacts,
    week: int,
    points: Mapping[str, float],
    rejections: list[str],
    note: str,
) -> ApprovedLineup:
    proposal = fallback_lineup(facts, points)
    violations = validate_lineup(proposal, facts)
    if violations:
        raise FallbackInvalid(
            f"{facts.league_id}: fallback lineup is invalid:\n{describe(violations)}"
        )
    return ApprovedLineup(
        league_id=facts.league_id,
        week=week,
        lineup=proposal.lineup,
        source="fallback",
        flagged=proposal.flagged,
        recommendation=None,
        rejections=tuple(rejections),
        note=f"{note} Showing the best lineup by projected points instead.",
    )
