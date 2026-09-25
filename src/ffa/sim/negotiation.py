"""The code half of the trade negotiation simulator (prototype; the agent is
``agents/manager_agent.py``, the loop ``jobs/negotiation.py``).

Everything a simulated manager is told is built here, from data: their **persona** (record and
standing, roster needs and surplus from ``sim/trades.py``, and their transaction history from the
watch's ``manager_tendencies``), the **offer from their side** (what they get and give, FantasyCalc
values for each side, and their own rest-of-season lineup-point change — never mine), and the
**counters** they may choose from: my other proposals to the same manager that give them more,
each of which still helps me (every proposal ``generate_proposals`` offers does). A simulated
manager never invents a counter (rule 1: code enumerates, the agent picks).

**Acceptance odds** are code's count over independent runs (:class:`SimTally`). They measure how
often an AI stand-in for that manager took the deal, not a calibrated probability: the tally is
saved each week so it can later be checked against which trades really happened.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from ffa.sim.standings import Standing
from ffa.sim.trades import Proposal, TeamProfile
from ffa.sleeper.models import Player

MAX_COUNTERS = 3

Outcome = Literal["accepted", "countered", "sweetened", "rejected", "failed"]


def _who(players: Mapping[str, Player], pid: str) -> str:
    p = players.get(pid)
    return f"{p.display_name} ({p.position or '?'}, {p.team or 'no team'})" if p else pid


def _names(players: Mapping[str, Player], ids: Sequence[str]) -> str:
    return " and ".join(_who(players, p) for p in ids)


def history_facts(tendencies: Mapping[str, Any]) -> list[str]:
    """A manager's transaction history in plain words, from ``manager_tendencies`` metrics."""
    if not tendencies:
        return ["No transaction history recorded for this manager yet."]
    facts = [
        f"Trades this season: {tendencies.get('trades', 0)} "
        f"(with {len(tendencies.get('trade_partners', []))} different managers).",
        f"Waiver-wire activity: {tendencies.get('activity', 'unknown')} for this league "
        f"({tendencies.get('adds', 0)} adds, {tendencies.get('moves_per_week', 0)} a week).",
    ]
    won, lost = tendencies.get("waiver_claims_won", 0), tendencies.get("waiver_claims_lost", 0)
    if won or lost:
        facts.append(
            f"Waiver claims: {won} won, {lost} lost; FAAB spent {tendencies.get('faab_spent', 0)}, "
            f"biggest bid {tendencies.get('max_bid', 0)}."
        )
    last = tendencies.get("last_move_ms")
    if last:
        facts.append(f"Last roster move: {datetime.fromtimestamp(last / 1000, UTC):%b %-d}.")
    return facts


@dataclass(frozen=True)
class Persona:
    roster_id: int
    name: str
    facts: tuple[str, ...]

    def text(self) -> str:
        return "\n".join([f"You manage {self.name}.", *(f"- {f}" for f in self.facts)])


def persona(
    profile: TeamProfile,
    standing: Standing | None,
    teams: int,
    players: Mapping[str, Player],
    values: Mapping[str, int],
) -> Persona:
    facts = []
    if standing is not None:
        facts.append(f"Record {standing.record}, {standing.rank} of {teams} in the standings.")
    facts.append(
        "Positions where your roster is short of starters: "
        + (", ".join(profile.needs) or "none")
        + "."
    )
    facts.append(
        "Positions where you have a starter-caliber player on the bench: "
        + (", ".join(profile.surplus) or "none")
        + "."
    )
    best = sorted(profile.players, key=lambda p: (-values.get(p, 0), p))[:5]
    if best:
        facts.append(
            "Your most valuable players: " + ", ".join(_who(players, p) for p in best) + "."
        )
    facts += history_facts(profile.tendencies)
    return Persona(profile.roster_id, profile.name, tuple(facts))


def offer_text(proposal: Proposal, players: Mapping[str, Player], my_team: str) -> str:
    """The offer from the partner's side: what they get (my ``give``) and send (my ``get``)."""
    return (
        f"{my_team} offers you {_names(players, proposal.give)} "
        f"for your {_names(players, proposal.get)}. "
        f"FantasyCalc trade values: you would receive {proposal.give_value}, you would send "
        f"{proposal.get_value}. Your projected starting-lineup points for the rest of the season "
        f"would change by {proposal.partner_gain:+.1f}."
    )


def counters(proposal: Proposal, proposals: Sequence[Proposal]) -> list[Proposal]:
    """My other proposals to the same manager that would do more for them, best for them first.
    Every one still helps me, so the simulation treats a counter from this list as a deal."""
    better = [
        p
        for p in proposals
        if p.partner == proposal.partner
        and p.proposal_id != proposal.proposal_id
        and (p.partner_gain, p.give_value - p.get_value)
        > (proposal.partner_gain, proposal.give_value - proposal.get_value)
    ]
    better.sort(key=lambda p: (-p.partner_gain, -(p.give_value - p.get_value), p.proposal_id))
    return better[:MAX_COUNTERS]


@dataclass(frozen=True)
class SimTally:
    proposal_id: int
    partner_name: str
    runs: int
    outcomes: tuple[Outcome, ...]
    counter_ids: tuple[int, ...]  # the proposal each counter (or accepted sweetener) named

    def count(self, outcome: Outcome) -> int:
        return self.outcomes.count(outcome)

    @property
    def completed(self) -> int:
        return self.runs - self.count("failed")

    def phrase(self, proposals: Mapping[int, Proposal], players: Mapping[str, Player]) -> str:
        """Code's wording of the tally (rule 1)."""
        n = self.completed
        if n == 0:
            return "Simulated negotiation couldn't run."
        accepted, countered = self.count("accepted"), self.count("countered")
        sweetened = self.count("sweetened")
        deals = accepted + countered + sweetened
        text = (
            f"Simulated negotiation (prototype, AI stand-in for {self.partner_name}): accepts as "
            f"proposed in {accepted} of {n} runs; a deal in {deals} of {n}"
        )
        if countered or sweetened:
            text += f" ({countered} by their counter, {sweetened} after one sweetener)"
        text += "."
        if self.counter_ids:
            top, times = Counter(self.counter_ids).most_common(1)[0]
            p = proposals.get(top)
            if p is not None:
                text += (
                    f" Most common alternative ({times}x): you send {_names(players, p.give)} "
                    f"for {_names(players, p.get)}."
                )
        failed = self.count("failed")
        if failed:
            text += f" {failed} run(s) failed and aren't counted."
        return text
