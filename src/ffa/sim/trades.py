"""Trade proposals, generated and scored entirely in code (CLAUDE.md rule 1).

**Needs and surplus**, per team and position, from rest-of-season rates (the waiver season model;
rule 2: imported projections only). The league's **starter line** at a position is the rate of
its (teams x starting slots)-th best rostered player there — the level a starter needs to reach.
A team *needs* a position when it has fewer starter-caliber players there than it starts, and has
*surplus* when it has more (a starter-caliber player on its bench). Flex slots aren't counted: a
stated simplification. **Partners** are teams with surplus where I need help — best of all when I
also have surplus where they need it (complementary).

**Proposals**: ``one_for_one``, ``positional_swap`` (a 1-for-1 across positions that fills a need
on both sides), ``two_for_one`` (I send two for one: consolidation) and ``one_for_two`` (I send one
for two: depth). I never send an untouchable player, or one FantasyCalc has no value for.

**Scores**:

* ``fairness`` — the smaller side's FantasyCalc value over the larger's (1.0 is even); a proposal
  below :data:`FAIR_RATIO` isn't offered. Multi-player sides are plain sums: FantasyCalc's own
  calculator adjusts for consolidation in a way it doesn't document, and this doesn't try to.
* ``my_gain`` / ``partner_gain`` — rest-of-season projected lineup points after the trade minus
  before, for each team (a team receiving more players than it sends drops its least valuable).
* ``win_before`` / ``win_after`` — this week's win probability, when weekly projections exist.

Offered only when ``my_gain`` is positive; ranked by :func:`composite` (my gain, plus half the
partner's when positive: a trade that helps both is likelier to happen).
"""

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any, Literal

from ffa.data.fantasycalc import TradeValue
from ffa.sim.scout import MODELED_POSITIONS
from ffa.sim.waivers import SeasonModel, WeekModel
from ffa.sleeper.models import Player, Roster

ProposalKind = Literal["one_for_one", "positional_swap", "two_for_one", "one_for_two"]

FAIR_RATIO = 0.80
GIVE_POOL = 6  # my most valuable tradeable players considered
GET_POOL = 5  # a partner's most valuable players at the positions I need


def resolve_untouchables(
    raw: str, players: Mapping[str, Player]
) -> tuple[frozenset[str], tuple[str, ...]]:
    """``(player ids, entries that matched nobody)`` from ``UNTOUCHABLE_PLAYERS``. An id is
    taken as given; a name matches every player with that full name (case-insensitive), so an
    ambiguous name protects them all rather than guessing."""
    ids: set[str] = set()
    unresolved: list[str] = []
    by_name: dict[str, list[str]] = defaultdict(list)
    for pid, player in players.items():
        by_name[player.display_name.casefold()].append(pid)
    for entry in (e.strip() for e in raw.split(",")):
        if not entry:
            continue
        if entry in players:
            ids.add(entry)
        elif by_name.get(entry.casefold()):
            ids.update(by_name[entry.casefold()])
        else:
            unresolved.append(entry)
    return frozenset(ids), tuple(unresolved)


@dataclass(frozen=True)
class TeamProfile:
    roster_id: int
    name: str
    players: tuple[str, ...]
    needs: tuple[str, ...]
    surplus: tuple[str, ...]
    tendencies: Mapping[str, Any]


def starter_lines(
    rosters: Sequence[Roster], season: SeasonModel, slots: Sequence[str]
) -> dict[str, float]:
    """The rate a player needs to be starter-caliber at each strict position in this league."""
    strict = {p: slots.count(p) for p in MODELED_POSITIONS if slots.count(p)}
    lines = {}
    for position, count in strict.items():
        rates = sorted(
            (
                season.rate.get(p, 0.0)
                for r in rosters
                for p in r.players
                if season.positions.get(p) == position
            ),
            reverse=True,
        )
        k = count * len(rosters)
        # fewer rostered players than the league starts: everyone rostered is starter-caliber
        lines[position] = rates[min(k, len(rates)) - 1] if rates else 0.0
    return lines


def team_profiles(
    rosters: Sequence[Roster],
    season: SeasonModel,
    slots: Sequence[str],
    names: Mapping[int, str],
    tendencies: Mapping[int, Mapping[str, Any]],
) -> dict[int, TeamProfile]:
    lines = starter_lines(rosters, season, slots)
    profiles = {}
    for roster in rosters:
        active = tuple(p for p in roster.players if p not in {*roster.reserve, *roster.taxi})
        needs, surplus = [], []
        for position, line in sorted(lines.items()):
            caliber = sum(
                1
                for p in active
                if season.positions.get(p) == position
                and season.rate.get(p, 0.0) >= line
                and season.rate.get(p, 0.0) > 0
            )
            if caliber < slots.count(position):
                needs.append(position)
            elif caliber > slots.count(position):
                surplus.append(position)
        profiles[roster.roster_id] = TeamProfile(
            roster.roster_id,
            names.get(roster.roster_id, f"Team {roster.roster_id}"),
            active,
            tuple(needs),
            tuple(surplus),
            tendencies.get(roster.roster_id, {}),
        )
    return profiles


def complementarity(me: TeamProfile, them: TeamProfile) -> int:
    """2: each has surplus where the other needs help; 1: only they help me; 0: neither."""
    they_help = bool(set(them.surplus) & set(me.needs))
    i_help = bool(set(me.surplus) & set(them.needs))
    return 2 if they_help and i_help else 1 if they_help else 0


@dataclass(frozen=True)
class Proposal:
    proposal_id: int
    kind: ProposalKind
    partner: int  # roster id
    partner_name: str
    give: tuple[str, ...]
    get: tuple[str, ...]
    give_value: int
    get_value: int
    my_gain: float
    partner_gain: float
    complementary: int
    win_before: float | None = None
    win_after: float | None = None

    @property
    def fairness(self) -> float:
        high = max(self.give_value, self.get_value)
        return min(self.give_value, self.get_value) / high if high else 0.0


def composite(p: Proposal) -> float:
    return p.my_gain + 0.5 * max(p.partner_gain, 0.0)


class _Evaluator:
    """Season points for a roster after a trade, cached by the resulting roster."""

    def __init__(self, season: SeasonModel, values: Mapping[str, TradeValue]) -> None:
        self.season = season
        self.values = values
        self._points: dict[frozenset[str], float] = {}

    def points(self, roster: Collection[str]) -> float:
        key = frozenset(roster)
        if key not in self._points:
            self._points[key] = self.season.points(list(key))
        return self._points[key]

    def after(self, roster: Sequence[str], out: Sequence[str], into: Sequence[str]) -> list[str]:
        """The roster after sending ``out`` and receiving ``into``; a net gain of players drops
        the least valuable ones (by trade value, then rate) that weren't just received."""
        result = [p for p in roster if p not in out] + list(into)
        extra = len(into) - len(out)
        if extra > 0:
            droppable = sorted(
                (p for p in result if p not in into),
                key=lambda p: (self._value(p), self.season.rate.get(p, 0.0), p),
            )
            result = [p for p in result if p not in droppable[:extra]]
        return result

    def _value(self, pid: str) -> int:
        entry = self.values.get(pid)
        return entry.value if entry else 0


def generate_proposals(
    me: TeamProfile,
    profiles: Mapping[int, TeamProfile],
    *,
    season: SeasonModel,
    values: Mapping[str, TradeValue],
    untouchable: Collection[str],
    week: WeekModel | None = None,
    limit: int = 10,
) -> list[Proposal]:
    """The best ``limit`` proposals across all partners, best first, ids 0..n-1."""
    ev = _Evaluator(season, values)

    def value(pid: str) -> int:
        entry = values.get(pid)
        return entry.value if entry else 0

    my_base = ev.points(me.players)
    tradeable = sorted(
        (p for p in me.players if p not in untouchable and value(p) > 0),
        key=lambda p: (-value(p), p),
    )[:GIVE_POOL]
    win_before = week.win_probability(me.players) if week is not None else None

    found: list[Proposal] = []
    for them in profiles.values():
        if them.roster_id == me.roster_id:
            continue
        fit = complementarity(me, them)
        if fit == 0:
            continue
        their_base = ev.points(them.players)
        wanted = [p for p in them.players if season.positions.get(p) in me.needs and value(p) > 0]
        gets = sorted(wanted, key=lambda p: (-value(p), p))[:GET_POOL]
        shapes: list[tuple[ProposalKind, tuple[str, ...], tuple[str, ...]]] = []
        for g in tradeable:
            for r in gets:
                swap = (
                    season.positions.get(g) != season.positions.get(r)
                    and season.positions.get(g) in them.needs
                )
                shapes.append(("positional_swap" if swap else "one_for_one", (g,), (r,)))
        for pair in combinations(tradeable, 2):
            for r in gets:
                if value(r) >= max(value(p) for p in pair):
                    shapes.append(("two_for_one", pair, (r,)))
        for g in tradeable:
            for pair in combinations(gets, 2):
                if value(g) >= max(value(p) for p in pair):
                    shapes.append(("one_for_two", (g,), pair))

        for kind, sent, received in shapes:
            give_value = sum(value(p) for p in sent)
            get_value = sum(value(p) for p in received)
            if min(give_value, get_value) < FAIR_RATIO * max(give_value, get_value):
                continue
            mine_after = ev.after(me.players, sent, received)
            my_gain = ev.points(mine_after) - my_base
            if my_gain <= 0:
                continue
            partner_gain = ev.points(ev.after(them.players, received, sent)) - their_base
            found.append(
                Proposal(
                    0,
                    kind,
                    them.roster_id,
                    them.name,
                    sent,
                    received,
                    give_value,
                    get_value,
                    round(my_gain, 1),
                    round(partner_gain, 1),
                    fit,
                    win_before,
                    week.win_probability(mine_after) if week is not None else None,
                )
            )
    found.sort(key=lambda p: (-composite(p), -p.fairness, p.partner, p.give, p.get))
    return [replace(p, proposal_id=i) for i, p in enumerate(found[:limit])]
