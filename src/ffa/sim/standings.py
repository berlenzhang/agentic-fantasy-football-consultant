"""Standings from Sleeper's roster records, and what changed in the playoff race.

Ranked by record (wins, with a tie worth half a win), then points for. That is a common
tiebreaker, not a verified copy of every league's: Sleeper's API doesn't expose a league's
tiebreak rule, so two teams with the same record may be ordered differently in the app.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ffa.sleeper.models import Roster


@dataclass(frozen=True)
class Standing:
    rank: int
    roster_id: int
    name: str
    wins: int
    losses: int
    ties: int
    points_for: float

    @property
    def record(self) -> str:
        return f"{self.wins}-{self.losses}" + (f"-{self.ties}" if self.ties else "")


def standings(rosters: Sequence[Roster], names: Mapping[int, str]) -> list[Standing]:
    def key(r: Roster) -> tuple[float, float, int]:
        s = r.settings
        return (-(s.wins + s.ties / 2), -(s.fpts + s.fpts_decimal / 100), r.roster_id)

    return [
        Standing(
            rank,
            r.roster_id,
            names.get(r.roster_id, f"Team {r.roster_id}"),
            r.settings.wins,
            r.settings.losses,
            r.settings.ties,
            r.settings.fpts + r.settings.fpts_decimal / 100,
        )
        for rank, r in enumerate(sorted(rosters, key=key), start=1)
    ]


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def games_back(me: Standing, target: Standing) -> float:
    return ((target.wins - me.wins) + (me.losses - target.losses)) / 2


def race_changes(
    before: Sequence[Standing],
    after: Sequence[Standing],
    my_roster_id: int,
    playoff_teams: int | None,
) -> list[str]:
    """What moved between two standings, from my point of view: my rank, my side of the playoff
    line, and who crossed it. Empty when neither my rank nor the playoff field changed."""
    was = {s.roster_id: s for s in before}
    now = {s.roster_id: s for s in after}
    if my_roster_id not in was or my_roster_id not in now:
        return []
    me_before, me_after = was[my_roster_id], now[my_roster_id]
    field_before = {s.roster_id for s in before if playoff_teams and s.rank <= playoff_teams}
    field_after = {s.roster_id for s in after if playoff_teams and s.rank <= playoff_teams}
    if me_before.rank == me_after.rank and field_before == field_after:
        return []

    lines = []
    if me_after.rank != me_before.rank:
        verb = "moved up" if me_after.rank < me_before.rank else "dropped"
        lines.append(
            f"You {verb} from {_ordinal(me_before.rank)} to {_ordinal(me_after.rank)} "
            f"({me_after.record}, {me_after.points_for:.2f} points for)."
        )
    if playoff_teams:
        inside_before = my_roster_id in field_before
        inside_after = my_roster_id in field_after
        if inside_after and not inside_before:
            lines.append(f"You're now in a playoff spot (top {playoff_teams}).")
        elif inside_before and not inside_after:
            lines.append(f"You've fallen out of the playoff spots (top {playoff_teams}).")
        if not inside_after:
            line = next(s for s in after if s.rank == playoff_teams)
            lines.append(
                f"{games_back(me_after, line):g} game(s) behind {line.name} "
                f"({line.record}) for the last playoff spot."
            )
        entered = sorted(now[r].name for r in field_after - field_before if r != my_roster_id)
        left = sorted(now[r].name for r in field_before - field_after if r != my_roster_id)
        if entered:
            lines.append(f"Into the playoff spots: {', '.join(entered)}.")
        if left:
            lines.append(f"Out of the playoff spots: {', '.join(left)}.")
    return lines
