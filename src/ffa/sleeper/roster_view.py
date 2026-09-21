"""Turn a roster's player ids into display rows: slot, position, team, injury.

Pure lookup and layout, no scoring or rules. A starter's slot comes from pairing
``roster.starters`` with the league's starting positions in order, which is how
Sleeper lays out a lineup.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from ffa.sleeper.models import League, Player, Roster

Section = Literal["starter", "bench", "reserve", "taxi"]

# A lineup slot with nobody in it. Sleeper does not document its placeholder, so
# both an empty string and "0" are treated as empty.
_EMPTY_SLOTS = frozenset({"", "0"})


@dataclass(frozen=True)
class RosterEntry:
    section: Section
    slot: str  # QB/RB/FLEX/... for starters; BN, IR, or TAXI otherwise
    player_id: str
    name: str
    position: str
    team: str
    injury: str


def injury_text(player: Player) -> str:
    """Sleeper's injury status, with the body part when it gives one; ``-`` if none."""
    if not player.injury_status:
        return "-"
    if player.injury_body_part:
        return f"{player.injury_status} ({player.injury_body_part})"
    return player.injury_status


def _entry(
    section: Section, slot: str, player_id: str, players: Mapping[str, Player]
) -> RosterEntry:
    if player_id in _EMPTY_SLOTS:
        return RosterEntry(section, slot, player_id, "(empty)", "-", "-", "-")
    player = players.get(player_id)
    if player is None:
        return RosterEntry(section, slot, player_id, f"Unknown player {player_id}", "?", "?", "?")
    return RosterEntry(
        section,
        slot,
        player_id,
        player.display_name,
        player.position or "?",
        player.team or "-",
        injury_text(player),
    )


def build_roster_view(
    league: League, roster: Roster, players: Mapping[str, Player]
) -> list[RosterEntry]:
    """Rows for starters (in lineup order), then bench, IR, and taxi squad."""
    slots = league.starter_slots
    rows = [
        _entry("starter", slots[i] if i < len(slots) else "?", pid, players)
        for i, pid in enumerate(roster.starters)
    ]
    rows += [_entry("bench", "BN", pid, players) for pid in roster.bench]
    rows += [_entry("reserve", "IR", pid, players) for pid in roster.reserve]
    rows += [_entry("taxi", "TAXI", pid, players) for pid in roster.taxi]
    return rows


def render_roster(rows: list[RosterEntry]) -> str:
    """Plain-text table grouped by section, columns aligned across sections."""
    if not rows:
        return "  (no players)"
    name_w = max(len(r.name) for r in rows)
    team_w = max(len(r.team) for r in rows)
    titles: dict[Section, str] = {
        "starter": "STARTERS",
        "bench": "BENCH",
        "reserve": "INJURED RESERVE",
        "taxi": "TAXI SQUAD",
    }
    lines: list[str] = []
    for section, title in titles.items():
        section_rows = [r for r in rows if r.section == section]
        if not section_rows:
            continue
        if lines:
            lines.append("")
        lines.append(title)
        lines.append(f"  {'Slot':<6} {'Player':<{name_w}}  {'Pos':<4} {'Team':<{team_w}}  Injury")
        lines += [
            f"  {r.slot:<6} {r.name:<{name_w}}  {r.position:<4} {r.team:<{team_w}}  {r.injury}"
            for r in section_rows
        ]
    return "\n".join(lines)
