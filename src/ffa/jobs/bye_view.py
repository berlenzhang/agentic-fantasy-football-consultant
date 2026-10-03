"""The bye grid as text: players down the side, weeks across, and what each week costs."""

from collections.abc import Mapping

from ffa.sim.byes import ByeGrid, Cell
from ffa.sleeper.models import Player

_NAME_WIDTH = 26
_COL = 6


def _glyph(cell: Cell) -> str:
    if cell.status == "ok":
        return "·"
    if cell.status == "bye":
        return "BYE"
    if cell.status == "out":
        return cell.note or "OUT"
    if cell.status == "flagged":
        return cell.note[:1]  # Q, D
    return "FA"


def render_grid(grid: ByeGrid, players: Mapping[str, Player]) -> str:
    """A fixed-width table. Cells: · available, BYE, IR/PUP/Sus/Out, Q/D (marked but
    available), FA (no NFL team). Footer rows: unfillable slots, projected points short of full
    strength, and flags (ovN: N starters on bye together; inj: a bye on an injured player)."""
    weeks = [r.week for r in grid.rows]
    lines = ["".ljust(_NAME_WIDTH) + "".join(f"W{w}".rjust(_COL) for w in weeks)]
    for pid in grid.players:
        player = players.get(pid)
        label = f"{grid.positions.get(pid, '?'):<4}{player.display_name if player else pid}"
        cells = "".join(_glyph(r.cells[pid]).rjust(_COL) for r in grid.rows)
        lines.append(label[: _NAME_WIDTH - 1].ljust(_NAME_WIDTH) + cells)
    lines.append("-" * (_NAME_WIDTH + _COL * len(weeks)))
    lines.append(
        "Empty slots".ljust(_NAME_WIDTH)
        + "".join(
            (str(len(r.empty_slots)) if r.empty_slots else "-").rjust(_COL) for r in grid.rows
        )
    )
    if grid.has_projections:
        lines.append(
            "Pts short".ljust(_NAME_WIDTH)
            + "".join(f"{r.points_lost or 0:.1f}".rjust(_COL) for r in grid.rows)
        )
    flags = []
    for r in grid.rows:
        marks = ([f"ov{len(r.overlap)}"] if r.overlap else []) + (["inj"] if r.injured_byes else [])
        flags.append("+".join(marks) or "-")
    lines.append("Flags".ljust(_NAME_WIDTH) + "".join(f.rjust(_COL) for f in flags))
    return "\n".join(lines)
