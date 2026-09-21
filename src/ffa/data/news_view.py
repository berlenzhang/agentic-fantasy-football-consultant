"""Pick the news that touches a roster, and lay it out for reading.

Pure functions: no fetching, no matching. Headlines, summaries, and links are shown as
published, always with the source named (some publishers require that).
"""

import textwrap
from collections.abc import Collection, Iterable, Mapping
from datetime import datetime, timedelta, tzinfo

from ffa.data.news import NewsItem
from ffa.sleeper.models import Player
from ffa.sleeper.roster_view import injury_text


def items_touching(
    items: Iterable[NewsItem], roster_ids: Collection[str], *, now: datetime, hours: float
) -> list[NewsItem]:
    """Items about a rostered player that were published within the last ``hours``."""
    cutoff = now - timedelta(hours=hours)
    return [i for i in items if i.player_id in roster_ids and i.published_at >= cutoff]


def render_news(
    items: Iterable[NewsItem],
    players: Mapping[str, Player],
    *,
    tz: tzinfo,
    summaries: bool = False,
) -> str:
    """Items grouped by player (most recently updated player first), newest item first."""
    by_player: dict[str, list[NewsItem]] = {}
    for item in sorted(items, key=lambda i: i.published_at, reverse=True):
        by_player.setdefault(item.player_id, []).append(item)
    if not by_player:
        return "  (nothing in this window)"

    blocks: list[str] = []
    for pid, player_items in by_player.items():
        player = players.get(pid)
        lines = [_player_line(pid, player)]
        for item in player_items:
            when = item.published_at.astimezone(tz).strftime("%a %b %d %H:%M %Z")
            source = item.source.removeprefix("rss:")
            lines.append(f"    {when} · {source} · confidence {item.confidence:.2f} ({item.match})")
            lines.append(f"    {item.headline}")
            if summaries and item.summary:
                lines += textwrap.wrap(
                    item.summary, width=96, initial_indent="      ", subsequent_indent="      "
                )
            lines.append(f"    {item.url}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _player_line(pid: str, player: Player | None) -> str:
    if player is None:
        return f"  Unknown player {pid}"
    injury = injury_text(player)
    status = f"  [{injury}]" if injury != "-" else ""
    return f"  {player.display_name} ({player.position or '?'}, {player.team or '-'}){status}"
