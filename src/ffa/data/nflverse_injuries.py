"""The official NFL injury report, via the nflverse open-data project.

Why not nfl.com directly: its terms (section 1.3) forbid systematic retrieval of its data
without written consent, so scraping /injuries is off the table. nflverse publishes weekly
injury data (fields matching the official report) under CC-BY-4.0. Where nflverse gets it,
and whether the NFL consents, is not documented: see docs/news_sources.md, and disable this
source with ``sources.nflverse_injuries: false`` if that is not acceptable to you.

Why the GitHub API: GitHub's robots.txt disallows the usual release-download URL
(``/*/download``), and we honor robots.txt. The REST API serves the same asset through
a documented interface, with a redirect to a signed URL that is followed (and
robots-checked) hop by hop and never cached.

The file has no per-row timestamps, so every item is dated by the asset's ``updated_at``:
"this is the report as of the file's last refresh". Only the newest week in the file is
used, and only its fantasy positions (QB, RB, WR, TE, K): linemen and defenders are not
players this system can match, or that a lineup could use. Rows carry the NFL's ``gsis_id``,
but Sleeper fills that in for only about a fifth of players, so most rows match by name and
team.
"""

import csv
import io
from datetime import datetime

from ffa.data.matching import FANTASY_POSITIONS
from ffa.data.news import PlayerHints, RawNewsItem, SourceError
from ffa.http import HttpClient

SOURCE_NAME = "nfl-injury-report"
REPORT_URL = "https://www.nfl.com/injuries/"  # the human-readable official page, for citation
RELEASE_URL = "https://api.github.com/repos/nflverse/nflverse-data/releases/tags/injuries"
TTL = 60 * 60.0

_PRACTICE = {
    "Full Participation in Practice": "Full",
    "Limited Participation in Practice": "Limited",
    "Did Not Participate In Practice": "Did not participate",
}


class NflverseInjurySource:
    name = SOURCE_NAME

    def __init__(self, http: HttpClient, *, season: int) -> None:
        self._http = http
        self._season = season

    def fetch(self, *, now: datetime) -> list[RawNewsItem]:
        rows, updated = self.fetch_rows()
        if not rows:
            return []
        latest = max(int(r["week"]) for r in rows)
        return [
            report_item(row, updated, now)
            for row in rows
            if int(row["week"]) == latest and row["position"] in FANTASY_POSITIONS
        ]

    def fetch_rows(self) -> tuple[list[dict[str, str]], datetime]:
        """Every row of the season's file (every week so far), and when the file was last
        refreshed. The backtest reads a past week from this; the rows carry no timestamps."""
        release = self._http.get_json(
            RELEASE_URL, headers={"Accept": "application/vnd.github+json"}, ttl=TTL
        )
        wanted = f"injuries_{self._season}.csv"
        asset = next((a for a in release.get("assets", []) if a.get("name") == wanted), None)
        if asset is None:
            raise SourceError(f"nflverse has no {wanted} yet (the season may not have started)")
        updated = datetime.fromisoformat(asset["updated_at"])
        body = self._http.get_bytes(
            asset["url"],
            headers={"Accept": "application/octet-stream"},
            ttl=TTL,
            max_redirects=3,
        )
        return list(csv.DictReader(io.StringIO(body.decode("utf-8-sig")))), updated


def report_item(row: dict[str, str], updated: datetime, now: datetime) -> RawNewsItem:
    name, team, position = row["full_name"], row["team"], row["position"]
    status = row["report_status"]
    game = f"game status {status}" if status else "no game-day designation"
    practice = _PRACTICE.get(row["practice_status"], row["practice_status"] or "not listed")
    injuries = list(
        dict.fromkeys(
            part
            for part in (
                row["report_primary_injury"],
                row["report_secondary_injury"],
                row["practice_primary_injury"],
                row["practice_secondary_injury"],
            )
            if part
        )
    )
    detail = f" ({', '.join(injuries)})" if injuries else ""
    return RawNewsItem(
        source=SOURCE_NAME,
        url=REPORT_URL,
        published_at=updated,
        headline=(
            f"{name} ({team} {position}) - Week {row['week']} injury report: "
            f"{game}; practice: {practice}{detail}"
        ),
        summary=(
            f"Official NFL injury report, week {row['week']}: {game}; practice: {practice}. "
            f"Data via nflverse (CC-BY-4.0)."
        ),
        fetched_at=now,
        hints=PlayerHints(name=name, team=team, position=position, gsis_id=row["gsis_id"] or None),
    )
