"""Re-record the Sleeper test fixtures from the live API. Run by hand, never in tests.

    uv run python scripts/record_fixtures.py

Records the public example league from Sleeper's own docs, trims it to a handful of
rosters, and replaces real people's identifiers (user ids, names, team names, avatars,
player nicknames) with placeholders. Output goes to tests/fixtures/sleeper/, one file
per endpoint path: ``/league/123/rosters`` is stored as ``league__123__rosters.json``.

One fixture is composed rather than recorded: the example user has no leagues, so
``/user/<id>/leagues/nfl/<season>`` serves the recorded league wrapped in a list,
which is the shape the docs give for that endpoint.
"""

import json
from pathlib import Path
from typing import Any

from ffa.http import HttpClient
from ffa.sleeper.client import BASE_URL, MIN_REQUEST_INTERVAL

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "sleeper"
USERNAME = "sleeperuser"
LEAGUE_ID = "289646328504385536"  # the example league in https://docs.sleeper.com
KEPT_MATCHUPS = 2  # matchup pairs (four teams) to keep

PLAYER_KEYS = [
    "player_id",
    "first_name",
    "last_name",
    "full_name",
    "position",
    "fantasy_positions",
    "team",
    "status",
    "active",
    "injury_status",
    "injury_body_part",
    "injury_notes",
    "depth_chart_position",
    "depth_chart_order",
    "number",
    "age",
    "years_exp",
    "search_rank",
    "gsis_id",
    "news_updated",
]
LEAGUE_KEYS = [
    "league_id",
    "name",
    "season",
    "status",
    "sport",
    "season_type",
    "total_rosters",
    "previous_league_id",
    "draft_id",
    "settings",
    "scoring_settings",
    "roster_positions",
]


def pick(source: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    return {k: source[k] for k in keys if k in source}


def write(path: str, data: Any) -> None:
    name = path.strip("/").replace("/", "__") + ".json"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"  wrote {name}")


def main() -> None:
    aliases: dict[str, str] = {}

    def alias(user_id: str | None) -> str | None:
        if user_id is None:
            return None
        return aliases.setdefault(user_id, f"{len(aliases) + 1}".rjust(18, "0"))

    league_path = f"/league/{LEAGUE_ID}"
    with HttpClient(BASE_URL, min_interval=MIN_REQUEST_INTERVAL) as http:
        user = pick(http.get_json(f"/user/{USERNAME}"), ["user_id", "username", "display_name"])
        write(f"/user/{USERNAME}", user)
        write("/state/nfl", http.get_json("/state/nfl"))

        league = pick(http.get_json(league_path), LEAGUE_KEYS)
        write(league_path, league)
        write(f"/user/{user['user_id']}/leagues/nfl/{league['season']}", [league])

        matchups = http.get_json(f"{league_path}/matchups/1")
        keep_ids = list(dict.fromkeys(m["matchup_id"] for m in matchups))[:KEPT_MATCHUPS]
        matchups = [m for m in matchups if m["matchup_id"] in keep_ids]
        keep_rosters = {m["roster_id"] for m in matchups}
        write(f"{league_path}/matchups/1", matchups)

        rosters = [
            r for r in http.get_json(f"{league_path}/rosters") if r["roster_id"] in keep_rosters
        ]
        for r in rosters:
            r["owner_id"] = alias(r["owner_id"])
            r["co_owners"] = None
            r["metadata"] = {}
        write(f"{league_path}/rosters", rosters)

        owner_ids = {r["owner_id"] for r in rosters}
        users: list[dict[str, Any]] = []
        for u in http.get_json(f"{league_path}/users"):
            uid = alias(u["user_id"])
            if uid in owner_ids:
                n = int(uid)  # Manager N / Team N is owner alias N
                users.append(
                    {
                        "user_id": uid,
                        "display_name": f"Manager {n}",
                        "avatar": None,
                        "is_owner": u.get("is_owner"),
                        "metadata": {"team_name": f"Team {n}"},
                    }
                )
        write(f"{league_path}/users", users)

        # The first week that has a trade, with one transaction of each type/status in it.
        txs: list[dict[str, Any]] = []
        week = 0
        for week in range(1, 19):
            txs = http.get_json(f"{league_path}/transactions/{week}")
            if any(t["type"] == "trade" for t in txs):
                break
        chosen: dict[tuple[str, str], dict[str, Any]] = {}
        for t in txs:
            chosen.setdefault((t["type"], t["status"]), t)
        txs = list(chosen.values())
        for t in txs:
            t["creator"] = alias(t["creator"])
            t["metadata"] = None
        write(f"{league_path}/transactions/{week}", txs)

        wanted: set[str] = set()
        for r in rosters:
            wanted.update(r["players"])
        for t in txs:
            wanted.update((t.get("adds") or {}).keys())
            wanted.update((t.get("drops") or {}).keys())
        everyone = http.get_json("/players/nfl")
        write(
            "/players/nfl",
            {pid: pick(everyone[pid], PLAYER_KEYS) for pid in sorted(wanted) if pid in everyone},
        )

        for kind in ("add", "drop"):
            params = {"lookback_hours": 24, "limit": 5}
            write(
                f"/players/nfl/trending/{kind}",
                http.get_json(f"/players/nfl/trending/{kind}", params=params),
            )


if __name__ == "__main__":
    main()
