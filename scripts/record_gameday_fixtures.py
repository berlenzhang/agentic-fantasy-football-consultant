"""Re-record the game-day test fixtures from live sources. Run by hand, never in tests.

    uv run python scripts/record_gameday_fixtures.py

Fetches through the same clients' HttpClient setup the product uses: the nflverse schedule
(robots-checked, via the GitHub REST API) trimmed to two 2026 weeks plus one 2025 row, and one
Open-Meteo forecast (the API is not robots-gated; see docs/news_sources.md). Output goes to
tests/fixtures/schedule/ and tests/fixtures/weather/. Live data: a re-recording will differ.
"""

import csv
import io
import json
from datetime import datetime
from pathlib import Path

from ffa.data.robots import USER_AGENT, RobotsGate
from ffa.data.schedule import ASSET_NAME, EASTERN, RELEASE_URL
from ffa.data.weather import forecast_url
from ffa.http import HttpClient

ROOT = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
KEEP_SEASON, KEEP_WEEKS = "2026", {"3", "4"}


def main() -> None:
    robots_http = HttpClient("", user_agent=USER_AGENT)
    http = HttpClient("", user_agent=USER_AGENT, guard=RobotsGate(robots_http).check)
    release = http.get_json(RELEASE_URL, headers={"Accept": "application/vnd.github+json"})
    asset = next(a for a in release["assets"] if a["name"] == ASSET_NAME)
    body = http.get_bytes(
        asset["url"], headers={"Accept": "application/octet-stream"}, max_redirects=3
    )
    reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
    assert reader.fieldnames is not None
    rows = list(reader)
    kept = [r for r in rows if r["season"] == KEEP_SEASON and r["week"] in KEEP_WEEKS]
    kept.insert(0, next(r for r in rows if r["season"] == "2025"))  # a season to filter out
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=reader.fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(kept)
    (ROOT / "schedule").mkdir(parents=True, exist_ok=True)
    (ROOT / "schedule" / "games.csv").write_text(out.getvalue(), encoding="utf-8")
    listing = {
        "assets": [
            {
                "name": asset["name"],
                "url": "https://api.github.com/assets/games.csv",
                "updated_at": asset["updated_at"],
            }
        ]
    }
    (ROOT / "schedule" / "release.json").write_text(json.dumps(listing, indent=2) + "\n")

    # Lambeau Field at the week 3 Thursday kickoff (ATL at GB, 8:15 PM ET).
    kickoff = datetime(2026, 9, 24, 20, 15, tzinfo=EASTERN)
    url = forecast_url(44.501, -88.062, kickoff)
    forecast = HttpClient("", user_agent=USER_AGENT).get_json(url)
    (ROOT / "weather").mkdir(parents=True, exist_ok=True)
    (ROOT / "weather" / "lambeau.json").write_text(json.dumps(forecast, indent=2) + "\n")
    print(f"schedule: {len(kept)} games; forecast: {url}")


if __name__ == "__main__":
    main()
