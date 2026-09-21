"""Re-record the news test fixtures from live sources. Run by hand, never in tests.

    uv run python scripts/record_news_fixtures.py

Fetches through the same robots-checked HttpClient the product uses, then trims to small
excerpts: the nflverse release listing, a few chosen rows of the injury CSV, and the first
few items of two real feeds. Output goes to tests/fixtures/news/. The rows and feeds are
live data, so a re-recording will differ from what is committed.
"""

import csv
import io
import json
import re
from pathlib import Path

from ffa.data.nflverse_injuries import RELEASE_URL
from ffa.data.robots import USER_AGENT, RobotsGate
from ffa.http import HttpClient

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "news"
SEASON = 2026
FEEDS = {
    "espn_nfl.xml": "https://www.espn.com/espn/rss/nfl/news",
    "niners_nation.xml": "https://www.ninersnation.com/rss/index.xml",
}
KEEP_ITEMS = 3
# Rows chosen to cover: the "LA" Rams code, a Jr. suffix, players Sleeper lacks a gsis_id for,
# a blank game status, and non-fantasy positions that the source must drop.
WANTED_LATEST = [
    "Michael Penix Jr.",
    "Puka Nacua",
    "Davante Adams",
    "Trey McBride",
    "TreVeyon Henderson",
    "Isaac Seumalo",
    "Budda Baker",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    robots = RobotsGate(HttpClient("", user_agent=USER_AGENT))
    with HttpClient("", user_agent=USER_AGENT, guard=robots.check) as http:
        release = http.get_json(RELEASE_URL, headers={"Accept": "application/vnd.github+json"})
        wanted = f"injuries_{SEASON}.csv"
        asset = next(a for a in release["assets"] if a["name"] == wanted)
        slim = {k: asset[k] for k in ("id", "name", "url", "updated_at", "size")}
        write("github_release_injuries.json", {"tag_name": release["tag_name"], "assets": [slim]})

        body = http.get_bytes(
            asset["url"], headers={"Accept": "application/octet-stream"}, max_redirects=3
        ).decode("utf-8-sig")
        rows = list(csv.DictReader(io.StringIO(body)))
        latest = max(int(r["week"]) for r in rows)
        earlier = [r for r in rows if int(r["week"]) < latest][:3]
        chosen = [r for r in rows if int(r["week"]) == latest and r["full_name"] in WANTED_LATEST]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(earlier + chosen)
        (OUT / wanted).write_text(buffer.getvalue())
        print(f"  wrote {wanted} ({len(earlier)} older + {len(chosen)} latest-week rows)")

        for name, url in FEEDS.items():
            raw = http.get_bytes(url, max_redirects=3).decode("utf-8", errors="replace")
            (OUT / name).write_text(trim_feed(raw))
            print(f"  wrote {name}")


def trim_feed(xml: str) -> str:
    """Keep the feed header and the first few entries, without full article bodies.

    Handles RSS (``<item>``) and Atom (``<entry>``).
    """
    for tag in ("item", "entry"):
        entries = list(re.finditer(rf"<{tag}[ >].*?</{tag}>", xml, re.S))
        if entries:
            kept = "".join(m.group(0) + "\n" for m in entries[:KEEP_ITEMS])
            xml = xml[: entries[0].start()] + kept + xml[entries[-1].end() :]
            break
    xml = re.sub(r"<content:encoded>.*?</content:encoded>\s*", "", xml, flags=re.S)
    return re.sub(r"<content[ >][^>]*>.*?</content>\s*", "", xml, flags=re.S)


def write(name: str, data: object) -> None:
    (OUT / name).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(f"  wrote {name}")


if __name__ == "__main__":
    main()
