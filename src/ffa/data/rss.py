"""RSS and Atom feeds as a news source.

Bytes come from our own robots-checked, cached, retrying HttpClient (never from
feedparser's built-in fetcher), then feedparser parses them.

Publishers' own terms come first: ESPN, for one, requires a feed's headlines, summaries,
and URLs to be shown unmodified and credited. So the headline and link are kept verbatim
and the summary is the publisher's text with markup removed; never rewritten or trimmed.
The one repair is character entities: some feeds double-encode them, so "49ers&#8217;" would
otherwise reach the screen as those literal characters.

Dates are messy. A feed item with no date is timed at fetch time; one dated in the future
(ESPN's feed runs ahead of the clock) is clamped to now. Both are counted in the log.
"""

import calendar
import logging
from datetime import UTC, datetime, timedelta
from html import unescape
from html.parser import HTMLParser
from typing import Any

import feedparser

from ffa.data.feeds_config import FeedConfig
from ffa.data.news import RawNewsItem, SourceError
from ffa.http import HttpClient

log = logging.getLogger(__name__)

TTL = 15 * 60.0
MAX_ITEMS_PER_FEED = 50
FUTURE_TOLERANCE = timedelta(minutes=5)
_ACCEPT = (
    "application/rss+xml, application/atom+xml, application/xml;q=0.9, text/xml;q=0.9, */*;q=0.5"
)


class RssSource:
    def __init__(self, feed: FeedConfig, http: HttpClient) -> None:
        self._feed = feed
        self._http = http
        self.name = f"rss:{feed.name}"

    def fetch(self, *, now: datetime) -> list[RawNewsItem]:
        body = self._http.get_bytes(
            self._feed.url, headers={"Accept": _ACCEPT}, ttl=TTL, max_redirects=3
        )
        # An empty 200 is a failure too. feedparser leaves `version` out entirely for one, so
        # reading it as an attribute would raise AttributeError instead of a SourceError.
        if not body.strip():
            raise SourceError(f"{self._feed.url} returned an empty response")
        parsed = feedparser.parse(body)
        # An empty `version` means feedparser found no feed at all: an HTML error page, a login
        # wall, a captcha. That is a failure, not a quiet feed with nothing new in it.
        if not parsed.get("version") or (parsed.bozo and not parsed.entries):
            problem = parsed.get("bozo_exception") or "the response is not RSS or Atom"
            raise SourceError(f"{self._feed.url} is not a readable feed: {problem}")

        items: list[RawNewsItem] = []
        seen: set[str] = set()
        undated = clamped = 0
        for entry in parsed.entries[:MAX_ITEMS_PER_FEED]:
            url = str(entry.get("link") or "").strip()
            headline = unescape(" ".join(str(entry.get("title") or "").split()))
            if not url or not headline or url in seen:
                continue
            seen.add(url)
            published, kind = _published(entry, now)
            undated += kind == "undated"
            clamped += kind == "clamped"
            items.append(
                RawNewsItem(
                    source=self.name,
                    url=url,
                    published_at=published,
                    headline=headline,
                    summary=strip_html(str(entry.get("summary") or "")),
                    fetched_at=now,
                    team_hint=self._feed.team_code,
                )
            )
        if undated:
            log.warning("%s: %d item(s) have no date; using fetch time", self.name, undated)
        if clamped:
            log.info("%s: %d item(s) dated in the future; clamped to now", self.name, clamped)
        return items


def _published(entry: Any, now: datetime) -> tuple[datetime, str]:
    """The item's time and how it was arrived at: ok, undated (used ``now``), or clamped."""
    stamp = entry.get("published_parsed") or entry.get("updated_parsed")
    if stamp is None:
        return now, "undated"
    moment = datetime.fromtimestamp(calendar.timegm(stamp), UTC)  # feedparser stamps are UTC
    if moment > now + FUTURE_TOLERANCE:
        return now, "clamped"
    return moment, "ok"


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def strip_html(markup: str) -> str:
    """Visible text of an HTML fragment, whitespace collapsed. Entities are decoded."""
    if not markup:
        return ""
    parser = _Text()
    parser.feed(markup)
    parser.close()
    return " ".join(unescape("".join(parser.parts)).split())
