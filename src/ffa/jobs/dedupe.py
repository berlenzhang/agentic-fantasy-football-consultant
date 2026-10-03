"""Dedupe keys: what makes two alerts "the same" (``StateStore.mark_sent``/``already_sent``).

Every rule here fixes a way an alert used to repeat, or to be swallowed:

* **News** (:func:`news_keys`) — one item has several keys, and it's a repeat if *any* was sent:

  - the article's **canonical URL** (scheme, ``www.``, trailing slash, fragment, and tracking
    parameters like ``utm_*`` removed), so the same article re-shared with a tracking link
    isn't news twice;
  - its **headline**, normalized, so a story syndicated to a second feed under another URL
    isn't either.

  A *status* page — one URL whose content changes, like the NFL injury report or Sleeper's
  injury field — dedupes on URL **plus** headline: the old player-and-URL key meant a player's
  first report suppressed every later change (Questionable, then Out) for good.
* **Research** (:func:`research_key`) — keyed on what the researcher concluded and the facts it
  cited, for the week; not on the model's wording, which differs every run.
* **The digest** (:func:`digest_fingerprint`) — the content of the email, without timestamps
  or feedback tokens. Identical content for the same job on the same day is sent once, whichever
  provider sent it (Postmark has no idempotency key), and new content is never swallowed by a
  provider's idempotency window.
* **Lineup pushes** (:func:`lineup_push_key`) — one push per distinct lineup change per week,
  however many pre-kickoff slates repeat it.
"""

import hashlib
import json
import re
from collections.abc import Collection, Iterable, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ffa.data.news import NewsItem
from ffa.data.nflverse_injuries import REPORT_URL
from ffa.data.sleeper_injuries import SOURCE_URL as SLEEPER_INJURY_URL
from ffa.email.content import DigestItem, LeagueSection

# URLs that name a changing page, not one article: their content is the news.
STATUS_URLS = frozenset({REPORT_URL, SLEEPER_INJURY_URL})
_TRACKING = re.compile(r"^(utm_.*|fbclid|gclid|mc_cid|mc_eid|ref|cmpid|ocid|taid|smid)$", re.I)


def canonical_url(url: str) -> str:
    """``https://www.x.com/a/?utm_source=rss#top`` -> ``x.com/a``."""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    path = parts.path.rstrip("/") or "/"
    query = urlencode(
        sorted(
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not _TRACKING.match(k)
        )
    )
    return urlunsplit(("", host, path, query, "")).lstrip("/")


_STATUS_CANONICAL = frozenset(canonical_url(u) for u in STATUS_URLS)


def _fingerprint(text: str, length: int = 16) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:length]


def normalized_headline(headline: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", headline.lower()).split())


def news_keys(item: NewsItem) -> list[str]:
    """Every key naming this news item; it's a repeat if any of them was already sent."""
    headline = _fingerprint(normalized_headline(item.headline))
    url = canonical_url(item.url)
    if url in _STATUS_CANONICAL:
        return [f"news:{item.player_id}:{url}:{headline}"]
    return [f"news:{item.player_id}:{url}", f"news-headline:{item.player_id}:{headline}"]


def research_key(player_id: str, status: str, citations: Iterable[str], week: int | str) -> str:
    cited = _fingerprint("|".join(sorted(canonical_url(c) for c in citations)), 12)
    return f"research:{player_id}:{week}:{status}:{cited}"


def _item(item: DigestItem) -> list[object]:
    return [item.headline, item.detail, list(item.sources), item.caveat]


def digest_fingerprint(sections: Sequence[LeagueSection], note: str | None = None) -> str:
    """The digest's content: items, notes, and status, never timestamps or feedback links."""
    content = [
        note,
        [
            [
                s.league_id,
                [_item(i) for i in s.action_needed],
                [_item(i) for i in s.watch],
                [_item(i) for i in s.fyi],
                list(s.notes),
                s.agent_note,
                list(s.health.degraded_flags),
            ]
            for s in sections
        ],
    ]
    return _fingerprint(json.dumps(content, sort_keys=True, default=str), 20)


def lineup_push_key(week: int, start: Collection[str], bench: Collection[str]) -> str:
    if not start and not bench:
        return f"lineup:{week}:set"
    moves = f"{','.join(sorted(start))}>{','.join(sorted(bench))}"
    return f"lineup:{week}:{_fingerprint(moves, 12)}"
