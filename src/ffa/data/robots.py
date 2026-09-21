"""robots.txt enforcement for the news adapters.

:class:`RobotsGate` answers "may we fetch this URL?" per RFC 9309, and its
:meth:`check` method plugs into ``HttpClient(guard=...)`` so every request, redirect
hops included, is checked before it is sent.

Policy, following RFC 9309:

* robots.txt found: obey it for our user-agent token (wildcards and ``$`` supported).
* robots.txt answered with a 4xx (404 included): the site set no rules, so allow.
* robots.txt unreachable (5xx, timeout, network failure): assume everything is
  disallowed. Skipping a feed for a run is cheaper than crawling against the site's wishes.

robots.txt is fetched through an unguarded :class:`~ffa.http.HttpClient` (with the usual
timeouts, retries, and a 24-hour cache) and parsed with ``protego``; the standard
library's parser does not understand ``*`` in paths.

Not handled: ``Crawl-delay``. The news adapters make one request per feed per run.
"""

import logging
from urllib.parse import urlsplit

from protego import Protego

from ffa.http import BlockedError, HttpClient, HttpError

log = logging.getLogger(__name__)

USER_AGENT_TOKEN = "ffa-news"
USER_AGENT = f"{USER_AGENT_TOKEN}/0.1 (personal fantasy football tool)"
ROBOTS_TTL = 24 * 60 * 60.0
MAX_ROBOTS_REDIRECTS = 5  # RFC 9309: crawlers should follow at least five


class RobotsDisallowedError(BlockedError):
    """robots.txt (or its unreachability) forbids fetching this URL."""


class RobotsGate:
    def __init__(self, fetcher: HttpClient, *, user_agent: str = USER_AGENT_TOKEN) -> None:
        """``fetcher`` must be a separate, unguarded client: it fetches robots.txt itself."""
        self._fetcher = fetcher
        self._user_agent = user_agent
        self._rules: dict[str, Protego | None] = {}  # origin -> rules; None = allow all
        self._unreachable: set[str] = set()

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._rules and origin not in self._unreachable:
            self._load(origin)
        if origin in self._unreachable:
            return False
        rules = self._rules[origin]
        return True if rules is None else bool(rules.can_fetch(url, self._user_agent))

    def check(self, url: str) -> None:
        """Raise :class:`RobotsDisallowedError` unless ``url`` may be fetched."""
        if not self.allowed(url):
            origin = "{0.scheme}://{0.netloc}".format(urlsplit(url))
            why = "unreachable" if origin in self._unreachable else "disallows it"
            raise RobotsDisallowedError(
                f"robots.txt for {origin} {why}; not fetching {url}", url=url
            )

    def _load(self, origin: str) -> None:
        robots_url = f"{origin}/robots.txt"
        try:
            body = self._fetcher.get_bytes(
                robots_url,
                ttl=ROBOTS_TTL,
                stale_if_error=True,
                max_redirects=MAX_ROBOTS_REDIRECTS,
            )
        except HttpError as exc:
            status = exc.status_code
            if status is not None and 400 <= status < 500:  # includes NotFoundError (404)
                log.info("no robots.txt at %s (HTTP %s): treating as allow-all", origin, status)
                self._rules[origin] = None
            else:
                log.warning("robots.txt at %s is unreachable (%s): disallowing", origin, exc)
                self._unreachable.add(origin)
            return
        self._rules[origin] = Protego.parse(body.decode("utf-8", errors="replace"))
