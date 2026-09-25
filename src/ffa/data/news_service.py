"""Collect news from every enabled source, match it to players, and report what happened.

One broken source never takes down the others: a failure is recorded (and surfaces as a
degraded flag for the run) while the rest proceed. Every item the matcher cannot place is
kept in the report and logged on ``ffa.news.unmatched`` with the reason, never dropped
silently.
"""

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import TracebackType
from typing import Self

from ffa.cache import DiskCache
from ffa.config import Settings
from ffa.data.feeds_config import NewsConfig, load_news_config
from ffa.data.matching import MIN_CONFIDENCE, Matcher
from ffa.data.news import NewsItem, NewsSource, RawNewsItem
from ffa.data.nflverse_injuries import NflverseInjurySource
from ffa.data.robots import USER_AGENT, RobotsGate
from ffa.data.rss import RssSource
from ffa.data.sleeper_injuries import SleeperInjurySource
from ffa.http import HttpClient
from ffa.sleeper.models import Player

log = logging.getLogger(__name__)
unmatched_log = logging.getLogger("ffa.news.unmatched")

MIN_REQUEST_INTERVAL = 0.5


@dataclass(frozen=True)
class Unmatched:
    item: RawNewsItem
    reason: str


@dataclass
class NewsReport:
    items: list[NewsItem] = field(default_factory=list)
    unmatched: list[Unmatched] = field(default_factory=list)
    sources_ok: list[str] = field(default_factory=list)
    sources_failed: dict[str, str] = field(default_factory=dict)

    @property
    def degraded_flags(self) -> list[str]:
        """Flags for ``StateStore.finish_run``: one per source that failed this run."""
        return [f"news_source_failed:{name}" for name in self.sources_failed]


def collect_news(
    sources: Sequence[NewsSource],
    matcher: Matcher,
    *,
    now: datetime,
    min_confidence: float = MIN_CONFIDENCE,
) -> NewsReport:
    report = NewsReport()
    seen: set[tuple[str, str, str, str | None, str | None]] = set()
    for source in sources:
        try:
            raw_items = source.fetch(now=now)
        except Exception as exc:  # isolating one source's failure from the rest is the point
            log.warning("news source %s failed: %s", source.name, exc)
            log.debug("details for %s", source.name, exc_info=True)
            report.sources_failed[source.name] = str(exc)
            continue
        report.sources_ok.append(source.name)
        for raw in raw_items:
            key = (
                raw.source,
                raw.url,
                raw.headline,
                raw.player_id,
                raw.hints.name if raw.hints else None,
            )
            if key in seen:
                continue
            seen.add(key)
            _place(raw, matcher, min_confidence, report)
    report.items.sort(key=lambda item: item.published_at, reverse=True)
    log.info(
        "news: %d item(s) matched, %d unmatched, %d source(s) ok, %d failed",
        len(report.items),
        len(report.unmatched),
        len(report.sources_ok),
        len(report.sources_failed),
    )
    return report


def _place(raw: RawNewsItem, matcher: Matcher, min_confidence: float, report: NewsReport) -> None:
    outcome = matcher.match(raw)
    accepted = [m for m in outcome.matches if m.confidence >= min_confidence]
    for match in accepted:
        report.items.append(
            NewsItem(
                player_id=match.player_id,
                source=raw.source,
                url=raw.url,
                published_at=raw.published_at,
                headline=raw.headline,
                summary=raw.summary,
                fetched_at=raw.fetched_at,
                confidence=match.confidence,
                match=match.method,
            )
        )
    if accepted:
        return
    if outcome.notes:
        reason = "; ".join(outcome.notes)
    elif outcome.matches:
        best = outcome.matches[0].confidence
        reason = f"only weak matches (best {best:.2f}, below {min_confidence:.2f})"
    else:
        reason = "no player mentioned"
    report.unmatched.append(Unmatched(raw, reason))
    unmatched_log.info("unmatched [%s] %r (%s) %s", raw.source, raw.headline, reason, raw.url)


class NewsService:
    """The enabled sources for a run, wired to a robots-checked HTTP client."""

    def __init__(
        self, config: NewsConfig, http: HttpClient, *, owned: Iterable[HttpClient] = ()
    ) -> None:
        self._config = config
        self._http = http
        self._owned = list(owned)

    @classmethod
    def from_settings(cls, settings: Settings, *, refresh: bool = False) -> Self:
        config = load_news_config(settings.news_feeds_file)
        cache = DiskCache(settings.cache_dir / "news")
        # robots.txt is fetched by a separate, unguarded client; everything else by a guarded one.
        robots_http = HttpClient(
            "", cache=cache, user_agent=USER_AGENT, min_interval=MIN_REQUEST_INTERVAL
        )
        gate = RobotsGate(robots_http)
        http = HttpClient(
            "",
            cache=cache,
            refresh=refresh,
            user_agent=USER_AGENT,
            guard=gate.check,
            min_interval=MIN_REQUEST_INTERVAL,
        )
        return cls(config, http, owned=[http, robots_http])

    def close(self) -> None:
        for client in self._owned:
            client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def injury_report(self, *, season: int) -> NflverseInjurySource:
        """The nflverse injury report for ``season``, on this service's robots-gated client
        (the backtest reads past weeks from it)."""
        return NflverseInjurySource(self._http, season=season)

    def sources(
        self, players: Mapping[str, Player], *, season: int, roster_ids: Iterable[str] = ()
    ) -> list[NewsSource]:
        chosen: list[NewsSource] = []
        if self._config.sources.sleeper_injuries:
            chosen.append(SleeperInjurySource(players, include=roster_ids))
        if self._config.sources.nflverse_injuries:
            chosen.append(NflverseInjurySource(self._http, season=season))
        chosen.extend(RssSource(feed, self._http) for feed in self._config.enabled_feeds)
        return chosen

    def collect(
        self,
        players: Mapping[str, Player],
        *,
        season: int,
        roster_ids: Iterable[str] = (),
        now: datetime | None = None,
        min_confidence: float = MIN_CONFIDENCE,
    ) -> NewsReport:
        ids = set(roster_ids)
        matcher = Matcher(players, always_include=ids)
        return collect_news(
            self.sources(players, season=season, roster_ids=ids),
            matcher,
            now=now or datetime.now(UTC),
            min_confidence=min_confidence,
        )
