"""Thumbs up/down on digest items, through a private ntfy topic.

**Links.** When ``FEEDBACK_NTFY_TOPIC`` is set, every item in the digest gets two links, each a
one-click ntfy publish by GET (``<NTFY_SERVER>/<topic>/publish?m=fb:<token>:up``, confirmed in
ntfy's docs). The token is random and stored with the item's league, run, section, and headline
(``StateStore.issue_feedback_token``); nothing else about the item is in the link. Clicking shows
ntfy's JSON reply in the browser: that's the confirmation.

**Collection.** Every ``ffa orchestrate`` run polls the topic (``/<topic>/json?poll=1&since=12h``;
ntfy.sh keeps messages 12 hours, and polls run at least every 3 hours) and records each click
(``StateStore.record_feedback``): once per ntfy message id, never for a token we didn't issue
(anyone who learns the topic could publish to it), and opposite clicks on one item within two
minutes — what a mail filter that follows every link looks like — are kept but set aside as
``suspect`` rather than counted. The topic should be private: a long random name, or an access
token (``NTFY_TOKEN``) on a reserved topic; it must differ from ``NTFY_TOPIC``, or your phone
would buzz with your own votes.
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Self
from urllib.parse import quote

from ffa.config import Settings
from ffa.email.content import DigestItem, LeagueSection
from ffa.http import HttpClient, HttpError
from ffa.store.state import FeedbackVote, StateStore

log = logging.getLogger(__name__)

PREFIX = "fb"
POLL_WINDOW = "12h"  # ntfy.sh's cache: anything older is gone anyway
USER_AGENT = "ffa-feedback/0.1"


class FeedbackError(Exception):
    pass


def vote_url(server: str, topic: str, token: str, vote: FeedbackVote) -> str:
    return f"{server.rstrip('/')}/{quote(topic)}/publish?m={quote(f'{PREFIX}:{token}:{vote}')}"


def parse_vote(message: str) -> tuple[str, FeedbackVote] | None:
    """``fb:<token>:up`` -> (token, "up"); anything else is None."""
    prefix, _, rest = message.strip().partition(":")
    token, _, vote = rest.rpartition(":")
    if prefix != PREFIX or not token or vote not in ("up", "down"):
        return None
    return token, vote  # type: ignore[return-value]


def attach_links(
    section: LeagueSection, run_id: str, store: StateStore, *, server: str, topic: str
) -> LeagueSection:
    """The section with thumbs up/down links on every item, each under a fresh token."""

    def linked(items: Sequence[DigestItem], name: str) -> tuple[DigestItem, ...]:
        out = []
        for item in items:
            token = store.issue_feedback_token(
                section.league_id, run_id, section=name, headline=item.headline
            )
            out.append(
                replace(
                    item,
                    feedback_up=vote_url(server, topic, token, "up"),
                    feedback_down=vote_url(server, topic, token, "down"),
                )
            )
        return tuple(out)

    return replace(
        section,
        action_needed=linked(section.action_needed, "action_needed"),
        watch=linked(section.watch, "watch"),
        fyi=linked(section.fyi, "fyi"),
    )


@dataclass(frozen=True)
class Collected:
    recorded: int = 0
    duplicate: int = 0
    unknown: int = 0  # well-formed, but a token we never issued
    malformed: int = 0  # not a vote at all

    def line(self) -> str:
        return (
            f"feedback: {self.recorded} new vote(s), {self.duplicate} already recorded, "
            f"{self.unknown} unknown, {self.malformed} not votes"
        )


class FeedbackSource:
    """Polls the feedback topic, over ``HttpClient`` like every other integration (rule 6).
    Never cached: every poll must see the latest clicks."""

    def __init__(self, http: HttpClient, *, topic: str, token: str = "") -> None:
        self._http = http
        self._topic = topic
        self._token = token

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        if not settings.feedback_ntfy_topic:
            raise FeedbackError("FEEDBACK_NTFY_TOPIC is not set")
        if settings.feedback_ntfy_topic == settings.ntfy_topic:
            raise FeedbackError("FEEDBACK_NTFY_TOPIC must differ from NTFY_TOPIC")
        http = HttpClient(settings.ntfy_server, user_agent=USER_AGENT)
        return cls(http, topic=settings.feedback_ntfy_topic, token=settings.ntfy_token)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def poll(self) -> list[dict[str, object]]:
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else None
        try:
            body = self._http.get_bytes(
                f"/{quote(self._topic)}/json",
                params={"poll": "1", "since": POLL_WINDOW},
                headers=headers,
                ttl=0,
            )
        except HttpError as exc:
            raise FeedbackError(f"couldn't poll the feedback topic: {exc}") from exc
        messages = []
        for line in body.decode("utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("event") == "message":
                messages.append(event)
        return messages


def collect(source: FeedbackSource, store: StateStore) -> Collected:
    """Record every vote on the topic that isn't recorded yet."""
    counts = {"recorded": 0, "duplicate": 0, "unknown_token": 0, "malformed": 0}
    for event in source.poll():
        vote = parse_vote(str(event.get("message", "")))
        message_id, when = event.get("id"), event.get("time")
        if vote is None or not isinstance(message_id, str) or not isinstance(when, int | float):
            counts["malformed"] += 1
            continue
        token, choice = vote
        outcome = store.record_feedback(
            token,
            choice,
            clicked_at=datetime.fromtimestamp(when, UTC),
            message_id=message_id,
        )
        counts[outcome] += 1
    result = Collected(
        counts["recorded"], counts["duplicate"], counts["unknown_token"], counts["malformed"]
    )
    log.info(result.line())
    return result
