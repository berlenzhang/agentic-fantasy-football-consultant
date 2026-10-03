"""The interface every push provider implements, and the message it is handed.

Same shape as :mod:`ffa.email.provider`: delivery sits behind :class:`PushProvider`, and the
dry-run writer (:mod:`ffa.push.dryrun`) is a provider too, so "don't send" is a provider swap.
"""

import re
from dataclasses import dataclass
from typing import Literal, Protocol

Priority = Literal["default", "high", "urgent"]

# A key ntfy accepts as a sequence id (and a safe file name): letters, digits, - and _.
_KEY = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class PushError(Exception):
    """A provider could not deliver a push (or was not set up to)."""

    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(message)
        self.provider = provider


@dataclass(frozen=True)
class PushMessage:
    """One notification. ``key`` names *this* alert: sending the same key twice (a retry, a
    backup run) must replace the first notification, never add a second one."""

    title: str
    body: str
    key: str
    priority: Priority = "default"
    click: str | None = None  # a URL the notification opens when tapped

    def __post_init__(self) -> None:
        if not _KEY.match(self.key):
            raise ValueError(f"push key {self.key!r} must be 1-64 letters, digits, - or _")


@dataclass(frozen=True)
class PushResult:
    provider: str
    reference: str


class PushProvider(Protocol):
    name: str

    def send(self, message: PushMessage) -> PushResult: ...

    def close(self) -> None: ...
