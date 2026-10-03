"""The interface every email provider implements, and the message it is handed.

Delivery is behind :class:`EmailProvider` so a second provider can back up the first: a
fallback wrapper only needs to catch :class:`EmailError` from one provider and try the next.
The dry-run writer (:mod:`ffa.email.dryrun`) is a provider too, so "do not send" is a
provider swap and the rendering path is identical either way.
"""

from dataclasses import dataclass
from typing import Protocol


class EmailError(Exception):
    """A provider could not deliver a message (or was not set up to)."""

    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(message)
        self.provider = provider


@dataclass(frozen=True)
class OutboundEmail:
    """One message, fully rendered.

    ``idempotency_key`` names *this* send: a provider that retries (or a job that re-runs)
    must not deliver the same key twice. Use a stable key for a scheduled digest, for example
    one per league set and day, and a fresh one for a one-off like the sample.
    """

    sender: str
    to: str
    subject: str
    html: str
    text: str
    idempotency_key: str


@dataclass(frozen=True)
class SendResult:
    provider: str
    reference: str  # the provider's message id, or where a dry run wrote the message
    failed: tuple[str, ...] = ()  # providers that failed before this one delivered (fallback)


class EmailProvider(Protocol):
    """Something that can deliver an :class:`OutboundEmail`. ``send`` raises :class:`EmailError`."""

    name: str

    def send(self, message: OutboundEmail) -> SendResult: ...

    def close(self) -> None: ...
