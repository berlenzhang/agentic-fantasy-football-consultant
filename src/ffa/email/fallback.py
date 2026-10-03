"""Automatic fallback between email providers: try each in order until one delivers.

``FallbackProvider([resend, postmark])`` is itself an :class:`EmailProvider`, so the digest
code doesn't know there are two. When the first fails, the error is logged and the next is
tried; the :class:`SendResult` says which provider delivered and lists the ones that failed
first (``jobs/daily.py`` marks the run degraded, ``email_fallback``). When every provider
fails, one :class:`EmailError` names them all.

A failure isn't proof nothing was delivered (a timeout after the server accepted the message),
so a fallback can, rarely, mean two copies of one digest. A duplicate beats a missing digest;
the digest-level dedupe in ``jobs/daily.py`` keeps later runs from sending it a third time.
"""

import logging
from collections.abc import Sequence
from dataclasses import replace

from ffa.email.provider import EmailError, EmailProvider, OutboundEmail, SendResult

log = logging.getLogger(__name__)


class FallbackProvider:
    name = "fallback"

    def __init__(self, providers: Sequence[EmailProvider]) -> None:
        if not providers:
            raise ValueError("FallbackProvider needs at least one provider")
        self.providers = list(providers)

    def send(self, message: OutboundEmail) -> SendResult:
        failures: list[str] = []
        for provider in self.providers:
            try:
                result = provider.send(message)
            except EmailError as exc:
                log.warning("email via %s failed: %s", provider.name, exc)
                failures.append(f"{provider.name}: {exc}")
                continue
            if failures:
                log.warning("email delivered by fallback provider %s", provider.name)
            return replace(result, failed=tuple(failures))
        raise EmailError("every email provider failed: " + "; ".join(failures), provider=self.name)

    def close(self) -> None:
        for provider in self.providers:
            provider.close()
