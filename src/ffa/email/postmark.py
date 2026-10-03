"""Postmark (https://postmarkapp.com) as an :class:`~ffa.email.provider.EmailProvider`, the
automatic backup behind Resend (``email/fallback.py``).

One ``POST https://api.postmarkapp.com/email`` with the ``X-Postmark-Server-Token`` header,
through :class:`ffa.http.HttpClient` (rule 6). Postmark has no idempotency key, so this client
never retries a send on its own (``max_attempts=1``): a retry after a timeout could deliver the
digest twice. Repeats are prevented one level up instead: ``jobs/daily.py`` records each
digest it delivered and won't send the same one again.

Postmark only sends from a verified sender signature: ``POSTMARK_FROM``, else ``EMAIL_FROM``.
"""

import json
import logging
from typing import Self

from ffa.config import Settings
from ffa.email.provider import EmailError, OutboundEmail, SendResult
from ffa.http import HttpClient, HttpError

log = logging.getLogger(__name__)

BASE_URL = "https://api.postmarkapp.com"
USER_AGENT = "ffa-digest/0.1"
MIN_REQUEST_INTERVAL = 0.5
MESSAGE_STREAM = "outbound"  # Postmark's default transactional stream


class PostmarkProvider:
    name = "postmark"

    def __init__(self, http: HttpClient, token: str, *, sender: str = "") -> None:
        if not token:
            raise EmailError("POSTMARK_SERVER_TOKEN is not set", provider=self.name)
        self._http = http
        self._token = token
        self._sender = sender  # overrides the message's own From, when set

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        http = HttpClient(
            BASE_URL, user_agent=USER_AGENT, min_interval=MIN_REQUEST_INTERVAL, max_attempts=1
        )
        return cls(http, settings.postmark_server_token, sender=settings.postmark_from)

    def close(self) -> None:
        self._http.close()

    def send(self, message: OutboundEmail) -> SendResult:
        try:
            reply = self._http.post_json(
                "/email",
                payload={
                    "From": self._sender or message.sender,
                    "To": message.to,
                    "Subject": message.subject,
                    "HtmlBody": message.html,
                    "TextBody": message.text,
                    "MessageStream": MESSAGE_STREAM,
                    "Metadata": {"idempotency_key": message.idempotency_key[:80]},
                },
                headers={
                    "X-Postmark-Server-Token": self._token,
                    "Content-Type": "application/json",
                },
            )
        except HttpError as exc:
            raise EmailError(_explain(exc), provider=self.name) from exc
        if not isinstance(reply, dict) or reply.get("ErrorCode", 0) != 0:
            detail = reply.get("Message") if isinstance(reply, dict) else None
            raise EmailError(f"Postmark refused the message: {detail}", provider=self.name)
        message_id = reply.get("MessageID")
        if not isinstance(message_id, str) or not message_id:
            raise EmailError(
                "Postmark accepted the request but returned no message id", provider=self.name
            )
        log.info("postmark accepted message %s", message_id)
        return SendResult(self.name, message_id)


def _explain(exc: HttpError) -> str:
    """Postmark's own reason (``Message``) when it gave one, else the status."""
    try:
        body = json.loads(exc.body) if exc.body else None
    except ValueError:
        body = None
    detail = body.get("Message") if isinstance(body, dict) else None
    return (
        f"Postmark refused the message: {detail} ({exc})"
        if isinstance(detail, str) and detail
        else f"Postmark request failed: {exc}"
    )
