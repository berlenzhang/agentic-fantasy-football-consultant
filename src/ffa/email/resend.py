"""Resend (https://resend.com) as an :class:`~ffa.email.provider.EmailProvider`.

Goes through :class:`ffa.http.HttpClient` (rule 6), never the Resend SDK, so it gets the same
timeouts, retry with backoff, and throttle as every other integration. A retry could repeat a
send that actually went through, so every request carries the message's idempotency key and
Resend delivers a given key once.
"""

import logging
from typing import Any, Self

from ffa.config import Settings
from ffa.email.provider import EmailError, OutboundEmail, SendResult
from ffa.http import HttpClient, HttpError

log = logging.getLogger(__name__)

BASE_URL = "https://api.resend.com"
USER_AGENT = "ffa-digest/0.1"  # Resend rejects requests that carry no User-Agent
MIN_REQUEST_INTERVAL = 0.5  # Resend's default limit is 2 requests per second


class ResendProvider:
    name = "resend"

    def __init__(self, http: HttpClient, api_key: str) -> None:
        if not api_key:
            raise EmailError("RESEND_API_KEY is not set", provider=self.name)
        self._http = http
        self._api_key = api_key

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        http = HttpClient(BASE_URL, user_agent=USER_AGENT, min_interval=MIN_REQUEST_INTERVAL)
        return cls(http, settings.resend_api_key)

    def close(self) -> None:
        self._http.close()

    def send(self, message: OutboundEmail) -> SendResult:
        try:
            reply = self._http.post_json(
                "/emails",
                payload={
                    "from": message.sender,
                    "to": [message.to],
                    "subject": message.subject,
                    "html": message.html,
                    "text": message.text,
                },
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Idempotency-Key": message.idempotency_key,
                },
            )
        except HttpError as exc:
            raise EmailError(_explain(exc), provider=self.name) from exc
        message_id = reply.get("id") if isinstance(reply, dict) else None
        if not isinstance(message_id, str) or not message_id:
            raise EmailError(
                "Resend accepted the request but returned no message id", provider=self.name
            )
        log.info("resend accepted message %s (%s)", message_id, message.idempotency_key)
        return SendResult(self.name, message_id)


def _explain(exc: HttpError) -> str:
    """Resend's own reason when it gave one (an unverified domain, a bad key), else the status."""
    detail = _resend_message(exc.body)
    return (
        f"Resend refused the message: {detail} ({exc})"
        if detail
        else f"Resend request failed: {exc}"
    )


def _resend_message(body: str) -> str:
    import json

    try:
        data: Any = json.loads(body)
    except ValueError:
        return ""
    message = data.get("message") if isinstance(data, dict) else None
    return message if isinstance(message, str) else ""
