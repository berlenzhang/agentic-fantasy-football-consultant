"""ResendProvider against a fake Resend, over HttpClient's own retry and caching behavior."""

import json
import re

import httpx
import pytest

from conftest import FakeClock
from ffa.email.provider import EmailError, OutboundEmail
from ffa.email.resend import ResendProvider
from ffa.http import HttpClient

EMAILS_URL = "https://api.resend.com/emails"


class ResendServer:
    """Stands in for api.resend.com. Unknown paths answer 404, as a bad endpoint would."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.response = httpx.Response(200, json={"id": "re_abc123"})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if str(request.url) != EMAILS_URL:
            return httpx.Response(404, text="null")
        return self.response

    @property
    def last(self) -> httpx.Request:
        return self.requests[-1]


def message(**overrides: str) -> OutboundEmail:
    base = dict(
        sender="ffa <onboarding@resend.dev>",
        to="me@example.test",
        subject="FFA Digest",
        html="<p>hi</p>",
        text="hi",
        idempotency_key="digest:2026-09-22",
    )
    return OutboundEmail(**(base | overrides))


def provider_over(
    server: ResendServer, *, api_key: str = "key_test", clock: FakeClock | None = None
) -> ResendProvider:
    clock = clock or FakeClock()
    http = HttpClient(
        "https://api.resend.com",
        client=httpx.Client(transport=httpx.MockTransport(server)),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        min_interval=0.0,
        max_attempts=3,
    )
    return ResendProvider(http, api_key)


def test_a_missing_api_key_is_refused_before_any_request() -> None:
    server = ResendServer()
    with pytest.raises(EmailError, match="RESEND_API_KEY"):
        provider_over(server, api_key="")
    assert server.requests == []


def test_a_successful_send_returns_resends_message_id() -> None:
    server = ResendServer()
    result = provider_over(server).send(message())
    assert (result.provider, result.reference) == ("resend", "re_abc123")


def test_the_request_carries_the_message_and_the_idempotency_key() -> None:
    server = ResendServer()
    provider_over(server).send(message())
    sent = json.loads(server.last.content)
    assert sent == {
        "from": "ffa <onboarding@resend.dev>",
        "to": ["me@example.test"],
        "subject": "FFA Digest",
        "html": "<p>hi</p>",
        "text": "hi",
    }
    assert server.last.headers["Idempotency-Key"] == "digest:2026-09-22"
    assert server.last.headers["Authorization"] == "Bearer key_test"


def test_resends_own_error_message_is_surfaced() -> None:
    server = ResendServer()
    server.response = httpx.Response(403, json={"message": "The gmail.com domain is not verified"})
    with pytest.raises(EmailError, match=re.escape("The gmail.com domain is not verified")):
        provider_over(server).send(message())


def test_a_non_json_error_body_still_raises_with_the_status() -> None:
    server = ResendServer()
    server.response = httpx.Response(401, text="unauthorized")
    with pytest.raises(EmailError, match="HTTP 401"):
        provider_over(server).send(message())


def test_a_transient_server_error_is_retried_then_succeeds() -> None:
    attempts = 0

    def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return (
            httpx.Response(500) if attempts == 1 else httpx.Response(200, json={"id": "re_abc123"})
        )

    clock = FakeClock()
    http = HttpClient(
        "https://api.resend.com",
        client=httpx.Client(transport=httpx.MockTransport(flaky)),
        sleep=clock.sleep,
        monotonic=clock.monotonic,
        min_interval=0.0,
        max_attempts=3,
    )
    result = ResendProvider(http, "key_test").send(message())
    assert result.reference == "re_abc123"
    assert attempts == 2
    assert clock.sleeps  # backoff actually happened, just sped through


def test_a_response_missing_a_message_id_is_an_error() -> None:
    server = ResendServer()
    server.response = httpx.Response(200, json={"ok": True})
    with pytest.raises(EmailError, match="no message id"):
        provider_over(server).send(message())
