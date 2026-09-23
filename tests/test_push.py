"""push: the ntfy provider's request, and the dry-run writer."""

import json
from pathlib import Path

import httpx
import pytest

from ffa.http import HttpClient
from ffa.push.dryrun import FilePushProvider
from ffa.push.ntfy import NtfyProvider
from ffa.push.provider import PushError, PushMessage

MESSAGE = PushMessage(
    title="Lineup check", body="L1: start A; bench B", key="pregame-2026-09-27", priority="urgent"
)


def ntfy(respond: httpx.MockTransport, *, token: str = "") -> NtfyProvider:
    http = HttpClient(
        "https://ntfy.example",
        client=httpx.Client(transport=respond),
        max_attempts=1,
        min_interval=0.0,
    )
    return NtfyProvider(http, topic="ffa-secret-topic", token=token)


def test_a_push_is_one_json_publish_with_a_sequence_id() -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": "abc123", "sequence_id": MESSAGE.key})

    result = ntfy(httpx.MockTransport(respond), token="tk_1").send(MESSAGE)
    [request] = seen
    assert str(request.url) == "https://ntfy.example/"
    assert request.headers["X-Sequence-ID"] == MESSAGE.key  # a resend replaces, never adds
    assert request.headers["Authorization"] == "Bearer tk_1"
    body = json.loads(request.content)
    assert body == {
        "topic": "ffa-secret-topic",
        "title": "Lineup check",
        "message": "L1: start A; bench B",
        "priority": 5,
        "tags": ["rotating_light"],
    }
    assert result.reference == "abc123"


def test_no_token_means_no_authorization_header() -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": "x"})

    ntfy(httpx.MockTransport(respond)).send(MESSAGE)
    assert "Authorization" not in seen[0].headers


def test_a_failed_publish_is_a_push_error() -> None:
    provider = ntfy(httpx.MockTransport(lambda _: httpx.Response(403, json={"error": "no"})))
    with pytest.raises(PushError, match="ntfy publish failed"):
        provider.send(MESSAGE)


def test_a_topic_is_required() -> None:
    with pytest.raises(PushError, match="NTFY_TOPIC"):
        NtfyProvider(HttpClient("https://ntfy.example"), topic="")


def test_keys_must_be_safe_sequence_ids() -> None:
    with pytest.raises(ValueError, match="push key"):
        PushMessage(title="t", body="b", key="pregame@2026-09-27T17:00Z")


def test_a_dry_run_writes_the_push_to_a_file(tmp_path: Path) -> None:
    result = FilePushProvider(tmp_path).send(MESSAGE)
    text = Path(result.reference).read_text()
    assert text.startswith("[urgent] Lineup check") and "start A; bench B" in text
