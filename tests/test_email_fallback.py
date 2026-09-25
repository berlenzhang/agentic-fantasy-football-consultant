"""Postmark, and automatic fallback from Resend to it."""

import json
from typing import Any

import httpx
import pytest

from ffa.email.fallback import FallbackProvider
from ffa.email.postmark import PostmarkProvider
from ffa.email.provider import EmailError, OutboundEmail, SendResult
from ffa.http import HttpClient

MESSAGE = OutboundEmail(
    sender="ffa <me@example.test>",
    to="me@example.test",
    subject="Digest",
    html="<p>hi</p>",
    text="hi",
    idempotency_key="daily:2026-09-24:L1:abc",
)


def postmark(
    status: int, body: dict[str, Any], seen: list[httpx.Request], *, sender: str = ""
) -> PostmarkProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, content=json.dumps(body).encode())

    http = HttpClient(
        "https://api.postmarkapp.com",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        max_attempts=1,
        sleep=lambda _s: None,
    )
    return PostmarkProvider(http, "pm_token", sender=sender)


def test_postmark_sends_the_message_as_its_api_documents() -> None:
    seen: list[httpx.Request] = []
    provider = postmark(200, {"ErrorCode": 0, "Message": "OK", "MessageID": "pm-1"}, seen)
    assert provider.send(MESSAGE) == SendResult("postmark", "pm-1")
    [request] = seen
    assert request.url == "https://api.postmarkapp.com/email"
    assert request.headers["X-Postmark-Server-Token"] == "pm_token"
    payload = json.loads(request.content)
    assert payload["From"] == MESSAGE.sender and payload["To"] == MESSAGE.to
    assert (payload["HtmlBody"], payload["TextBody"]) == ("<p>hi</p>", "hi")
    assert payload["MessageStream"] == "outbound"


def test_postmark_can_send_from_its_own_verified_sender() -> None:
    seen: list[httpx.Request] = []
    postmark(200, {"ErrorCode": 0, "MessageID": "x"}, seen, sender="ffa <pm@x.test>").send(MESSAGE)
    assert json.loads(seen[0].content)["From"] == "ffa <pm@x.test>"


def test_postmarks_refusal_is_explained_and_a_failure_is_never_retried() -> None:
    seen: list[httpx.Request] = []
    refused = postmark(422, {"ErrorCode": 300, "Message": "Invalid 'From' address"}, seen)
    with pytest.raises(EmailError, match="Invalid 'From' address"):
        refused.send(MESSAGE)
    down: list[httpx.Request] = []
    with pytest.raises(EmailError):
        postmark(500, {}, down).send(MESSAGE)
    assert len(down) == 1  # no idempotency key at Postmark: a retry could send twice


def test_postmark_needs_a_token() -> None:
    with pytest.raises(EmailError, match="POSTMARK_SERVER_TOKEN"):
        PostmarkProvider(HttpClient("https://x"), "")


class Fake:
    def __init__(self, name: str, *, fail: bool = False) -> None:
        self.name, self.fail = name, fail
        self.sent: list[OutboundEmail] = []
        self.closed = False

    def send(self, message: OutboundEmail) -> SendResult:
        if self.fail:
            raise EmailError(f"{self.name} is down", provider=self.name)
        self.sent.append(message)
        return SendResult(self.name, f"{self.name}-1")

    def close(self) -> None:
        self.closed = True


def test_the_backup_delivers_when_the_first_provider_fails() -> None:
    resend, backup = Fake("resend", fail=True), Fake("postmark")
    result = FallbackProvider([resend, backup]).send(MESSAGE)
    assert (result.provider, result.reference) == ("postmark", "postmark-1")
    assert result.failed == ("resend: resend is down",)
    assert backup.sent == [MESSAGE]


def test_the_backup_isnt_touched_when_the_first_works() -> None:
    resend, backup = Fake("resend"), Fake("postmark")
    result = FallbackProvider([resend, backup]).send(MESSAGE)
    assert (result.provider, result.failed, backup.sent) == ("resend", (), [])


def test_every_provider_failing_is_one_error_naming_them_all() -> None:
    providers = [Fake("resend", fail=True), Fake("postmark", fail=True)]
    fallback = FallbackProvider(providers)
    with pytest.raises(EmailError, match="resend is down; postmark: postmark is down"):
        fallback.send(MESSAGE)
    fallback.close()
    assert all(p.closed for p in providers)


def test_the_cli_builds_a_fallback_when_both_are_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ffa import cli
    from ffa.config import Settings

    def configured(**values: Any) -> Any:
        return lambda: Settings(_env_file=None, **values)  # type: ignore[call-arg]

    monkeypatch.setattr(
        cli, "get_settings", configured(resend_api_key="r", postmark_server_token="p")
    )
    both = cli.email_provider(dry_run=False)
    assert isinstance(both, FallbackProvider)
    assert [p.name for p in both.providers] == ["resend", "postmark"]
    monkeypatch.setattr(cli, "get_settings", configured(postmark_server_token="p"))
    assert cli.email_provider(dry_run=False).name == "postmark"
    monkeypatch.setattr(cli, "get_settings", configured())
    with pytest.raises(EmailError, match="no email provider"):
        cli.email_provider(dry_run=False)


def test_a_digest_delivered_by_the_backup_marks_the_run_degraded(sleeper: Any) -> None:
    import test_jobs_daily as daily

    fallback = FallbackProvider([Fake("resend", fail=True), Fake("postmark")])
    result, store, _email, _agent = daily.run(
        sleeper,
        agent_replies=[daily.ACT_NOW_CLASSIFICATION, daily.EDITOR_REPLY],
        email=fallback,  # type: ignore[arg-type]
    )
    (outcome,) = result.outcomes
    assert (outcome.status, result.sent.provider) == ("degraded", "postmark")
    run = store.latest_run(daily.LID, job_type="daily")
    assert run is not None and "email_fallback" in run.degraded_flags


@pytest.fixture
def sleeper(server: Any, tmp_path: Any, sleeper_factory: Any) -> Any:
    import test_jobs_daily as daily

    daily.install_league(server)
    return sleeper_factory(tmp_path / "sleeper-cache")
