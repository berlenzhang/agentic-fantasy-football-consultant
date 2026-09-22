"""`ffa email-test` end to end: the CLI wiring around the sample digest."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import ffa.cli
from ffa.cli import app
from ffa.email.provider import EmailError, OutboundEmail, SendResult

runner = CliRunner()


class FakeProvider:
    name = "fake"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.sent: OutboundEmail | None = None
        self.closed = False

    def send(self, message: OutboundEmail) -> SendResult:
        if self.fail:
            raise EmailError("fake provider refused it", provider=self.name)
        self.sent = message
        return SendResult(self.name, "msg_123")

    def close(self) -> None:
        self.closed = True


def test_dry_run_writes_real_files_under_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["email-test", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "written to dry-run" in result.output
    html_files = list((tmp_path / "out").glob("*.html"))
    assert len(html_files) == 1
    assert "Do this:" in html_files[0].read_text()
    assert html_files[0].with_suffix(".txt").exists()


def test_without_dry_run_it_requires_email_to(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESEND_API_KEY", "key_test")
    monkeypatch.delenv("EMAIL_TO", raising=False)
    result = runner.invoke(app, ["email-test"])
    assert result.exit_code != 0
    assert "EMAIL_TO" in result.output


def test_without_dry_run_it_requires_a_resend_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMAIL_TO", "me@example.test")
    monkeypatch.delenv("RESEND_API_KEY", raising=False)
    result = runner.invoke(app, ["email-test"])
    assert result.exit_code != 0
    assert "RESEND_API_KEY" in result.output


def test_a_real_send_uses_the_configured_recipient_and_closes_the_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMAIL_TO", "me@example.test")
    monkeypatch.setenv("RESEND_API_KEY", "key_test")
    fake = FakeProvider()
    monkeypatch.setattr(ffa.cli, "email_provider", lambda *, dry_run: fake)

    result = runner.invoke(app, ["email-test"])

    assert result.exit_code == 0, result.output
    assert "sent via fake: msg_123" in result.output
    assert fake.sent is not None and fake.sent.to == "me@example.test"
    assert fake.closed


def test_a_provider_error_exits_non_zero_and_still_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EMAIL_TO", "me@example.test")
    monkeypatch.setenv("RESEND_API_KEY", "key_test")
    fake = FakeProvider(fail=True)
    monkeypatch.setattr(ffa.cli, "email_provider", lambda *, dry_run: fake)

    result = runner.invoke(app, ["email-test"])

    assert result.exit_code != 0
    assert "fake provider refused it" in result.output
    assert fake.closed
