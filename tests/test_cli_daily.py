"""`ffa daily` end to end: CLI wiring, argument validation, and output — not the
pipeline logic itself, which `tests/test_jobs_daily.py` already covers directly against
`run_daily`. Here `run_daily` is stubbed so this file stays about the CLI's own job:
validating settings, building the seams, and reporting what happened.
"""

from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

import ffa.cli
from ffa.cli import app
from ffa.email.provider import SendResult
from ffa.jobs.daily import DailyError, DailyOutcome, DailyResult
from ffa.store.state import StateStore

runner = CliRunner()


class NullContext:
    """Stands in for the sleeper/news seams: unused once run_daily is stubbed."""

    def __enter__(self) -> "NullContext":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeProvider:
    name = "fake"
    closed = False

    def send(self, message: Any) -> SendResult:  # pragma: no cover - not exercised here
        raise AssertionError("run_daily is stubbed; the CLI should not call send() itself")

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def cli_env(monkeypatch: pytest.MonkeyPatch) -> FakeProvider:
    monkeypatch.setenv("SLEEPER_USERNAME", "manager1")
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", "L1,L2")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key_test")
    monkeypatch.setenv("EMAIL_TO", "me@example.test")
    monkeypatch.setenv("RESEND_API_KEY", "key_test")
    provider = FakeProvider()
    monkeypatch.setattr(ffa.cli, "sleeper_client", lambda *, refresh=False: NullContext())
    monkeypatch.setattr(ffa.cli, "news_service", lambda *, refresh=False: NullContext())
    monkeypatch.setattr(ffa.cli, "email_provider", lambda *, dry_run: provider)
    monkeypatch.setattr(ffa.cli, "state_store", StateStore)
    monkeypatch.setattr(
        ffa.cli,
        "agent_client",
        lambda *, already_spent_usd: SimpleNamespace(run_cost_usd=0.0, run_tokens=0),
    )
    return provider


def test_requires_a_sleeper_username(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SLEEPER_USERNAME")
    result = runner.invoke(app, ["daily", "--dry-run"])
    assert result.exit_code != 0 and "SLEEPER_USERNAME" in result.output


def test_requires_an_anthropic_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    result = runner.invoke(app, ["daily", "--dry-run"])
    assert result.exit_code != 0 and "ANTHROPIC_API_KEY" in result.output


def test_a_real_send_requires_email_to(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMAIL_TO")
    result = runner.invoke(app, ["daily"])
    assert result.exit_code != 0 and "EMAIL_TO" in result.output


def test_a_real_send_requires_a_resend_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RESEND_API_KEY")
    result = runner.invoke(app, ["daily"])
    assert result.exit_code != 0 and "RESEND_API_KEY" in result.output


def test_dry_run_needs_neither_email_to_nor_resend_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMAIL_TO")
    monkeypatch.delenv("RESEND_API_KEY")
    monkeypatch.setattr(
        ffa.cli,
        "run_daily",
        lambda *a, **k: DailyResult(outcomes=[], sent=None),
    )
    result = runner.invoke(app, ["daily", "--dry-run"])
    assert result.exit_code == 0, result.output


def test_reports_each_leagues_outcome_and_where_the_digest_went(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ffa.cli,
        "run_daily",
        lambda *a, **k: DailyResult(
            outcomes=[
                DailyOutcome("L1", "run-1", "success"),
                DailyOutcome("L2", "run-2", "degraded", "news_unavailable"),
            ],
            sent=SendResult("dry-run", "out/20260922.html"),
        ),
    )
    result = runner.invoke(app, ["daily", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "L1: success" in result.output
    assert "L2: degraded (news_unavailable)" in result.output
    assert "written to dry-run: out/20260922.html" in result.output


def test_nothing_to_email_is_reported_plainly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ffa.cli,
        "run_daily",
        lambda *a, **k: DailyResult(
            outcomes=[DailyOutcome("L1", "run-1", "failed", "blocked")], sent=None
        ),
    )
    result = runner.invoke(app, ["daily", "--dry-run"])
    assert "nothing to email" in result.output
    assert result.exit_code != 0  # a failed league still fails the command


def test_a_daily_error_is_reported_and_exits_non_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> DailyResult:
        raise DailyError("Sleeper has no user named 'manager1'")

    monkeypatch.setattr(ffa.cli, "run_daily", boom)
    result = runner.invoke(app, ["daily", "--dry-run"])
    assert result.exit_code != 0
    assert "Sleeper has no user named" in result.output


def test_the_email_provider_is_always_closed_even_on_failure(
    monkeypatch: pytest.MonkeyPatch, cli_env: FakeProvider
) -> None:
    def boom(*a: Any, **k: Any) -> DailyResult:
        raise DailyError("boom")

    monkeypatch.setattr(ffa.cli, "run_daily", boom)
    runner.invoke(app, ["daily", "--dry-run"])
    assert cli_env.closed
