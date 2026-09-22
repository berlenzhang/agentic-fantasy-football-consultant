"""`ffa daily` end to end: CLI wiring, argument validation, and output — not the
pipeline logic itself, which `tests/test_jobs_daily.py` already covers directly against
`run_daily`. Here `run_daily` is stubbed so this file stays about the CLI's own job:
validating settings, building the seams, and reporting what happened.
"""

from datetime import UTC, datetime, timedelta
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


class FakeHealthcheck:
    """Stands in for HealthcheckClient: records pings instead of hitting the network."""

    def __init__(self) -> None:
        self.pings: list[str] = []
        self.closed = False

    def ping_success(self) -> None:
        self.pings.append("success")

    def ping_fail(self) -> None:
        self.pings.append("fail")

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "FakeHealthcheck":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def healthcheck_fake(monkeypatch: pytest.MonkeyPatch) -> FakeHealthcheck:
    """Opt-in: most tests don't care about pings and get the real (no-op, unconfigured) client."""
    hc = FakeHealthcheck()
    monkeypatch.setattr(ffa.cli, "healthcheck_client", lambda: hc)
    return hc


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


# -- Healthchecks.io pings --------------------------------------------------------------------


def test_healthcheck_pings_success_after_a_clean_run(
    monkeypatch: pytest.MonkeyPatch, healthcheck_fake: FakeHealthcheck
) -> None:
    monkeypatch.setattr(
        ffa.cli,
        "run_daily",
        lambda *a, **k: DailyResult(outcomes=[DailyOutcome("L1", "run-1", "success")], sent=None),
    )
    result = runner.invoke(app, ["daily", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert healthcheck_fake.pings == ["success"]


def test_healthcheck_pings_fail_when_a_league_fails(
    monkeypatch: pytest.MonkeyPatch, healthcheck_fake: FakeHealthcheck
) -> None:
    monkeypatch.setattr(
        ffa.cli,
        "run_daily",
        lambda *a, **k: DailyResult(
            outcomes=[DailyOutcome("L1", "run-1", "failed", "blocked")], sent=None
        ),
    )
    result = runner.invoke(app, ["daily", "--dry-run"])
    assert result.exit_code != 0
    assert healthcheck_fake.pings == ["fail"]


def test_healthcheck_pings_fail_when_run_daily_raises(
    monkeypatch: pytest.MonkeyPatch, healthcheck_fake: FakeHealthcheck
) -> None:
    def boom(*a: Any, **k: Any) -> DailyResult:
        raise DailyError("boom")

    monkeypatch.setattr(ffa.cli, "run_daily", boom)
    result = runner.invoke(app, ["daily", "--dry-run"])
    assert result.exit_code != 0
    assert healthcheck_fake.pings == ["fail"]


# -- --if-local-time (the DST gate) -----------------------------------------------------------


def test_if_local_time_outside_the_window_skips_without_running_or_pinging(
    monkeypatch: pytest.MonkeyPatch, healthcheck_fake: FakeHealthcheck
) -> None:
    monkeypatch.setattr(ffa.cli, "_utcnow", lambda: datetime(2026, 7, 1, 15, 0, tzinfo=UTC))

    def boom(*a: Any, **k: Any) -> DailyResult:
        raise AssertionError("run_daily should not run outside the target window")

    monkeypatch.setattr(ffa.cli, "run_daily", boom)
    result = runner.invoke(app, ["daily", "--dry-run", "--if-local-time", "07:00"])
    assert result.exit_code == 0, result.output
    assert "outside the 07:00" in result.output
    assert healthcheck_fake.pings == []  # a no-op firing must never touch Healthchecks.io


def test_if_local_time_inside_the_window_runs_normally(
    monkeypatch: pytest.MonkeyPatch, healthcheck_fake: FakeHealthcheck
) -> None:
    monkeypatch.setenv("TIMEZONE", "America/New_York")
    # 2026-01-15 is EST (UTC-5): 7:00am local is 12:00 UTC.
    monkeypatch.setattr(ffa.cli, "_utcnow", lambda: datetime(2026, 1, 15, 12, 0, tzinfo=UTC))
    monkeypatch.setattr(
        ffa.cli,
        "run_daily",
        lambda *a, **k: DailyResult(outcomes=[DailyOutcome("L1", "run-1", "success")], sent=None),
    )
    result = runner.invoke(app, ["daily", "--dry-run", "--if-local-time", "07:00"])
    assert result.exit_code == 0, result.output
    assert healthcheck_fake.pings == ["success"]


def test_if_local_time_rejects_a_malformed_time(monkeypatch: pytest.MonkeyPatch) -> None:
    result = runner.invoke(app, ["daily", "--dry-run", "--if-local-time", "not-a-time"])
    assert result.exit_code != 0
    assert "HH:MM" in result.output


# -- --skip-if-succeeded-today (the backup run) -----------------------------------------------


def test_skip_if_succeeded_today_only_runs_leagues_that_still_need_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = StateStore()  # in-memory; SLEEPER_LEAGUE_IDS is "L1,L2" per cli_env
    store.finish_run(store.start_run("L1", "daily"), status="success")
    monkeypatch.setattr(ffa.cli, "state_store", lambda: store)

    captured: dict[str, Any] = {}

    def fake_run_daily(settings: Any, leagues: list[str], **kwargs: Any) -> DailyResult:
        captured["leagues"] = list(leagues)
        return DailyResult(outcomes=[DailyOutcome("L2", "run-2", "success")], sent=None)

    monkeypatch.setattr(ffa.cli, "run_daily", fake_run_daily)
    result = runner.invoke(app, ["daily", "--dry-run", "--skip-if-succeeded-today"])
    assert result.exit_code == 0, result.output
    assert captured["leagues"] == ["L2"]


def test_skip_if_succeeded_today_is_a_noop_when_everything_already_succeeded(
    monkeypatch: pytest.MonkeyPatch, healthcheck_fake: FakeHealthcheck
) -> None:
    store = StateStore()
    for lid in ("L1", "L2"):
        store.finish_run(store.start_run(lid, "daily"), status="success")
    monkeypatch.setattr(ffa.cli, "state_store", lambda: store)

    def boom(*a: Any, **k: Any) -> DailyResult:
        raise AssertionError("run_daily should not run: every league already succeeded today")

    monkeypatch.setattr(ffa.cli, "run_daily", boom)
    result = runner.invoke(app, ["daily", "--dry-run", "--skip-if-succeeded-today"])
    assert result.exit_code == 0, result.output
    assert "nothing for this backup run to do" in result.output
    assert healthcheck_fake.pings == ["success"]


def test_skip_if_succeeded_today_retries_a_league_that_previously_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = StateStore()
    store.finish_run(store.start_run("L1", "daily"), status="failed")
    store.finish_run(store.start_run("L2", "daily"), status="success")
    monkeypatch.setattr(ffa.cli, "state_store", lambda: store)

    captured: dict[str, Any] = {}

    def fake_run_daily(settings: Any, leagues: list[str], **kwargs: Any) -> DailyResult:
        captured["leagues"] = list(leagues)
        return DailyResult(outcomes=[DailyOutcome("L1", "run-3", "success")], sent=None)

    monkeypatch.setattr(ffa.cli, "run_daily", fake_run_daily)
    result = runner.invoke(app, ["daily", "--dry-run", "--skip-if-succeeded-today"])
    assert result.exit_code == 0, result.output
    assert captured["leagues"] == ["L1"]


def test_already_succeeded_today_ignores_a_run_still_in_progress() -> None:
    """A run killed mid-flight (never finished) must not look like a success to the backup."""
    store = StateStore()
    store.start_run("L1", "daily")
    midnight = datetime.now(UTC) - timedelta(hours=1)
    assert ffa.cli._already_succeeded_today(store, "L1", midnight) is False


def test_already_succeeded_today_ignores_a_run_from_before_todays_midnight() -> None:
    store = StateStore(now=lambda: datetime(2026, 1, 15, 3, 0, tzinfo=UTC))
    store.finish_run(store.start_run("L1", "daily"), status="success")
    midnight = datetime(2026, 1, 15, 5, 0, tzinfo=UTC)  # after the run finished
    assert ffa.cli._already_succeeded_today(store, "L1", midnight) is False
