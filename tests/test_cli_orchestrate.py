"""`ffa orchestrate`: planning from the live-shaped inputs and handing plans to the runner.

The runner itself (`jobs/runner.py`) is stubbed: this file is about the CLI choosing the right
plan at the right moment, skipping handled slates, pinging (or not), and failing loudly when a
game-day poll can't see the schedule.
"""

from contextlib import nullcontext
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

import ffa.cli
from conftest import load_games
from ffa.cli import app
from ffa.data.schedule import EASTERN
from ffa.jobs.orchestrator import Plan
from ffa.jobs.runner import RunOutcome
from ffa.sleeper.models import NflState
from ffa.store.state import StateStore

runner = CliRunner()


class Ctx:
    def __init__(self, **attrs: Any) -> None:
        self.__dict__.update(attrs)

    def __enter__(self) -> "Ctx":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class Pings:
    def __init__(self) -> None:
        self.pings: list[str] = []

    def ping_success(self) -> None:
        self.pings.append("success")

    def ping_fail(self) -> None:
        self.pings.append("fail")

    def __enter__(self) -> "Pings":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.setenv("SLEEPER_USERNAME", "manager1")
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", "L1,L2")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key_test")
    state = SimpleNamespace(
        plans=[],
        pings=Pings(),
        schedule_error=None,
        now=datetime(2026, 9, 23, 12, tzinfo=EASTERN),
    )
    state.store = StateStore(now=lambda: state.now)  # the store and the CLI share one clock
    nfl = NflState(season="2026", season_type="regular", week=3)

    def schedule(*, refresh: bool = False) -> Ctx:
        def fetch(*, season: int) -> Any:
            if state.schedule_error is not None:
                raise state.schedule_error
            return load_games(season)

        return Ctx(fetch=fetch)

    def execute(plan: Plan, *args: Any) -> RunOutcome:
        state.plans.append(plan)
        return RunOutcome(plan, skipped="stubbed")

    monkeypatch.setattr(
        ffa.cli, "sleeper_client", lambda *, refresh=False: Ctx(get_nfl_state=lambda: nfl)
    )
    monkeypatch.setattr(ffa.cli, "news_service", lambda *, refresh=False: Ctx())
    monkeypatch.setattr(ffa.cli, "schedule_source", schedule)
    monkeypatch.setattr(ffa.cli, "execute", execute)
    monkeypatch.setattr(ffa.cli, "email_provider", lambda *, dry_run: Ctx(close=lambda: None))
    monkeypatch.setattr(ffa.cli, "push_provider", lambda *, dry_run: None)
    monkeypatch.setattr(ffa.cli, "weather_client", lambda: Ctx(close=lambda: None))
    # nullcontext: the CLI's `with` must not close the store between invocations in one test
    monkeypatch.setattr(ffa.cli, "state_store", lambda: nullcontext(state.store))
    monkeypatch.setattr(ffa.cli, "healthcheck_client", lambda: state.pings)
    monkeypatch.setattr(ffa.cli, "agent_client", lambda *, already_spent_usd: SimpleNamespace())
    return state


def at(monkeypatch: pytest.MonkeyPatch, when: datetime, world: SimpleNamespace) -> None:
    world.now = when
    monkeypatch.setattr(ffa.cli, "_utcnow", lambda: when)


def watched_recently(world: SimpleNamespace) -> None:
    for lid in ("L1", "L2"):
        world.store.finish_run(world.store.start_run(lid, "transaction_watch"))


def orchestrate(*args: str) -> Any:
    return runner.invoke(app, ["orchestrate", "--dry-run", *args])


def test_a_quiet_poll_does_nothing_and_pings_nothing(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, datetime(2026, 9, 23, 12, tzinfo=EASTERN), world)  # a Wednesday
    watched_recently(world)
    result = orchestrate("--trigger", "poll")
    assert result.exit_code == 0 and "nothing to do" in result.output
    assert world.plans == [] and world.pings.pings == []


def test_a_poll_at_t_minus_90_runs_the_pregame(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, datetime(2026, 9, 27, 11, 30, tzinfo=EASTERN), world)
    result = orchestrate("--trigger", "poll")
    assert result.exit_code == 0, result.output
    plan, watch = world.plans  # no watch has run yet, so one is due too
    assert plan.job.value == "pregame" and plan.run_key == "pregame@2026-09-27T17:00Z"
    assert watch.job.value == "transaction_watch"
    assert world.pings.pings == []  # polls never ping


def test_a_slate_every_league_already_handled_is_skipped(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    for lid in ("L1", "L2"):
        run_id = world.store.start_run(lid, "pregame@2026-09-27T17:00Z")
        world.store.finish_run(run_id)
    at(monkeypatch, datetime(2026, 9, 27, 12, tzinfo=EASTERN), world)  # the backup's window
    watched_recently(world)
    result = orchestrate("--trigger", "poll")
    assert "nothing to do" in result.output and world.plans == []


def test_the_morning_run_plans_by_weekday_and_pings(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, datetime(2026, 9, 22, 7, tzinfo=EASTERN), world)  # Tuesday
    result = orchestrate("--trigger", "morning")
    assert result.exit_code == 0, result.output
    assert [p.job.value for p in world.plans] == ["waiver_prep"]
    assert "Tuesday: waiver prep" in result.output
    assert world.pings.pings == ["success"]


def test_a_poll_without_the_schedule_fails_loudly(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ffa.data.news import SourceError

    world.schedule_error = SourceError("GitHub is down")
    at(monkeypatch, datetime(2026, 9, 27, 11, 30, tzinfo=EASTERN), world)
    result = orchestrate("--trigger", "poll")
    assert result.exit_code == 1 and "without the schedule" in result.output
    assert world.pings.pings == []


def test_the_morning_run_survives_a_missing_schedule(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ffa.data.news import SourceError

    world.schedule_error = SourceError("GitHub is down")
    at(monkeypatch, datetime(2026, 9, 22, 7, tzinfo=EASTERN), world)
    result = orchestrate("--trigger", "morning")
    assert result.exit_code == 0 and "planning without it" in result.output
    assert [p.job.value for p in world.plans] == ["waiver_prep"]


def test_an_unknown_trigger_is_refused(world: SimpleNamespace) -> None:
    result = orchestrate("--trigger", "hourly")
    assert result.exit_code == 2


def test_a_poll_runs_the_watch_only_when_it_is_due(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    at(monkeypatch, datetime(2026, 9, 23, 12, tzinfo=EASTERN), world)  # a quiet Wednesday
    orchestrate("--trigger", "poll")
    assert [p.job.value for p in world.plans] == ["transaction_watch"]
    world.plans.clear()
    watched_recently(world)
    at(monkeypatch, datetime(2026, 9, 23, 13, tzinfo=EASTERN), world)  # an hour later
    orchestrate("--trigger", "poll")
    assert world.plans == []
    at(monkeypatch, datetime(2026, 9, 23, 15, tzinfo=EASTERN), world)  # three hours later
    orchestrate("--trigger", "poll")
    assert [p.job.value for p in world.plans] == ["transaction_watch"]
