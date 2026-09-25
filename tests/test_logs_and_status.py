"""Structured logging, and ``ffa status``."""

import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from typer.testing import CliRunner

from ffa import cli
from ffa.config import Settings
from ffa.jobs.status import build_status, render
from ffa.logs import (
    JsonFormatter,
    RedactFilter,
    TextFormatter,
    configure_logging,
    current_context,
    log_context,
)
from ffa.preferences import Preferences
from ffa.sleeper.models import League
from ffa.store.state import StateStore

NOW = datetime(2026, 9, 24, 16, tzinfo=UTC)  # noon Eastern


# -- logging ---------------------------------------------------------------------------------------


def record(msg: str, *args: Any, **extra: Any) -> logging.LogRecord:
    rec = logging.makeLogRecord(
        {"name": "ffa.test", "levelname": "WARNING", "msg": msg, "args": args, **extra}
    )
    rec.ctx = current_context()
    return rec


def test_context_nests_and_unwinds() -> None:
    with log_context(job="pregame"):
        with log_context(league_id="L1", run_id="r1"):
            assert current_context() == {"job": "pregame", "league_id": "L1", "run_id": "r1"}
        assert current_context() == {"job": "pregame"}
    assert current_context() == {}


def test_a_json_line_carries_the_context_and_extra_fields() -> None:
    with log_context(job="daily", league_id="L2"):
        line = JsonFormatter().format(record("sent %d item(s)", 3, cost_usd=0.12))
    entry = json.loads(line)
    assert entry["msg"] == "sent 3 item(s)" and entry["level"] == "WARNING"
    assert (entry["job"], entry["league_id"], entry["cost_usd"]) == ("daily", "L2", 0.12)
    assert "args" not in entry and "ts" in entry


def test_text_lines_show_the_context_too() -> None:
    with log_context(league_id="L1"):
        assert TextFormatter().format(record("hi")) == "WARNING ffa.test: hi [league_id=L1]"


def test_secrets_are_redacted_from_every_message() -> None:
    rec = record("POST failed with token %s at %s", "sk-ant-secret-123", "https://hc.io/abc123")
    RedactFilter(["sk-ant-secret-123", "https://hc.io/abc123", ""]).filter(rec)
    assert rec.getMessage() == "POST failed with token [redacted] at [redacted]"


def test_configuring_twice_keeps_one_handler_and_leaves_others_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(_env_file=None, log_format="json", log_level="INFO")  # type: ignore[call-arg]
    configure_logging(settings)
    configure_logging(settings)
    ours = [h for h in logging.getLogger().handlers if h.get_name() == "ffa"]
    assert len(ours) == 1 and isinstance(ours[0].formatter, JsonFormatter)
    assert caplog.handler in logging.getLogger().handlers  # a test's capture survives
    assert logging.getLogger().level == logging.INFO
    logging.getLogger().removeHandler(ours[0])


# -- status ----------------------------------------------------------------------------------------


def league(lid: str, name: str) -> League:
    return League(league_id=lid, name=name, season="2026", status="in_season")


def seeded() -> StateStore:
    clock = {"now": NOW - timedelta(hours=5)}
    store = StateStore(now=lambda: clock["now"])
    store.upsert_league(league("L1", "Alpha"))
    store.upsert_league(league("L2", "Beta"))
    ok = store.start_run("L1", "daily")
    store.record_usage(ok, tokens=100, cost_usd=0.25)
    store.finish_run(ok)
    clock["now"] = NOW - timedelta(hours=1)
    slate = store.start_run("L1", "pregame@2026-09-24T17:00Z")
    store.record_usage(slate, cost_usd=0.10)
    store.finish_run(slate, degraded_flags=["push_failed"])
    clock["now"] = NOW - timedelta(days=3)
    old = store.start_run("L2", "daily")
    store.finish_run(old)
    return store


def test_status_shows_each_jobs_last_run_health_and_todays_spend() -> None:
    report = build_status(
        seeded(),
        ["L1", "L2", "L3"],
        now=NOW,
        timezone="America/New_York",
        cap=2.0,
        preferences=Preferences(),
    )
    by_id = {lg.league_id: lg for lg in report.leagues}
    assert set(by_id["L1"].runs) == {"daily", "pregame"}  # per-slate keys are one job
    assert (by_id["L1"].health, by_id["L1"].reason) == (
        "degraded",
        "pregame@2026-09-24T17:00Z: push_failed",
    )
    assert by_id["L2"].health == "stale" and "since" in by_id["L2"].reason
    assert by_id["L3"].health == "never run"
    assert report.spent_today == pytest.approx(0.35)  # both of today's runs, any league
    text = render(report)
    assert "Alpha (L1) — health: degraded" in text
    assert "Model spend today: $0.35 of the $2.00 daily cap" in text


def test_the_status_command_reads_only_the_store(monkeypatch: pytest.MonkeyPatch) -> None:
    store = seeded()
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", "L1,L2")
    monkeypatch.setattr(cli, "state_store", lambda: _Ctx(store))
    monkeypatch.setattr(cli, "_utcnow", lambda: NOW)
    monkeypatch.setattr(cli, "sleeper_client", _no_network)
    result = CliRunner().invoke(cli.app, ["status", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert [lg["league_id"] for lg in data["leagues"]] == ["L1", "L2"]
    assert data["leagues"][0]["last_runs"]["pregame"]["degraded_flags"] == ["push_failed"]
    text = CliRunner().invoke(cli.app, ["status"]).output
    assert "Beta (L2) — health: stale" in text


class _Ctx:
    def __init__(self, store: StateStore) -> None:
        self.store = store

    def __enter__(self) -> StateStore:
        return self.store

    def __exit__(self, *exc: object) -> None:
        return None


def _no_network(**_kwargs: Any) -> Any:
    raise AssertionError("ffa status must not touch the network")
