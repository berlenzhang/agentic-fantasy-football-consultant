"""Two leagues, end to end through the Orchestrator's runner (``jobs/runner.execute``).

One manager in two leagues, sharing a player, with different preferences per league. A Thursday
lock reminder runs the whole path — Sleeper ingest, the gate, research, the Scout and Lineup
agent, the email with feedback links — and everything must stay per league (rule 5): runs,
sections, notes, dedupe keys, feedback tokens, status. Then a second identical run sends
nothing, and a league Sleeper can't serve fails alone.
"""

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import FixtureServer, load_games
from ffa.agents.base import AgentClient
from ffa.config import Settings
from ffa.data.news_service import NewsReport
from ffa.data.schedule import EASTERN
from ffa.email.provider import OutboundEmail, SendResult
from ffa.jobs.orchestrator import JobType, Plan
from ffa.jobs.runner import Services, execute
from ffa.jobs.status import build_status
from ffa.preferences import Preferences
from ffa.sleeper import SleeperClient
from ffa.store.state import StateStore
from ffa.validate.gate import SLEEPER_INJURIES

GAMES = load_games()
QUIET_NEWS = NewsReport(sources_ok=[SLEEPER_INJURIES])  # up, and nothing about these players
THURSDAY_9AM = datetime(2026, 9, 24, 9, 0, tzinfo=EASTERN)  # before week 3's first kickoff
UID = "U1"
LEAGUES = {
    "L1": {"name": "Alpha League", "mine": ["shared", "a_only"], "theirs": ["a_opp"]},
    "L2": {"name": "Beta League", "mine": ["shared", "b_only"], "theirs": ["b_opp"]},
}
PLAYERS = {
    "shared": {"player_id": "shared", "full_name": "Shared Star", "position": "WR", "team": "KC"},
    "a_only": {"player_id": "a_only", "full_name": "Alpha Bench", "position": "WR", "team": "MIA"},
    "b_only": {"player_id": "b_only", "full_name": "Beta Bench", "position": "WR", "team": "BUF"},
    "a_opp": {"player_id": "a_opp", "full_name": "Alpha Rival", "position": "WR", "team": "LAC"},
    "b_opp": {"player_id": "b_opp", "full_name": "Beta Rival", "position": "WR", "team": "DET"},
}
CSV = (
    "player,team,pos,rec_yd\n"
    "Shared Star,KC,WR,150\nAlpha Bench,MIA,WR,90\nBeta Bench,BUF,WR,80\n"
    "Alpha Rival,LAC,WR,120\nBeta Rival,DET,WR,110\n"
)
PREFERENCES = """
defaults:
  risk_tolerance: balanced
leagues:
  L1: {risk_tolerance: conservative}
  L2: {risk_tolerance: aggressive, untouchable_players: [Beta Bench]}
"""


def install(server: FixtureServer, *, broken: str | None = None) -> None:
    server.overrides["user/manager1"] = {"user_id": UID, "username": "manager1"}
    server.overrides["players/nfl"] = PLAYERS
    server.overrides["state/nfl"] = {"season": "2026", "season_type": "regular", "week": 3}
    for lid, spec in LEAGUES.items():
        if lid == broken:
            continue  # unknown paths answer 404, as Sleeper does
        server.overrides[f"league/{lid}"] = {
            "league_id": lid,
            "name": spec["name"],
            "season": "2026",
            "status": "in_season",
            "roster_positions": ["WR", "BN"],
            "scoring_settings": {"rec_yd": 0.1},
        }
        server.overrides[f"league/{lid}/rosters"] = [
            {
                "roster_id": 1,
                "league_id": lid,
                "owner_id": UID,
                "players": spec["mine"],
                "starters": [spec["mine"][1]],
            },
            {
                "roster_id": 2,
                "league_id": lid,
                "owner_id": "U2",
                "players": spec["theirs"],
                "starters": spec["theirs"],
            },
        ]
        server.overrides[f"league/{lid}/users"] = [
            {"user_id": UID, "display_name": "Me", "metadata": {"team_name": f"{lid} Team"}}
        ]
        server.overrides[f"league/{lid}/matchups/3"] = [
            {
                "roster_id": 1,
                "matchup_id": 1,
                "starters": [spec["mine"][1]],
                "players": spec["mine"],
            },
            {
                "roster_id": 2,
                "matchup_id": 1,
                "starters": spec["theirs"],
                "players": spec["theirs"],
            },
        ]


class FakeEmail:
    name = "fake-email"

    def __init__(self) -> None:
        self.sent: list[OutboundEmail] = []

    def send(self, message: OutboundEmail) -> SendResult:
        self.sent.append(message)
        return SendResult(self.name, f"m{len(self.sent)}")

    def close(self) -> None:
        pass


class NoModel:
    """Nothing in this week has news, so no agent may be called."""

    def create(self, **_kwargs: Any) -> Any:
        raise AssertionError("no model call expected")


def settings(tmp_path: Path) -> Settings:
    projections = tmp_path / "projections"
    projections.mkdir(exist_ok=True)
    (projections / "consensus.csv").write_text(CSV)
    (tmp_path / "prefs.yaml").write_text(PREFERENCES)
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        sleeper_username="manager1",
        sleeper_league_ids="L1,L2",
        anthropic_api_key="k",
        email_to="me@example.test",
        projections_dir=projections,
        preferences_file=tmp_path / "prefs.yaml",
        feedback_ntfy_topic="ffa-votes-test-topic",
        forecasters_enabled=False,  # this test is about orchestration, not the forecasters
    )


@pytest.fixture
def run(
    server: FixtureServer, tmp_path: Path, sleeper_factory: Callable[[Path], SleeperClient]
) -> Callable[..., Any]:
    store = StateStore(tmp_path / "ffa.sqlite")
    email = FakeEmail()

    def go(*, broken: str | None = None) -> Any:
        install(server, broken=broken)
        services = Services(
            sleeper=sleeper_factory(tmp_path / f"cache-{broken}"),
            news=SimpleNamespace(collect=lambda *a, **k: QUIET_NEWS),  # type: ignore[arg-type]
            store=store,
            email=email,
            agent_client=AgentClient(client=SimpleNamespace(messages=NoModel()), daily_cap_usd=1),
        )
        plan = Plan(JobType.LOCK_REMINDER, 2026, 3, "Thursday: lock reminder")
        outcome = execute(plan, settings(tmp_path), ["L1", "L2"], services, GAMES, THURSDAY_9AM)
        return outcome, store, email

    return go


def test_two_leagues_one_email_everything_per_league(run: Callable[..., Any]) -> None:
    outcome, store, email = run()
    daily = outcome.daily
    assert [(o.league_id, o.status) for o in daily.outcomes] == [
        ("L1", "success"),
        ("L2", "success"),
    ]
    [message] = email.sent
    assert "Alpha League" in message.html and "Beta League" in message.html
    assert message.idempotency_key.startswith("lock_reminder:2026-09-24:L1-L2:")

    # each league ran its own lineup, under its own preferences
    for lid in ("L1", "L2"):
        run_ = store.latest_run(lid, job_type="lock_reminder")
        assert run_ is not None and run_.status == "success"
    assert "Risk tolerance: conservative" in message.text.split("Beta League")[0]
    assert "Risk tolerance: aggressive" in message.text.split("Beta League")[1]

    # feedback tokens are issued per league, under that league's run
    rows = store.connection.execute(
        "SELECT league_id, run_id FROM feedback_links ORDER BY league_id"
    ).fetchall()
    assert {r["league_id"] for r in rows} == {"L1", "L2"}
    for row in rows:
        assert row["run_id"] == store.latest_run(row["league_id"], "lock_reminder").run_id
    assert "ffa-votes-test-topic/publish?m=fb%3A" in message.html

    # rule 5 in the store: every dedupe row belongs to the league it describes
    sent = store.connection.execute("SELECT league_id, dedupe_key FROM alerts_sent").fetchall()
    assert {r["league_id"] for r in sent} == {"L1", "L2"}
    assert all(r["dedupe_key"].startswith(("digest:", "lineup:")) for r in sent)

    report = build_status(
        store,
        ["L1", "L2"],
        now=THURSDAY_9AM,
        timezone="America/New_York",
        cap=2.0,
        preferences=Preferences(),
    )
    assert [(lg.league_id, lg.health) for lg in report.leagues] == [("L1", "ok"), ("L2", "ok")]


def test_a_second_identical_run_sends_nothing(run: Callable[..., Any]) -> None:
    run()
    outcome, store, email = run()
    assert len(email.sent) == 1  # the same digest, same job, same day: sent once
    assert outcome.daily.sent.provider == "already_sent"
    assert store.latest_run("L2", job_type="lock_reminder").status == "success"


def test_a_league_sleeper_cant_serve_fails_alone(run: Callable[..., Any]) -> None:
    outcome, store, email = run(broken="L2")
    statuses = {o.league_id: o.status for o in outcome.daily.outcomes}
    assert statuses == {"L1": "success", "L2": "failed"}
    failed = store.latest_run("L2", job_type="lock_reminder")
    assert failed is not None and failed.status == "failed"
    assert failed.degraded_flags[0].startswith("sleeper:")
    [message] = email.sent
    assert "Alpha League" in message.html and "Beta League" not in message.html
    assert message.idempotency_key.startswith("lock_reminder:2026-09-24:L1:")
