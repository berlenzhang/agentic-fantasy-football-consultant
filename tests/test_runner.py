"""jobs.runner: carrying out plans — the pre-kickoff skip, and live leverage end to end.

Sleeper is the real `SleeperClient` over `FixtureServer` with a small league made up here; the
schedule is the recorded 2026 excerpt. Week 3, Sunday 5:00 PM ET: the 1:00 games are over, LAR
plays at 8:20 PM and PHI on Monday night.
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
from ffa.jobs.orchestrator import JobType, Plan
from ffa.jobs.runner import Services, execute
from ffa.push.provider import PushError, PushMessage, PushResult
from ffa.sleeper import SleeperClient
from ffa.sleeper.models import League
from ffa.store.state import StateStore

GAMES = load_games()
LID, UID = "L9", "U9"
SUNDAY_5PM = datetime(2026, 9, 27, 17, 0, tzinfo=EASTERN)

LEAGUE = {
    "league_id": LID,
    "name": "Leverage League",
    "season": "2026",
    "status": "in_season",
    "roster_positions": ["WR", "BN"],
    "scoring_settings": {"rec_yd": 0.1},
}
PLAYERS = {
    "1": {"player_id": "1", "full_name": "Safe Starter", "position": "WR", "team": "LAR"},
    "3": {"player_id": "3", "full_name": "Monday Boom", "position": "WR", "team": "PHI"},
    "9": {"player_id": "9", "full_name": "Their Star", "position": "WR", "team": "KC"},
}
ROSTERS = [
    {"roster_id": 1, "league_id": LID, "owner_id": UID, "players": ["1", "3"], "starters": ["1"]},
    {"roster_id": 2, "league_id": LID, "owner_id": "U2", "players": ["9"], "starters": ["9"]},
]
MATCHUPS = [
    {"roster_id": 1, "matchup_id": 1, "points": 0.0, "starters": ["1"], "players": ["1", "3"]},
    {
        "roster_id": 2,
        "matchup_id": 1,
        "points": 30.0,
        "starters": ["9"],
        "players": ["9"],
        "players_points": {"9": 30.0},
    },
]
# consensus projections, in rec_yd (0.1 point a yard): Safe 5 points, Boom 20
CSV = "player,team,pos,rec_yd\nSafe Starter,LAR,WR,50\nMonday Boom,PHI,WR,200\n"


@pytest.fixture
def sleeper(
    server: FixtureServer, tmp_path: Path, sleeper_factory: Callable[[Path], SleeperClient]
) -> SleeperClient:
    server.overrides["user/manager9"] = {"user_id": UID, "username": "manager9"}
    server.overrides[f"league/{LID}"] = LEAGUE
    server.overrides[f"league/{LID}/rosters"] = ROSTERS
    server.overrides[f"league/{LID}/users"] = [{"user_id": UID, "display_name": "Nine"}]
    server.overrides[f"league/{LID}/matchups/3"] = MATCHUPS
    server.overrides["players/nfl"] = PLAYERS
    return sleeper_factory(tmp_path / "sleeper-cache")


class FakePush:
    name = "fake-push"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.sent: list[PushMessage] = []

    def send(self, message: PushMessage) -> PushResult:
        if self.fail:
            raise PushError("down", provider=self.name)
        self.sent.append(message)
        return PushResult(self.name, "p")

    def close(self) -> None:
        pass


def settings(tmp_path: Path) -> Settings:
    projections = tmp_path / "projections"
    projections.mkdir(exist_ok=True)
    (projections / "consensus.csv").write_text(CSV)
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        sleeper_username="manager9",
        anthropic_api_key="k",
        projections_dir=projections,
    )


def store_with_spread(tmp_path: Path) -> StateStore:
    store = StateStore(tmp_path / "ffa.sqlite")
    store.upsert_league(League.model_validate(LEAGUE))
    store.save_distribution_params(
        LID,
        position="WR",
        tier="WR1",
        role=None,
        season="2026",
        week_start=1,
        week_end=2,
        sample_size=5,
        payload={"residuals": [-5.0, 0.0, 5.0, 15.0, 30.0]},
    )
    return store


def services(sleeper: SleeperClient, store: StateStore, push: FakePush | None) -> Services:
    return Services(
        sleeper=sleeper,
        news=SimpleNamespace(collect=lambda *a, **k: NewsReport()),  # type: ignore[arg-type]
        store=store,
        email=SimpleNamespace(),  # leverage never emails
        agent_client=AgentClient(client=SimpleNamespace(), daily_cap_usd=1.0),
        push=push,
    )


LEVERAGE = Plan(JobType.LIVE_LEVERAGE, 2026, 3, "games on: live leverage")


def leverage(sleeper: SleeperClient, store: StateStore, push: FakePush | None, tmp: Path) -> Any:
    return execute(
        LEVERAGE, settings(tmp), [LID], services(sleeper, store, push), GAMES, SUNDAY_5PM
    )


def test_trailing_with_a_better_player_still_to_play_pushes_the_swap(
    sleeper: SleeperClient, tmp_path: Path
) -> None:
    store, push = store_with_spread(tmp_path), FakePush()
    outcome = leverage(sleeper, store, push, tmp_path)
    [league] = outcome.leverage
    assert league.status == "success" and league.line is not None
    assert "Start Monday Boom over Safe Starter" in league.line
    [message] = push.sent
    assert message.priority == "high" and "trailing 0.0-30.0" in message.body
    run = store.latest_run(LID, job_type="live_leverage")
    assert run is not None and run.status == "success"


def test_the_same_swap_is_pushed_once(sleeper: SleeperClient, tmp_path: Path) -> None:
    store, push = store_with_spread(tmp_path), FakePush()
    leverage(sleeper, store, push, tmp_path)
    again = leverage(sleeper, store, push, tmp_path)
    assert len(push.sent) == 1
    assert again.leverage[0].reason == "already pushed"


def test_a_failed_push_is_retried_on_the_next_poll(sleeper: SleeperClient, tmp_path: Path) -> None:
    store = store_with_spread(tmp_path)
    leverage(sleeper, store, FakePush(fail=True), tmp_path)
    push = FakePush()
    leverage(sleeper, store, push, tmp_path)
    assert len(push.sent) == 1


def test_no_projections_is_a_degraded_run_and_no_push(
    sleeper: SleeperClient, tmp_path: Path
) -> None:
    store, push = store_with_spread(tmp_path), FakePush()
    empty = settings(tmp_path)
    (empty.projections_dir / "consensus.csv").unlink()
    outcome = execute(LEVERAGE, empty, [LID], services(sleeper, store, push), GAMES, SUNDAY_5PM)
    assert outcome.leverage[0].status == "degraded" and push.sent == []


def test_a_pregame_slate_without_my_players_does_nothing(
    sleeper: SleeperClient, tmp_path: Path
) -> None:
    store = store_with_spread(tmp_path)
    # the 4:05 slate is ARI-SF, MIN-TB, BAL-DAL, LV-NO: none of LAR, PHI (mine) play in it
    slate = datetime(2026, 9, 27, 16, 5, tzinfo=EASTERN)
    plan = Plan(JobType.PREGAME, 2026, 3, "pregame", slate=slate)
    outcome = execute(
        plan, settings(tmp_path), [LID], services(sleeper, store, FakePush()), GAMES, SUNDAY_5PM
    )
    assert outcome.skipped == "none of your players are in this slate"
    assert store.latest_run(LID, job_type=plan.run_key) is None  # a later poll checks again


# -- the morning email lists what the transaction watch pushed -------------------------------------


class FakeEmail:
    name = "fake-email"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.sent: list[Any] = []

    def send(self, message: Any) -> Any:
        from ffa.email.provider import EmailError, SendResult

        if self.fail:
            raise EmailError("down", provider=self.name)
        self.sent.append(message)
        return SendResult(self.name, "m1")

    def close(self) -> None:
        pass


def morning(sleeper: SleeperClient, store: StateStore, email: FakeEmail, tmp: Path) -> Any:
    services = Services(
        sleeper=sleeper,
        news=SimpleNamespace(collect=lambda *a, **k: NewsReport()),  # type: ignore[arg-type]
        store=store,
        email=email,
        agent_client=AgentClient(client=SimpleNamespace(), daily_cap_usd=1.0),
    )
    plan = Plan(JobType.DAILY, 2026, 3, "Saturday: daily")
    return execute(plan, settings(tmp), [LID], services, GAMES, SUNDAY_5PM)


def test_pushed_alerts_appear_in_the_next_morning_email_once(
    sleeper: SleeperClient, tmp_path: Path
) -> None:
    store = store_with_spread(tmp_path)
    store.queue_watch_alert(
        LID,
        dedupe_key="trade:t9",
        kind="rival_trade",
        headline="Trade: Rival Two and Rival Three",
        detail="Rival Two gets Star.",
        sources=["https://api.sleeper.app/v1/league/L9/transactions/3"],
    )
    email = FakeEmail()
    morning(sleeper, store, email, tmp_path)
    assert "Trade: Rival Two and Rival Three" in email.sent[0].text
    assert store.unemailed_watch_alerts(LID) == []
    morning(sleeper, store, email, tmp_path)
    assert "Trade: Rival Two" not in email.sent[1].text  # already emailed yesterday


def test_an_email_that_fails_keeps_the_alerts_for_tomorrow(
    sleeper: SleeperClient, tmp_path: Path
) -> None:
    from ffa.email.provider import EmailError

    store = store_with_spread(tmp_path)
    store.queue_watch_alert(
        LID, dedupe_key="k", kind="standings", headline="Standings", detail="d", sources=["u"]
    )
    with pytest.raises(EmailError):
        morning(sleeper, store, FakeEmail(fail=True), tmp_path)
    assert len(store.unemailed_watch_alerts(LID)) == 1
