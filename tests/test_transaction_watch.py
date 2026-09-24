"""The transaction watch: the alert rules on their own, then polls end to end over a fixture
Sleeper — the silent first backfill, one alert per new event, dedupe, push, and the email queue."""

import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import FixtureServer
from ffa.config import Settings
from ffa.data.schedule import EASTERN
from ffa.jobs.transaction_watch import (
    LeagueView,
    deadline_alert,
    notable_rule,
    run_transaction_watch,
    standings_alerts,
    transaction_alerts,
    waiver_targets,
)
from ffa.push.provider import PushError, PushMessage, PushResult
from ffa.sleeper import SleeperClient
from ffa.sleeper.models import League, Player, Roster, Transaction
from ffa.store.state import StateStore

LID, ME = "W1", "U1"
NOW = datetime(2026, 10, 7, 9, tzinfo=EASTERN)

LEAGUE = {
    "league_id": LID,
    "name": "Watch League",
    "season": "2026",
    "status": "in_season",
    "roster_positions": ["QB", "WR", "BN"],
    "settings": {"playoff_teams": 2, "trade_deadline": 10},
}
PLAYERS = {
    "star": {
        "player_id": "star",
        "full_name": "Star Receiver",
        "position": "WR",
        "team": "CIN",
        "search_rank": 12,
    },
    "scrub": {
        "player_id": "scrub",
        "full_name": "Deep Bench",
        "position": "WR",
        "team": "NYJ",
        "search_rank": 480,
    },
    "target": {
        "player_id": "target",
        "full_name": "Waiver Target",
        "position": "WR",
        "team": "TEN",
        "search_rank": 300,
    },
    "qb1": {
        "player_id": "qb1",
        "full_name": "My Quarterback",
        "position": "QB",
        "team": "KC",
        "search_rank": 5,
    },
}


def roster(
    rid: int, owner: str, players: list[str], wins: int, losses: int, pts: int
) -> dict[str, Any]:
    return {
        "roster_id": rid,
        "league_id": LID,
        "owner_id": owner,
        "players": players,
        "starters": players[:2],
        "settings": {"wins": wins, "losses": losses, "fpts": pts},
    }


ROSTERS = [
    roster(1, ME, ["qb1"], 3, 2, 500),
    roster(2, "U2", ["star"], 4, 1, 520),
    roster(3, "U3", ["target"], 2, 3, 480),
]
USERS = [
    {"user_id": ME, "display_name": "me"},
    {"user_id": "U2", "display_name": "rival2", "metadata": {"team_name": "Rival Two"}},
    {"user_id": "U3", "display_name": "rival3", "metadata": {"team_name": "Rival Three"}},
]


def txn(
    tid: str,
    kind: str,
    rosters: list[int],
    *,
    adds: dict[str, int] | None = None,
    drops: dict[str, int] | None = None,
    status: str = "complete",
    bid: int | None = None,
    leg: int = 5,
) -> dict[str, Any]:
    return {
        "transaction_id": tid,
        "type": kind,
        "status": status,
        "leg": leg,
        "created": 1_790_000_000_000 + int(tid[1:] or 0),
        "roster_ids": rosters,
        "adds": adds,
        "drops": drops,
        "settings": {"waiver_bid": bid} if bid is not None else None,
        "draft_picks": [],
        "waiver_budget": [],
    }


# -- the rules ----------------------------------------------------------------------------------


def view(
    targets: frozenset[str] = frozenset(), rosters: list[dict[str, Any]] | None = None
) -> LeagueView:
    players = {pid: Player.model_validate(p) for pid, p in PLAYERS.items()}
    return LeagueView(
        league=League.model_validate(LEAGUE),
        rosters=[Roster.model_validate(r) for r in (rosters or ROSTERS)],
        my_roster_id=1,
        names={1: "Me", 2: "Rival Two", 3: "Rival Three"},
        players=players,
        notable=lambda pid: pid in ("star", "target"),
        targets=targets,
    )


def alerts_for(*txns: dict[str, Any], **kw: Any) -> list[tuple[str, str]]:
    found = transaction_alerts([Transaction.model_validate(t) for t in txns], view(**kw))
    return [(a.kind, a.headline) for a in found]


def test_a_rival_trade_says_who_got_what() -> None:
    [alert] = transaction_alerts(
        [Transaction.model_validate(txn("t1", "trade", [2, 3], adds={"star": 3, "target": 2}))],
        view(),
    )
    assert alert.kind == "rival_trade" and alert.headline == "Trade: Rival Two and Rival Three"
    assert alert.detail == (
        "Rival Two gets Waiver Target (WR, TEN). Rival Three gets Star Receiver (WR, CIN)."
    )


def test_my_own_moves_never_alert() -> None:
    assert alerts_for(txn("t1", "trade", [1, 2], adds={"star": 1, "qb1": 2})) == []
    assert alerts_for(txn("t2", "waiver", [1], adds={"star": 1}, bid=20)) == []


def test_a_rival_claiming_my_target_is_urgent() -> None:
    [alert] = transaction_alerts(
        [Transaction.model_validate(txn("t1", "waiver", [2], adds={"target": 2}, bid=14))],
        view(targets=frozenset({"target"})),
    )
    assert alert.kind == "target_claimed" and alert.urgent
    assert alert.headline == "Rival Two claimed Waiver Target (WR, TEN), a player you targeted"
    assert "for a $14 bid" in alert.detail


def test_claims_and_pickups_alert_only_for_notable_players() -> None:
    assert alerts_for(txn("t1", "waiver", [2], adds={"star": 2}, bid=3)) == [
        ("rival_claim", "Rival Two added Star Receiver (WR, CIN)")
    ]
    assert alerts_for(txn("t2", "free_agent", [3], adds={"scrub": 3})) == []
    assert alerts_for(txn("t3", "waiver", [2], adds={"star": 2}, bid=3, status="failed")) == []


def test_a_notable_drop_alerts_only_while_he_is_still_a_free_agent() -> None:
    free = [
        roster(1, ME, ["qb1"], 3, 2, 500),
        roster(2, "U2", [], 4, 1, 520),
        roster(3, "U3", ["target"], 2, 3, 480),
    ]
    assert alerts_for(txn("t1", "free_agent", [2], drops={"star": 2}), rosters=free) == [
        ("notable_drop", "Star Receiver (WR, CIN) was dropped — now a free agent")
    ]
    # already picked back up (he's on a roster now): nothing to act on
    assert alerts_for(txn("t2", "free_agent", [2], drops={"star": 2})) == []


def test_an_unknown_status_is_logged_as_a_possible_proposal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        assert alerts_for(txn("t1", "trade", [1, 2], status="proposed")) == []
    assert "possibly a pending proposal" in caplog.text


def test_standings_alert_when_i_cross_the_playoff_line() -> None:
    before = [Roster.model_validate(r) for r in ROSTERS]  # I'm 2nd of 3: in (top 2)
    after = [
        roster(1, ME, ["qb1"], 3, 3, 610),
        roster(2, "U2", ["star"], 5, 1, 640),
        roster(3, "U3", ["target"], 4, 2, 600),
    ]
    [alert] = standings_alerts(before, view(rosters=after), week=6)
    assert alert.headline == "Standings: you're 3 of 3 (3-3)"
    assert "You dropped from 2nd to 3rd" in alert.detail
    assert "You've fallen out of the playoff spots (top 2)." in alert.detail
    assert "1 game(s) behind Rival Three (4-2)" in alert.detail
    assert standings_alerts(before, view(), week=6) == []  # nothing moved


@pytest.mark.parametrize(
    ("left", "stage"),
    [
        (timedelta(days=10), None),
        (timedelta(days=6), 7),
        (timedelta(days=2, hours=5), 3),
        (timedelta(hours=12), 1),
        (timedelta(hours=-1), None),
    ],
)
def test_deadline_countdown_stages(left: timedelta, stage: int | None) -> None:
    alert = deadline_alert(view(), NOW + left, now=NOW, week=8)
    if stage is None:
        assert alert is None
    else:
        assert alert is not None and alert.headline.startswith(f"Trade deadline in {stage} day")
        assert alert.urgent is (stage == 1) and "Sleeper lists week 10" in alert.detail


def test_without_a_deadline_setting_only_the_week_is_known() -> None:
    assert deadline_alert(view(), None, now=NOW, week=8) is None
    alert = deadline_alert(view(), None, now=NOW, week=9)
    assert alert is not None and alert.headline == "Trade deadline: week 10"
    no_deadline = view()
    league = no_deadline.league.model_copy(
        update={"settings": no_deadline.league.settings.model_copy(update={"trade_deadline": 99})}
    )
    assert (
        deadline_alert(LeagueView(**{**vars(no_deadline), "league": league}), None, now=NOW, week=9)
        is None
    )


def test_notable_falls_back_to_sleepers_popularity_rank() -> None:
    players = {pid: Player.model_validate(p) for pid, p in PLAYERS.items()}
    rule = notable_rule(League.model_validate(LEAGUE), ["qb1"], players, {}, [], 5)
    assert rule("star") and not rule("scrub") and not rule("unknown")


def test_targets_are_the_latest_waiver_advice_except_passes(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.sqlite", now=lambda: NOW)
    run_id = store.start_run(LID, "waiver_prep")
    store.save_recommendation(
        league_id=LID,
        run_id=run_id,
        agent="waiver",
        sources=[],
        payload=[
            {"add": "target", "tier": "low: $1-$5"},
            {"add": "scrub", "tier": "pass (don't claim)"},
        ],
    )
    assert waiver_targets(store, LID, NOW) == {"target"}
    assert waiver_targets(store, LID, NOW + timedelta(days=8)) == frozenset()  # stale advice


# -- polls end to end ---------------------------------------------------------------------------


class Push:
    name = "fake"

    def __init__(self) -> None:
        self.sent: list[PushMessage] = []
        self.fail = False

    def send(self, message: PushMessage) -> PushResult:
        if self.fail:
            raise PushError("down", provider="fake")
        self.sent.append(message)
        return PushResult("fake", "x")

    def close(self) -> None:
        pass


@pytest.fixture
def world(
    server: FixtureServer, tmp_path: Path, sleeper_factory: Callable[[Path], SleeperClient]
) -> Any:
    server.overrides["user/watcher"] = {"user_id": ME, "username": "watcher"}
    server.overrides[f"league/{LID}"] = LEAGUE
    server.overrides[f"league/{LID}/rosters"] = ROSTERS
    server.overrides[f"league/{LID}/users"] = USERS
    server.overrides["players/nfl"] = PLAYERS
    for week in range(0, 6):
        server.overrides[f"league/{LID}/transactions/{week}"] = []
    server.overrides[f"league/{LID}/transactions/2"] = [
        txn("t1", "waiver", [2], adds={"star": 2}, bid=30, leg=2)
    ]
    clock = {"now": NOW}
    store = StateStore(tmp_path / "s.sqlite", now=lambda: clock["now"])
    settings = Settings(
        _env_file=None,
        sleeper_username="watcher",  # type: ignore[call-arg]
        ros_projections_dir=tmp_path / "none",
    )
    push = Push()
    polls = [0]

    def poll(**kw: Any) -> Any:
        # a fresh client each poll: Sleeper's own 5-minute cache would hide the next change
        polls[0] += 1
        sleeper = sleeper_factory(tmp_path / f"cache-{polls[0]}")
        return run_transaction_watch(
            settings,
            [LID],
            sleeper=sleeper,
            store=store,
            push=push,
            games=[],
            week=5,
            season=2026,
            now=clock["now"],
            **kw,
        )

    return SimpleNamespace(server=server, store=store, push=push, poll=poll, clock=clock)


def test_the_first_poll_backfills_silently_and_records_tendencies(world: Any) -> None:
    [outcome] = world.poll()
    assert outcome.seeded and outcome.alerts == [] and world.push.sent == []
    assert [t.transaction_id for t in world.store.transactions(LID)] == ["t1"]
    rival = {t.roster_id: t for t in world.store.latest_tendencies(LID)}[2]
    assert rival.metrics["waiver_claims_won"] == 1 and rival.metrics["faab_spent"] == 30
    assert rival.metrics["activity"] == "high"
    assert len(world.store.latest_roster_snapshots(LID)) == 3  # standings baseline


def test_a_new_event_alerts_once_is_pushed_and_waits_for_the_email(world: Any) -> None:
    world.poll()
    world.server.overrides[f"league/{LID}/transactions/5"] = [
        txn("t2", "trade", [2, 3], adds={"star": 3, "target": 2})
    ]
    [outcome] = world.poll()
    assert [a.kind for a in outcome.alerts] == ["rival_trade"]
    [message] = world.push.sent
    assert message.body == "Watch League: Trade: Rival Two and Rival Three"
    assert message.priority == "default"
    [queued] = world.store.unemailed_watch_alerts(LID)
    assert queued.kind == "rival_trade"
    [again] = world.poll()  # the same trade on the next poll: nothing new
    assert again.alerts == [] and len(world.push.sent) == 1


def test_a_failed_push_is_retried_and_queued_only_once(world: Any) -> None:
    world.poll()
    world.server.overrides[f"league/{LID}/transactions/5"] = [
        txn("t2", "trade", [2, 3], adds={"star": 3, "target": 2})
    ]
    world.push.fail = True
    world.poll()
    world.push.fail = False
    [outcome] = world.poll()
    assert len(outcome.alerts) == 1 and len(world.push.sent) == 1
    assert len(world.store.unemailed_watch_alerts(LID)) == 1


def test_a_standings_move_alerts_and_saves_new_standings(world: Any) -> None:
    world.poll()
    world.server.overrides[f"league/{LID}/rosters"] = [
        roster(1, ME, ["qb1"], 3, 3, 610),
        roster(2, "U2", ["star"], 5, 1, 640),
        roster(3, "U3", ["target"], 4, 2, 600),
    ]
    [outcome] = world.poll()
    assert [a.kind for a in outcome.alerts] == ["standings"]
    assert len(world.store.latest_roster_snapshots(LID)) == 3


def test_the_deadline_setting_drives_one_alert_per_stage(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        timezone="America/New_York",  # type: ignore[call-arg]
        trade_deadline=f"{LID}=2026-10-10 12:00",
    )
    deadline = settings.trade_deadline_for(LID)
    assert deadline == datetime(2026, 10, 10, 12, tzinfo=EASTERN)
    week_out = deadline_alert(view(), deadline, now=NOW, week=8)
    day_out = deadline_alert(view(), deadline, now=deadline - timedelta(hours=20), week=9)
    assert week_out is not None and week_out.headline == "Trade deadline in 7 days"
    assert day_out is not None and day_out.urgent and week_out.key != day_out.key
    store = StateStore(tmp_path / "s.sqlite")
    assert store.mark_sent(LID, week_out.key, "watch")
    assert not store.mark_sent(LID, week_out.key, "watch")  # the next poll: already sent
    with pytest.raises(ValueError, match="YYYY-MM-DD HH:MM"):
        Settings(_env_file=None, trade_deadline="Nov 18").trade_deadline_for(LID)  # type: ignore[call-arg]


# -- the store's side ------------------------------------------------------------------------------


def test_tendencies_are_appended_only_when_they_change(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.sqlite")
    assert store.save_tendency(LID, 2, owner_id="U2", week=5, metrics={"trades": 1})
    assert not store.save_tendency(LID, 2, owner_id="U2", week=5, metrics={"trades": 1})
    assert store.save_tendency(LID, 2, owner_id="U2", week=6, metrics={"trades": 2})
    assert [t.metrics["trades"] for t in store.tendency_history(LID, 2)] == [2, 1]


def test_a_transaction_seen_again_is_new_only_if_its_status_changed(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.sqlite")
    first = Transaction.model_validate(txn("t1", "waiver", [2], adds={"star": 2}, status="pending"))
    assert store.record_transactions(LID, [first]) == [first]
    assert store.record_transactions(LID, [first]) == []
    done = first.model_copy(update={"status": "complete"})
    assert store.record_transactions(LID, [done]) == [done]
    assert [t.status for t in store.transactions(LID)] == ["complete"]


def test_queued_alerts_are_listed_until_emailed(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.sqlite")
    kw = {"kind": "rival_trade", "headline": "Trade", "detail": "d", "sources": ["u"]}
    assert store.queue_watch_alert(LID, dedupe_key="trade:t1", **kw)  # type: ignore[arg-type]
    assert not store.queue_watch_alert(LID, dedupe_key="trade:t1", **kw)  # type: ignore[arg-type]
    [alert] = store.unemailed_watch_alerts(LID)
    store.mark_watch_alerts_emailed([alert.id])
    assert store.unemailed_watch_alerts(LID) == []
