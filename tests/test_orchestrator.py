"""jobs.orchestrator: which job runs when, over the real recorded 2026 schedule (weeks 3-4).

Week 3: Thu 9/24 8:15 PM ET (ATL at GB); Sunday 9/27 at 1:00, 4:05, 4:25, 8:20 PM ET; Monday
9/28 8:15 PM ET. Week 4 opens with a 9:30 AM ET London game on Sunday 10/4.
"""

from datetime import datetime, timedelta

import pytest

from conftest import load_games
from ffa.data.schedule import EASTERN
from ffa.jobs.orchestrator import JobType, plan_morning, plan_poll, sunday_slates
from ffa.sleeper.models import NflState

GAMES = load_games()
REGULAR = NflState(season="2026", season_type="regular", week=3)
TZ = "America/New_York"
NOT_DUE = datetime(2100, 1, 1, tzinfo=EASTERN)  # a watch "just ran": keeps it out of the way


def et(month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, month, day, hour, minute, tzinfo=EASTERN)


def poll(now: datetime, *, handled: set[str] | None = None, live: bool = False) -> list[str]:
    done = handled or set()
    plans = plan_poll(
        now,
        state=REGULAR,
        games=GAMES,
        handled=lambda key: key in done,
        live_leverage=live,
        last_watch=NOT_DUE,
    )
    return [p.job.value for p in plans]


# -- the morning run ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("day", "job", "week"),
    [
        (22, JobType.WAIVER_PREP, 3),  # Tuesday
        (23, JobType.ROSTER_AUDIT, 3),  # Wednesday: the weekly audit, plus the lock reminder
        (24, JobType.TRADE_IDEAS, 3),  # Thursday: trade ideas, plus the lock reminder
        (25, JobType.LOCK_REMINDER, 3),  # Friday
        (26, JobType.DAILY, 3),  # Saturday
        (27, JobType.DAILY, 3),  # Sunday morning: game-day polls do the lineup
        (28, JobType.MONDAY_RECAP, 3),  # Monday: week 3 still has Monday night to play
        (29, JobType.WAIVER_PREP, 4),  # the next Tuesday: week 3 is over
    ],
)
def test_the_morning_job_follows_the_weekday(day: int, job: JobType, week: int) -> None:
    plan = plan_morning(et(9, day, 7), timezone=TZ, state=REGULAR, games=GAMES)
    assert (plan.job, plan.week) == (job, week)


def test_the_weekday_is_the_configured_timezones() -> None:
    # 1:30 AM Tuesday in New York is still Monday evening in Los Angeles
    now = et(9, 29, 1, 30)
    assert plan_morning(now, timezone=TZ, state=REGULAR, games=GAMES).job is JobType.WAIVER_PREP
    la = plan_morning(now, timezone="America/Los_Angeles", state=REGULAR, games=GAMES)
    assert la.job is JobType.MONDAY_RECAP


@pytest.mark.parametrize("season_type", ["pre", "off"])
def test_out_of_season_is_always_the_plain_daily(season_type: str) -> None:
    state = NflState(season="2026", season_type=season_type, week=0)
    plan = plan_morning(et(9, 22, 7), timezone=TZ, state=state, games=GAMES)
    assert plan.job is JobType.DAILY
    game_day = plan_poll(
        et(9, 27, 11, 30),
        state=state,
        games=GAMES,
        handled=lambda _: False,
        live_leverage=True,
        last_watch=NOT_DUE,
    )
    assert game_day == []


def test_each_job_names_the_agents_it_runs() -> None:
    lock = plan_morning(et(9, 25, 7), timezone=TZ, state=REGULAR, games=GAMES)  # Friday
    assert lock.agents == {"news_agent", "editor", "lineup_agent"}
    trades = plan_morning(et(9, 24, 7), timezone=TZ, state=REGULAR, games=GAMES)  # Thursday
    assert trades.agents == {"news_agent", "editor", "lineup_agent", "trade_analyst"}
    assert {"trades", "lock_list"} <= trades.steps and trades.run_key == "trade_ideas"
    waiver = plan_morning(et(9, 22, 7), timezone=TZ, state=REGULAR, games=GAMES)
    assert waiver.agents == {"news_agent", "editor", "waiver_agent", "roster_planner"}
    assert {"waivers", "byes"} <= waiver.steps
    [pregame] = plan_poll(
        et(9, 27, 11, 30), state=REGULAR, games=GAMES, handled=lambda _: False, last_watch=NOT_DUE
    )
    assert {"inactives", "weather", "lineup_agent", "push", "email"} <= pregame.steps


# -- Sunday pre-kickoff -------------------------------------------------------------------------


def test_kickoffs_minutes_apart_are_one_slate() -> None:
    week3 = [g for g in GAMES if g.week == 3]
    slates = [s.astimezone(EASTERN).strftime("%H:%M") for s in sunday_slates(week3)]
    assert slates == ["13:00", "16:05", "20:20"]  # 4:05 and 4:25 share the 4:05 run


@pytest.mark.parametrize(
    ("minutes_before", "jobs"),
    [
        (120, []),  # too early
        (105, ["pregame"]),  # the window opens at T-105 (inclusive)
        (90, ["pregame"]),
        (76, ["pregame"]),
        (75, ["pregame_backup"]),  # 30 minutes after T-90 (+/- a poll)
        (46, ["pregame_backup"]),
        (45, []),  # too late for either
    ],
)
def test_pregame_runs_at_t_minus_90_with_a_backup_30_minutes_later(
    minutes_before: int, jobs: list[str]
) -> None:
    assert poll(et(9, 27, 13) - timedelta(minutes=minutes_before)) == jobs


def test_a_handled_slate_is_not_run_again() -> None:
    [plan] = plan_poll(
        et(9, 27, 11, 30), state=REGULAR, games=GAMES, handled=lambda _: False, last_watch=NOT_DUE
    )
    assert plan.run_key == "pregame@2026-09-27T17:00Z"
    assert poll(et(9, 27, 11, 30), handled={plan.run_key}) == []
    assert poll(et(9, 27, 12), handled={plan.run_key}) == []  # the backup is skipped too


def test_the_primary_and_its_backup_share_a_run_key() -> None:
    [primary] = plan_poll(
        et(9, 27, 11, 30), state=REGULAR, games=GAMES, handled=lambda _: False, last_watch=NOT_DUE
    )
    [backup] = plan_poll(
        et(9, 27, 12), state=REGULAR, games=GAMES, handled=lambda _: False, last_watch=NOT_DUE
    )
    assert backup.job is JobType.PREGAME_BACKUP and backup.run_key == primary.run_key


def test_the_late_slate_and_a_london_morning_get_their_own_runs() -> None:
    [late] = plan_poll(
        et(9, 27, 14, 35), state=REGULAR, games=GAMES, handled=lambda _: False, last_watch=NOT_DUE
    )
    assert late.slate == et(9, 27, 16, 5)
    [london] = plan_poll(
        et(10, 4, 8), state=REGULAR, games=GAMES, handled=lambda _: False, last_watch=NOT_DUE
    )
    assert london.slate == et(10, 4, 9, 30) and london.week == 4


def test_no_pregame_for_thursday_or_monday_night() -> None:
    assert poll(et(9, 24, 18, 45)) == []  # T-90 for Thursday night
    assert poll(et(9, 28, 18, 45)) == []  # T-90 for Monday night


# -- live leverage ------------------------------------------------------------------------------


def test_live_leverage_is_off_unless_enabled() -> None:
    assert poll(et(9, 27, 14), live=False) == []


@pytest.mark.parametrize(
    ("now", "on"),
    [
        (et(9, 27, 11), False),  # Sunday before any Sunday kickoff (Thursday's game is over)
        (et(9, 27, 14), True),  # early games on, later games still to come
        (et(9, 27, 22), True),  # Sunday night: Monday's game still to come
        (et(9, 28, 12), True),  # Monday daytime: chase with a Monday night player
        (et(9, 28, 21), False),  # Monday night's game has started: nobody left to swap in
        (et(9, 26, 12), False),  # Saturday
    ],
)
def test_live_leverage_runs_while_a_swap_can_still_matter(now: datetime, on: bool) -> None:
    assert ("live_leverage" in poll(now, live=True)) is on


def test_a_poll_can_run_a_pregame_and_then_live_leverage() -> None:
    assert poll(et(9, 27, 14, 35), live=True) == ["pregame", "live_leverage"]


# -- the transaction watch -------------------------------------------------------------------------


def test_the_watch_runs_every_three_hours_on_any_day() -> None:
    wednesday = et(9, 23, 12)
    never = plan_poll(wednesday, state=REGULAR, games=GAMES, handled=lambda _: False)
    assert [p.job for p in never] == [JobType.TRANSACTION_WATCH]
    assert never[0].run_key == "transaction_watch" and never[0].week == 3
    recent = wednesday - timedelta(hours=1)
    assert (
        plan_poll(wednesday, state=REGULAR, games=GAMES, handled=lambda _: False, last_watch=recent)
        == []
    )
    # a poll a few minutes early still counts: polls are 15 minutes apart on game days
    nearly = wednesday - timedelta(hours=2, minutes=50)
    assert plan_poll(
        wednesday, state=REGULAR, games=GAMES, handled=lambda _: False, last_watch=nearly
    )


def test_the_watch_runs_in_the_preseason_but_not_the_offseason() -> None:
    pre = NflState(season="2026", season_type="pre", week=0)
    off = NflState(season="2026", season_type="off", week=0)
    now = et(8, 20, 12)
    assert [p.job for p in plan_poll(now, state=pre, games=GAMES, handled=lambda _: False)] == [
        JobType.TRANSACTION_WATCH
    ]
    assert plan_poll(now, state=off, games=GAMES, handled=lambda _: False) == []


def test_a_game_day_poll_orders_pregame_then_watch_then_leverage() -> None:
    plans = plan_poll(
        et(9, 27, 14, 35), state=REGULAR, games=GAMES, handled=lambda _: False, live_leverage=True
    )
    assert [p.job.value for p in plans] == ["pregame", "transaction_watch", "live_leverage"]


def test_every_morning_job_lists_the_watch_alerts() -> None:
    for day in (22, 23, 26, 28):
        plan = plan_morning(et(9, day, 7), timezone=TZ, state=REGULAR, games=GAMES)
        assert "watch_digest" in plan.steps


def test_wednesday_audits_the_roster_and_still_reminds_about_locks() -> None:
    plan = plan_morning(et(9, 23, 7), timezone=TZ, state=REGULAR, games=GAMES)
    assert {"audit", "roster_auditor", "lock_list", "lineup_agent"} <= plan.steps
    assert plan.run_key == "roster_audit"
