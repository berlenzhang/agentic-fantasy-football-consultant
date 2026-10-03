"""The Orchestrator: what kind of run this is, and which steps (and agents) it runs.

Pure planning over a ``now`` the caller supplies, Sleeper's ``/state/nfl``, and the game
schedule (``data/schedule.py``) — no I/O, no clock of its own — so every decision below is a
testable function of its inputs. ``jobs/runner.py`` carries a :class:`Plan` out.

Two triggers, matching the two kinds of cron entry (see .github/workflows/):

* **morning** (once a day, 7am local): the job follows the local weekday during the season —
  Tuesday waiver prep (ranked claims with FAAB bids, QB/DEF/K streams, bye-week heads-ups and
  reminders), Wednesday roster audit (weekly weakness report), Thursday trade ideas, a lock
  reminder Wednesday through Friday (Thursday games lock early), Monday recap, daily otherwise.
  Out of season (preseason, offseason) it is always the plain daily.
* **poll** (every 15 minutes through Sunday and Monday games): the Sunday **pre-kickoff** run
  at about T-90 minutes for each kickoff slate, its **backup** 30 minutes later (only if the
  primary didn't succeed for every league), and optional **live leverage** while games are on.
  A poll with nothing to do returns no plans, and the caller exits quietly.

Weeks come from the schedule, not ``/state/nfl``: the week whose games are next (or still on)
is the lineup week; a Monday recap covers the week of the most recent kickoff. ``/state/nfl``
supplies the season and whether it is the regular season or playoffs at all.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal
from zoneinfo import ZoneInfo

from ffa.data.schedule import EASTERN, Game, current_week, last_played_week, week_games
from ffa.sleeper.models import NflState

Trigger = Literal["morning", "poll"]
Step = Literal[
    "news_agent",
    "editor",
    "lineup_agent",
    "inactives",
    "weather",
    "waivers",
    "waiver_agent",
    "byes",
    "roster_planner",
    "audit",
    "roster_auditor",
    "trades",
    "trade_analyst",
    "lock_list",
    "recap",
    "leverage",
    "transactions",
    "watch_digest",
    "email",
    "push",
]
AGENT_STEPS: frozenset[Step] = frozenset(
    {
        "news_agent",
        "editor",
        "lineup_agent",
        "waiver_agent",
        "roster_planner",
        "roster_auditor",
        "trade_analyst",
    }
)

IN_SEASON = frozenset({"regular", "post"})

# The pre-kickoff run aims at T-90 minutes. Polls come every 15 minutes (and GitHub may start
# one late), so each run owns a 30-minute window: the primary acts between T-105 and T-75, the
# backup between T-75 and T-45 — "30 minutes later" — if the primary hasn't succeeded.
PREGAME_LEAD = timedelta(minutes=90)
POLL_TOLERANCE = timedelta(minutes=15)
BACKUP_DELAY = timedelta(minutes=30)
# Kickoffs this close together share one pre-kickoff run (4:05 and 4:25 PM ET are one slate).
SLATE_GAP = timedelta(minutes=30)
# The transaction watch runs when a poll finds it's been this long since the last one. Polls come
# every 15 minutes on game days and every 3 hours otherwise, so a little slack is subtracted.
WATCH_INTERVAL = timedelta(hours=3)
WATCH_SEASONS = frozenset({"pre", "regular", "post"})


class JobType(StrEnum):
    DAILY = "daily"
    WAIVER_PREP = "waiver_prep"
    LOCK_REMINDER = "lock_reminder"
    ROSTER_AUDIT = "roster_audit"  # Wednesday: the lock reminder plus the weekly roster audit
    TRADE_IDEAS = "trade_ideas"  # Thursday: the lock reminder plus trade proposals
    PREGAME = "pregame"
    PREGAME_BACKUP = "pregame_backup"
    MONDAY_RECAP = "monday_recap"
    LIVE_LEVERAGE = "live_leverage"
    TRANSACTION_WATCH = "transaction_watch"


STEPS: dict[JobType, frozenset[Step]] = {
    JobType.DAILY: frozenset({"news_agent", "editor", "watch_digest", "email"}),
    JobType.WAIVER_PREP: frozenset(
        {
            "news_agent",
            "editor",
            "waivers",
            "waiver_agent",
            "byes",
            "roster_planner",
            "watch_digest",
            "email",
        }
    ),
    JobType.LOCK_REMINDER: frozenset(
        {"news_agent", "editor", "lineup_agent", "lock_list", "watch_digest", "email"}
    ),
    JobType.PREGAME: frozenset(
        {"inactives", "weather", "news_agent", "editor", "lineup_agent", "push", "email"}
    ),
    JobType.MONDAY_RECAP: frozenset({"news_agent", "editor", "recap", "watch_digest", "email"}),
    # Code only: which transactions matter is a fixed rule (rule 1), not interpretation.
    JobType.TRANSACTION_WATCH: frozenset({"transactions", "push"}),
    # Code only: which swap raises win probability is arithmetic (rule 1), not interpretation.
    JobType.LIVE_LEVERAGE: frozenset({"leverage", "push"}),
}
STEPS[JobType.PREGAME_BACKUP] = STEPS[JobType.PREGAME]
STEPS[JobType.ROSTER_AUDIT] = STEPS[JobType.LOCK_REMINDER] | {"audit", "roster_auditor"}
STEPS[JobType.TRADE_IDEAS] = STEPS[JobType.LOCK_REMINDER] | {"trades", "trade_analyst"}


@dataclass(frozen=True)
class Plan:
    job: JobType
    season: int
    week: int
    reason: str  # one line, for logs: why this job, today
    slate: datetime | None = None  # the (earliest) kickoff a pre-kickoff run is for

    @property
    def steps(self) -> frozenset[Step]:
        return STEPS[self.job]

    @property
    def agents(self) -> frozenset[Step]:
        return self.steps & AGENT_STEPS

    @property
    def run_key(self) -> str:
        """The store's ``job_type`` for this run. A pre-kickoff run and its backup share one, so
        either one succeeding marks the slate handled."""
        if self.slate is not None:
            return f"pregame@{self.slate.astimezone(ZoneInfo('UTC')):%Y-%m-%dT%H:%MZ}"
        return self.job.value


def plan_morning(now: datetime, *, timezone: str, state: NflState, games: Sequence[Game]) -> Plan:
    """The once-a-day run's job, from the local weekday."""
    season = int(state.season)
    if state.season_type not in IN_SEASON:
        return Plan(JobType.DAILY, season, state.week, f"{state.season_type} season: daily only")
    week = current_week(games, now) or state.week
    weekday = now.astimezone(ZoneInfo(timezone)).strftime("%A")
    if weekday == "Tuesday":
        return Plan(JobType.WAIVER_PREP, season, week, "Tuesday: waiver prep")
    if weekday == "Wednesday":
        return Plan(JobType.ROSTER_AUDIT, season, week, "Wednesday: roster audit + lock reminder")
    if weekday == "Thursday":
        return Plan(JobType.TRADE_IDEAS, season, week, "Thursday: trade ideas + lock reminder")
    if weekday == "Friday":
        return Plan(JobType.LOCK_REMINDER, season, week, f"{weekday}: lock reminder")
    if weekday == "Monday":
        recap_week = last_played_week(games, now) or week
        return Plan(JobType.MONDAY_RECAP, season, recap_week, "Monday: recap")
    return Plan(JobType.DAILY, season, week, f"{weekday}: daily")


def sunday_slates(games: Sequence[Game]) -> list[datetime]:
    """Each Sunday kickoff slate's earliest kickoff, in order (Sunday in US Eastern time)."""
    kickoffs = sorted({g.kickoff for g in games if g.kickoff.astimezone(EASTERN).weekday() == 6})
    slates: list[datetime] = []
    for kickoff in kickoffs:
        if not slates or kickoff - slates[-1] > SLATE_GAP:
            slates.append(kickoff)
    return slates


def plan_poll(
    now: datetime,
    *,
    state: NflState,
    games: Sequence[Game],
    handled: Callable[[str], bool],
    live_leverage: bool = False,
    last_watch: datetime | None = None,
) -> list[Plan]:
    """What a poll should do right now, in order: a pre-kickoff run (primary or backup), the
    transaction watch, live leverage — any of them, or nothing.

    ``handled(run_key)`` says whether a pre-kickoff run for that slate already succeeded for
    every league, and ``last_watch`` when the transaction watch last started (the store knows;
    this module doesn't read it).
    """
    watch_due = last_watch is None or now - last_watch >= WATCH_INTERVAL - POLL_TOLERANCE
    watch = (
        [Plan(JobType.TRANSACTION_WATCH, int(state.season), state.week, "transaction watch")]
        if watch_due and state.season_type in WATCH_SEASONS
        else []
    )
    if state.season_type not in IN_SEASON:
        return watch
    week = current_week(games, now)
    if week is None:
        return watch
    season = int(state.season)
    this_week = week_games(games, week)
    plans: list[Plan] = []

    for slate in sunday_slates(this_week):
        lead = slate - now
        primary = PREGAME_LEAD - POLL_TOLERANCE < lead <= PREGAME_LEAD + POLL_TOLERANCE
        backup_lead = PREGAME_LEAD - BACKUP_DELAY
        backup = backup_lead - POLL_TOLERANCE < lead <= backup_lead + POLL_TOLERANCE
        if not (primary or backup):
            continue
        job = JobType.PREGAME if primary else JobType.PREGAME_BACKUP
        plan = Plan(job, season, week, f"{job.value} for the {_clock(slate)} slate", slate=slate)
        if not handled(plan.run_key):
            plans.append(plan)
        break  # slates are hours apart once grouped: at most one is in its window

    plans += watch
    if live_leverage and _games_on(this_week, now):
        plans.append(Plan(JobType.LIVE_LEVERAGE, season, week, "games on: live leverage"))
    return plans


def _games_on(games: Sequence[Game], now: datetime) -> bool:
    """Whether a swap can still chase a deficit: some of this week's games are still to come,
    and scoring is under way — on Sunday, once a Sunday game has kicked off (before that, the
    pre-kickoff run owns the lineup); on Monday, all day (after Sunday, swapping in a Monday
    night player is the whole point)."""
    today = now.astimezone(EASTERN)
    if today.weekday() == 6:
        started = any(
            g.has_started(now) and g.kickoff.astimezone(EASTERN).date() == today.date()
            for g in games
        )
    elif today.weekday() == 0:
        started = any(g.has_started(now) for g in games)
    else:
        return False
    pending = any(not g.has_started(now) for g in games)
    return started and pending


def _clock(kickoff: datetime) -> str:
    local = kickoff.astimezone(EASTERN)
    return f"{local:%-I:%M %p} ET"
