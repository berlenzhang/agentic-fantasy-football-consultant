"""``ffa status``: the last run of each job, each league's health, and today's model spend.

Read entirely from the state store (no network), so it answers "is it working?" even when
Sleeper or Anthropic is down. Per league (rule 5):

* the newest run of every job (per-slate ``pregame@<kickoff>`` runs count as one ``pregame``);
* **health**: ``ok`` when the newest run succeeded; ``degraded`` or ``failed`` with its flags;
  ``stale`` when no morning job has succeeded in :data:`STALE_AFTER` (the 7am run stopped);
  ``never run`` for a configured league with no runs yet;
* risk tolerance from the preferences file, feedback counts, and watch alerts not yet emailed.

Spend is account-wide (like the cap it's measured against): every run's recorded cost since
local midnight.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from ffa.jobs.orchestrator import JobType
from ffa.preferences import Preferences
from ffa.store.state import Run, StateStore

STALE_AFTER = timedelta(hours=36)
MORNING_JOBS = frozenset(
    {
        JobType.DAILY,
        JobType.WAIVER_PREP,
        JobType.LOCK_REMINDER,
        JobType.ROSTER_AUDIT,
        JobType.TRADE_IDEAS,
        JobType.MONDAY_RECAP,
    }
)


@dataclass(frozen=True)
class LeagueStatus:
    league_id: str
    name: str
    health: str  # ok | degraded | failed | stale | never run
    reason: str
    runs: dict[str, Run]
    risk_tolerance: str
    votes_up: int
    votes_down: int
    votes_suspect: int
    watch_pending: int


@dataclass(frozen=True)
class StatusReport:
    now: datetime
    timezone: str
    spent_today: float
    cap: float
    leagues: list[LeagueStatus] = field(default_factory=list)


def _health(runs: dict[str, Run], now: datetime) -> tuple[str, str]:
    if not runs:
        return "never run", "no runs recorded yet"
    newest = max(runs.values(), key=lambda r: r.started)
    morning = [
        r for job, r in runs.items() if job in MORNING_JOBS and r.status in ("success", "degraded")
    ]
    last_ok = max((r.started for r in morning), default=None)
    if last_ok is None or now - last_ok > STALE_AFTER:
        when = f"since {last_ok:%a %b %-d}" if last_ok else "ever"
        return "stale", f"no morning run has succeeded {when}"
    if newest.status == "success":
        return "ok", ""
    flags = ", ".join(newest.degraded_flags) or "no flags recorded"
    if newest.status == "running":
        return "running", f"{newest.job_type} started {newest.started:%H:%M} UTC"
    return newest.status, f"{newest.job_type}: {flags}"


def build_status(
    store: StateStore,
    league_ids: Sequence[str],
    *,
    now: datetime,
    timezone: str,
    cap: float,
    preferences: Preferences,
) -> StatusReport:
    tz = ZoneInfo(timezone)
    midnight = datetime.combine(now.astimezone(tz).date(), time.min, tzinfo=tz)
    report = StatusReport(now, timezone, store.spend_since(midnight), cap)
    for lid in dict.fromkeys([*league_ids, *store.list_league_ids()]):
        runs = store.latest_runs_by_job(lid)
        health, reason = _health(runs, now)
        league = store.get_league(lid)
        votes = store.feedback(lid)
        report.leagues.append(
            LeagueStatus(
                league_id=lid,
                name=league.name if league else lid,
                health=health,
                reason=reason,
                runs=runs,
                risk_tolerance=preferences.for_league(lid).risk_tolerance,
                votes_up=sum(1 for v in votes if v.vote == "up"),
                votes_down=sum(1 for v in votes if v.vote == "down"),
                votes_suspect=sum(1 for v in votes if v.suspect),
                watch_pending=len(store.unemailed_watch_alerts(lid)),
            )
        )
    return report


def render(report: StatusReport) -> str:
    tz = ZoneInfo(report.timezone)
    lines = []
    for league in report.leagues:
        lines.append(f"{league.name} ({league.league_id}) — health: {league.health}")
        if league.reason:
            lines.append(f"  {league.reason}")
        if league.runs:
            lines.append(f"  {'job':<18}{'last run':<18}{'status':<10}{'cost':>8}  flags")
            for job, run in sorted(league.runs.items(), key=lambda kv: kv[1].started, reverse=True):
                when = run.started.astimezone(tz).strftime("%a %b %-d %H:%M")
                flags = ", ".join(run.degraded_flags) or "-"
                lines.append(
                    f"  {job:<18}{when:<18}{run.status:<10}{f'${run.cost_usd:.2f}':>8}  {flags}"
                )
        lines.append(
            f"  risk tolerance: {league.risk_tolerance}; feedback: {league.votes_up} up, "
            f"{league.votes_down} down"
            + (
                f" ({league.votes_suspect} set aside as link-scanner clicks)"
                if league.votes_suspect
                else ""
            )
            + f"; watch alerts awaiting the email: {league.watch_pending}"
        )
        lines.append("")
    if not report.leagues:
        lines += ["No leagues configured or recorded yet.", ""]
    lines.append(
        f"Model spend today: ${report.spent_today:.2f} of the ${report.cap:.2f} daily cap "
        f"(since midnight, {report.timezone})."
    )
    return "\n".join(lines)


def to_dict(report: StatusReport) -> dict[str, object]:
    return {
        "now": report.now.isoformat(),
        "spent_today_usd": round(report.spent_today, 4),
        "daily_cap_usd": report.cap,
        "leagues": [
            {
                "league_id": lg.league_id,
                "name": lg.name,
                "health": lg.health,
                "reason": lg.reason,
                "risk_tolerance": lg.risk_tolerance,
                "feedback": {
                    "up": lg.votes_up,
                    "down": lg.votes_down,
                    "suspect": lg.votes_suspect,
                },
                "watch_alerts_pending": lg.watch_pending,
                "last_runs": {
                    job: {
                        "run_id": r.run_id,
                        "started": r.started.isoformat(),
                        "finished": r.finished.isoformat() if r.finished else None,
                        "status": r.status,
                        "degraded_flags": list(r.degraded_flags),
                        "cost_usd": r.cost_usd,
                    }
                    for job, r in lg.runs.items()
                },
            }
            for lg in report.leagues
        ],
    }
