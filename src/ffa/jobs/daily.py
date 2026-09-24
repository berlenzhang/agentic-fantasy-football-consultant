"""The daily pipeline: ingest, validate, the News agent, the Editor agent, email.

One call to :func:`run_daily` covers every configured league and sends at most one
email, with a section per league that had anything to check (CLAUDE.md rule 5: storage
and agent runs are per league; the digest they feed can still be one email). A league
whose Sleeper data is unusable is skipped — :class:`~ffa.validate.gate.HealthReport`
says there is nothing safe to recommend without it — and never reaches the email.

Two fallbacks, both deterministic (never another LLM call):

* **Nothing matters.** If the News agent classifies nothing as ``act_now``/``monitor``,
  or there was no news to classify, that league's digest sections are simply empty —
  the email module already renders that as "No change from projections." (built last).
* **An LLM call fails** — a bad response the agent couldn't repair, the SDK giving up,
  or :class:`~ffa.agents.base.CostCapExceeded` (the same exception, so hitting the cap
  mid-run falls back for every league still to come, not just the one that tripped it).
  The league still gets a section — its health status line is entirely deterministic —
  with ``agent_note`` explaining that the classifier didn't run today, never a made-up
  substitute for what it would have said.

Deduping: only news the News agent kept (``act_now``/``monitor``) is checked against
``alerts_sent``, keyed by player and the article's own URL — the same fact republished
tomorrow under a new URL is treated as new, but re-running today's job twice is not.
Alerts are claimed (:meth:`~ffa.store.state.StateStore.mark_sent`) before the email is
sent and unclaimed if the send fails, per the store's own documented contract.
"""

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.editor import edit_digest
from ffa.agents.news_agent import ClassifiedNews, classify_news
from ffa.config import Settings
from ffa.data.news import NewsItem
from ffa.data.news_service import NewsReport, NewsService
from ffa.data.news_view import items_touching
from ffa.email.content import Digest, DigestItem, LeagueSection
from ffa.email.digest import build_message
from ffa.email.provider import EmailError, EmailProvider, SendResult
from ffa.http import HttpError
from ffa.push.provider import Priority, PushError, PushMessage, PushProvider, PushResult
from ffa.sleeper import SleeperClient
from ffa.sleeper.models import League, Player, Roster
from ffa.sleeper.roster_view import build_roster_view
from ffa.store.state import RunStatus, StateStore
from ffa.validate.gate import (
    SLEEPER_LEAGUE,
    SLEEPER_PLAYERS,
    SLEEPER_ROSTERS,
    HealthReport,
    RosterContext,
    SourceIngest,
    news_ingests,
    run_gate,
)

log = logging.getLogger(__name__)

NEWS_WINDOW_HOURS = 24.0
AGENT_UNAVAILABLE_NOTE = "The news classifier couldn't run today — see source status above."


class DailyError(Exception):
    """The run couldn't start at all (an unknown Sleeper user) — not a per-league failure."""


@dataclass(frozen=True)
class DailyOutcome:
    league_id: str
    run_id: str
    status: RunStatus
    reason: str | None = None  # why blocked, degraded, or failed; None for a clean success


@dataclass(frozen=True)
class DailyResult:
    outcomes: list[DailyOutcome]
    sent: SendResult | None  # None: no league had anything to put in an email
    pushed: PushResult | None = None  # None: no push was due (or none is configured)


@dataclass(frozen=True)
class LeagueContext:
    """What a job's extra steps get for one league, after the gate and the News agent."""

    league_id: str
    run_id: str
    league: League
    rosters: list[Roster]
    roster: Roster
    team_name: str
    players: Mapping[str, Player]
    health: HealthReport
    classified: list[ClassifiedNews]  # the News agent's output this run; [] if it didn't run
    news_items: Sequence[NewsItem] = ()  # every matched item this run, not only my roster's


@dataclass(frozen=True)
class LeagueExtras:
    """A job's additions to one league's section, and to the push."""

    action_needed: tuple[DigestItem, ...] = ()
    watch: tuple[DigestItem, ...] = ()
    fyi: tuple[DigestItem, ...] = ()
    notes: tuple[str, ...] = ()
    push_lines: tuple[str, ...] = ()
    urgent: bool = False  # something in push_lines needs acting on
    degraded_flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class JobOptions:
    """How :func:`run_daily` differs for the Orchestrator's other jobs. The defaults are the
    plain daily digest."""

    run_key: str = "daily"  # the store's job_type for this run
    extras: Callable[[LeagueContext], LeagueExtras] | None = None
    note: str | None = None  # a banner atop the email
    push: PushProvider | None = None
    push_title: str = ""


@dataclass(frozen=True)
class _LeagueFetch:
    """What Sleeper gave us for one league, or why it couldn't."""

    error: str | None
    league: League | None = None
    rosters: list[Roster] | None = None
    roster: Roster | None = None
    team_name: str = ""


def _fetch_leagues(
    sleeper: SleeperClient,
    settings: Settings,
    league_ids: Sequence[str],
    user_id: str,
    display_name: str,
) -> dict[str, _LeagueFetch]:
    fetched: dict[str, _LeagueFetch] = {}
    for lid in league_ids:
        try:
            league = sleeper.get_league(lid)
            rosters = sleeper.get_rosters(lid)
            members = {m.user_id: m for m in sleeper.get_league_users(lid)}
        except HttpError as exc:
            fetched[lid] = _LeagueFetch(error=f"Sleeper request failed: {exc}")
            continue
        mine = next((r for r in rosters if r.is_owned_by(user_id)), None)
        if mine is None:
            fetched[lid] = _LeagueFetch(error=f"{settings.sleeper_username} has no roster here")
            continue
        me = members.get(user_id)
        team_name = (me.team_name if me else None) or display_name or settings.sleeper_username
        fetched[lid] = _LeagueFetch(
            error=None, league=league, rosters=rosters, roster=mine, team_name=team_name
        )
    return fetched


@dataclass(frozen=True)
class _SectionOutcome:
    section: LeagueSection
    degraded_flags: list[str]
    claimed_keys: list[str]  # dedupe keys newly marked sent; roll back if the send fails
    extras: LeagueExtras


def _build_section(
    lid: str,
    fetch: _LeagueFetch,
    health: HealthReport,
    settings: Settings,
    agent_client: AgentClient,
    store: StateStore,
    players: dict[str, Player],
    news_report: NewsReport,
    now: datetime,
    run_id: str,
    extras: Callable[[LeagueContext], LeagueExtras] | None,
) -> _SectionOutcome:
    """Everything but the run bookkeeping: the League section, its degraded flags, and
    which alert keys were freshly claimed for it."""
    assert fetch.league is not None and fetch.roster is not None
    roster_rows = build_roster_view(fetch.league, fetch.roster, players)
    roster_by_player = {r.player_id: r for r in roster_rows}
    league_items = items_touching(
        news_report.items, set(fetch.roster.players), now=now, hours=NEWS_WINDOW_HOURS
    )

    degraded_flags = list(health.degraded_flags)
    agent_note: str | None = None
    action_needed: list[DigestItem] = []
    watch: list[DigestItem] = []
    claimed_keys: list[str] = []
    classified: list[ClassifiedNews] = []

    if health.news_available and league_items:
        try:
            classified = classify_news(
                agent_client, settings.news_agent_model, league_items, players, roster_by_player
            )
            worth_showing = [c for c in classified if c.action != "ignore"]
            fresh = []
            for c in worth_showing:
                dedupe_key = f"news:{c.item.player_id}:{c.item.url}"
                if store.already_sent(lid, dedupe_key, channel="email"):
                    continue
                if store.mark_sent(lid, dedupe_key, "email"):
                    claimed_keys.append(dedupe_key)
                    fresh.append(c)
            if fresh:
                action_needed, watch = edit_digest(
                    agent_client, settings.editor_agent_model, fresh, players
                )
        except AgentError as exc:
            log.warning("daily: agent pipeline failed for league %s: %s", lid, exc)
            agent_note = AGENT_UNAVAILABLE_NOTE
            degraded_flags.append("agent_unavailable")

    added = LeagueExtras()
    if extras is not None:
        assert fetch.rosters is not None
        added = extras(
            LeagueContext(
                league_id=lid,
                run_id=run_id,
                league=fetch.league,
                rosters=fetch.rosters,
                roster=fetch.roster,
                team_name=fetch.team_name,
                players=players,
                health=health,
                classified=classified,
                news_items=news_report.items,
            )
        )
        degraded_flags.extend(added.degraded_flags)

    section = LeagueSection(
        league_id=lid,
        league_name=fetch.league.name,
        team_name=fetch.team_name,
        health=health,
        action_needed=(*added.action_needed, *action_needed),
        watch=(*added.watch, *watch),
        fyi=added.fyi,
        notes=added.notes,
        agent_note=agent_note,
    )
    return _SectionOutcome(section, degraded_flags, claimed_keys, added)


def run_daily(
    settings: Settings,
    league_ids: Sequence[str],
    *,
    sleeper: SleeperClient,
    news: NewsService,
    store: StateStore,
    email: EmailProvider,
    agent_client: AgentClient,
    now: datetime,
    options: JobOptions | None = None,
) -> DailyResult:
    """Run the full pipeline for every league in ``league_ids`` and send one email.

    ``options`` turns this into one of the Orchestrator's other jobs (``jobs/runner.py``): a
    different ``run_key`` in the store, extra per-league sections, a banner, and a push sent
    before the email. A failed push never stops the email; it marks the runs degraded.
    """
    options = options if options is not None else JobOptions()
    user = sleeper.get_user(settings.sleeper_username)
    if user is None:
        raise DailyError(f"Sleeper has no user named {settings.sleeper_username!r}")
    players = sleeper.get_players()
    season = int(sleeper.get_nfl_state().season)

    fetched = _fetch_leagues(sleeper, settings, league_ids, user.user_id, user.display_name or "")
    all_roster_ids: set[str] = set()
    for data in fetched.values():
        if data.roster is not None:
            all_roster_ids |= set(data.roster.players)
    news_report = news.collect(players, season=season, roster_ids=all_roster_ids, now=now)

    outcomes: list[DailyOutcome] = []
    sections: list[LeagueSection] = []
    pending: list[tuple[str, list[str]]] = []  # (run_id, degraded_flags) awaiting the send
    claimed: list[tuple[str, str]] = []  # (league_id, dedupe_key) to roll back if the send fails
    league_extras: list[tuple[str, LeagueExtras]] = []  # (league name, extras)

    for lid in league_ids:
        data = fetched[lid]
        run_id = store.start_run(lid, options.run_key)

        if data.error is not None:
            store.finish_run(run_id, status="failed", degraded_flags=[f"sleeper:{data.error}"])
            outcomes.append(DailyOutcome(lid, run_id, "failed", data.error))
            continue

        assert data.league is not None and data.rosters is not None and data.roster is not None
        sources = [
            SourceIngest(SLEEPER_LEAGUE, as_of=now, parsed=1),
            SourceIngest(SLEEPER_ROSTERS, as_of=now, parsed=len(data.rosters)),
            SourceIngest(SLEEPER_PLAYERS, as_of=now, parsed=len(players)),
            *news_ingests(news_report),
        ]
        roster_ctx = RosterContext(
            league=data.league,
            rosters=data.rosters,
            players=players,
            roster_id=data.roster.roster_id,
        )
        health = run_gate(lid, now=now, sources=sources, roster=roster_ctx)

        if health.blocked:
            reason = "; ".join(fb.action for fb in health.fallbacks if fb.blocking)
            store.finish_run(run_id, status="failed", degraded_flags=health.degraded_flags)
            outcomes.append(DailyOutcome(lid, run_id, "failed", reason))
            continue

        calls_before = len(agent_client.calls)
        outcome = _build_section(
            lid,
            data,
            health,
            settings,
            agent_client,
            store,
            players,
            news_report,
            now,
            run_id,
            options.extras,
        )
        used = agent_client.calls[calls_before:]
        if used:
            store.record_usage(
                run_id,
                tokens=sum(c.usage.total_tokens for c in used),
                cost_usd=sum(c.cost_usd for c in used),
            )

        claimed.extend((lid, key) for key in outcome.claimed_keys)
        league_extras.append((outcome.section.league_name, outcome.extras))
        sections.append(outcome.section)
        pending.append((run_id, outcome.degraded_flags))
        status: RunStatus = "degraded" if outcome.degraded_flags else "success"
        flag_summary: str | None = (
            "; ".join(outcome.degraded_flags) if outcome.degraded_flags else None
        )
        outcomes.append(DailyOutcome(lid, run_id, status, flag_summary))

    if not sections:
        return DailyResult(outcomes=outcomes, sent=None)

    pushed: PushResult | None = None
    if options.push is not None:
        push_message = _push_message(options, league_extras, now)
        if push_message is not None:
            try:
                pushed = options.push.send(push_message)
            except PushError as exc:
                log.warning("%s: push failed: %s", options.run_key, exc)
                pending = [(run_id, [*flags, "push_failed"]) for run_id, flags in pending]
                outcomes = [
                    DailyOutcome(o.league_id, o.run_id, "degraded", "push failed")
                    if o.status == "success"
                    else o
                    for o in outcomes
                ]

    digest = Digest(generated_at=now, leagues=tuple(sections), note=options.note)
    key = f"{options.run_key}:{now:%Y-%m-%d}:{'-'.join(s.league_id for s in sections)}"
    message = build_message(
        digest, sender=settings.email_from, to=settings.email_to, idempotency_key=key
    )

    try:
        result = email.send(message)
    except EmailError:
        # Nothing reached the manager: unclaim the alerts so tomorrow's run retries them,
        # and mark every league that was waiting on this send as failed. The caller
        # (mirroring `email-test`) is responsible for reporting this to the operator.
        for lid, dedupe_key in claimed:
            store.unmark_sent(lid, dedupe_key, "email")
        for run_id, degraded_flags in pending:
            store.finish_run(
                run_id, status="failed", degraded_flags=[*degraded_flags, "email_send_failed"]
            )
        raise

    for run_id, degraded_flags in pending:
        store.finish_run(run_id, degraded_flags=degraded_flags)
    return DailyResult(outcomes=outcomes, sent=result, pushed=pushed)


def _push_message(
    options: JobOptions, league_extras: Sequence[tuple[str, LeagueExtras]], now: datetime
) -> PushMessage | None:
    """One notification covering every league that had something to say, or None."""
    lines: list[str] = []
    urgent = False
    for name, extras in league_extras:
        if not extras.push_lines:
            continue
        lines.extend(f"{name}: {line}" for line in extras.push_lines)
        urgent = urgent or extras.urgent
    if not lines:
        return None
    priority: Priority = "urgent" if urgent else "default"
    key = re.sub(r"[^A-Za-z0-9_-]", "-", f"{options.run_key}-{now:%Y%m%d}")[:64]
    return PushMessage(
        title=options.push_title or "Fantasy football",
        body="\n".join(lines),
        key=key,
        priority=priority,
    )
