"""The daily pipeline: ingest, validate, the research fan-out, the Editor agent, email.

One call to :func:`run_daily` covers every configured league and sends at most one
email, with a section per league that had anything to check (CLAUDE.md rule 5: storage
and agent runs are per league; the digest they feed can still be one email). A league
whose Sleeper data is unusable is skipped — :class:`~ffa.validate.gate.HealthReport`
says there is nothing safe to recommend without it — and never reaches the email.

Two fallbacks, both deterministic (never another LLM call):

* **Nothing matters.** If research classifies nothing as ``act_now``/``monitor``,
  or there was no news to classify, that league's digest sections are simply empty —
  the email module already renders that as "No change from projections." (built last).
* **An LLM call fails** — a bad response the agent couldn't repair, the SDK giving up,
  or :class:`~ffa.agents.base.CostCapExceeded` (the same exception, so hitting the cap
  mid-run falls back for every league still to come, not just the one that tripped it).
  The league still gets a section — its health status line is entirely deterministic —
  with ``agent_note`` explaining that the classifier didn't run today, never a made-up
  substitute for what it would have said.

Research (``jobs/research.py``) runs once for every league before any section is built: one
researcher per rostered player and top waiver target, concurrently. Each league then takes its
own players' classified news (for the Editor, dedupe, and the Lineup agent) and the summaries the
Editor doesn't cover (usage-driven changes, waiver targets). A researcher that failed — a bad
answer, the SDK giving up, or the cost cap — is named in the league's note, never papered over.

Deduping: only news research kept (``act_now``/``monitor``) is checked against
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
from ffa.agents.news_agent import ClassifiedNews
from ffa.agents.researcher import AGENT_NAME as RESEARCHER
from ffa.agents.researcher import ResearchResult
from ffa.config import Settings
from ffa.data.news import NewsItem
from ffa.data.news_service import NewsReport, NewsService
from ffa.data.news_view import items_touching
from ffa.email.content import Digest, DigestItem, LeagueSection
from ffa.email.digest import build_message
from ffa.email.provider import EmailError, EmailProvider, SendResult
from ffa.http import HttpError
from ffa.jobs.dedupe import digest_fingerprint, news_keys, research_key
from ffa.jobs.feedback import attach_links
from ffa.jobs.research import (
    FanOutStats,
    LeagueRoster,
    ResearchSources,
    build_briefs,
    run_research,
)
from ffa.logs import log_context
from ffa.push.provider import Priority, PushError, PushMessage, PushProvider, PushResult
from ffa.sleeper import SleeperClient
from ffa.sleeper.models import League, Player, Roster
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

DIGEST_CHANNEL = "digest"  # alerts_sent channel for digests already delivered
ALREADY_SENT = "already_sent"  # SendResult.provider when an identical digest went out earlier

NEWS_WINDOW_HOURS = 24.0
AGENT_UNAVAILABLE_NOTE = "The news classifier couldn't run today — see source status above."
RESEARCH_GAP_NOTE = "Research didn't run for {names}: {reason}."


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
    research: FanOutStats | None = None  # the research fan-out's totals


@dataclass(frozen=True)
class LeagueContext:
    """What a job's extra steps get for one league, after the gate and research."""

    league_id: str
    run_id: str
    league: League
    rosters: list[Roster]
    roster: Roster
    team_name: str
    players: Mapping[str, Player]
    health: HealthReport
    classified: list[ClassifiedNews]  # research's classified news for this league's roster
    news_items: Sequence[NewsItem] = ()  # every matched item this run, not only my roster's


@dataclass(frozen=True)
class LeagueExtras:
    """A job's additions to one league's section, and to the push."""

    action_needed: tuple[DigestItem, ...] = ()
    watch: tuple[DigestItem, ...] = ()
    fyi: tuple[DigestItem, ...] = ()
    notes: tuple[str, ...] = ()
    push_lines: tuple[str, ...] = ()
    # One dedupe key per push line (or None: always pushed). A keyed line already pushed for
    # this league isn't pushed again (the same lineup change at the next slate's run).
    push_keys: tuple[str | None, ...] = ()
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
    researched: Mapping[str, ResearchResult],
    week: int | str,
) -> _SectionOutcome:
    """Everything but the run bookkeeping: the League section, its degraded flags, and
    which alert keys were freshly claimed for it."""
    assert fetch.league is not None and fetch.roster is not None
    league_items = items_touching(
        news_report.items, set(fetch.roster.players), now=now, hours=NEWS_WINDOW_HOURS
    )

    degraded_flags = list(health.degraded_flags)
    agent_note: str | None = None
    action_needed: list[DigestItem] = []
    watch: list[DigestItem] = []
    claimed_keys: list[str] = []
    classified: list[ClassifiedNews] = []

    mine = [pid for pid in fetch.roster.players if pid in researched]
    failed = [researched[pid] for pid in mine if researched[pid].error]
    if failed:
        names = ", ".join(
            players[r.player_id].display_name if r.player_id in players else r.player_id
            for r in failed
        )
        reason = failed[0].error or "unknown error"
        agent_note = RESEARCH_GAP_NOTE.format(names=names, reason=reason)
        degraded_flags.append("research_incomplete")
    if health.news_available:
        classified = [
            c for pid in mine for c in researched[pid].classified if c.item in league_items
        ]
    summaries, summary_keys = _research_items(lid, fetch, researched, players, store, week)
    claimed_keys.extend(summary_keys)
    if classified:
        try:
            worth_showing = [c for c in classified if c.action != "ignore"]
            fresh = []
            for c in worth_showing:
                keys = news_keys(c.item)  # a repeat if any of them went out (jobs/dedupe.py)
                if any(store.already_sent(lid, k, channel="email") for k in keys):
                    continue
                won = [k for k in keys if store.mark_sent(lid, k, "email")]
                if won:
                    claimed_keys.extend(won)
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
        watch=(*added.watch, *watch, *summaries),
        fyi=added.fyi,
        notes=added.notes,
        agent_note=agent_note,
    )
    return _SectionOutcome(section, degraded_flags, claimed_keys, added)


def _research_items(
    lid: str,
    fetch: _LeagueFetch,
    researched: Mapping[str, ResearchResult],
    players: Mapping[str, Player],
    store: StateStore,
    week: int | str,
) -> tuple[list[DigestItem], list[str]]:
    """Research the Editor doesn't already cover: my players whose status comes from a usage
    change rather than a news item, and this league's waiver targets. Deduped like news."""
    assert fetch.roster is not None
    mine = set(fetch.roster.players)
    items: list[DigestItem] = []
    claimed: list[str] = []
    for pid, result in researched.items():
        if lid not in result.league_ids or result.status == "no_change" or not result.citations:
            continue
        if pid in mine and any(c.action != "ignore" for c in result.classified):
            continue  # the Editor writes this one up from the classified news
        # what was concluded, from which facts, this week: never the model's wording
        key = research_key(pid, result.status, result.citations, week)
        if store.already_sent(lid, key, channel="email") or not store.mark_sent(lid, key, "email"):
            continue
        claimed.append(key)
        player = players.get(pid)
        name = player.display_name if player else pid
        label = "Research" if pid in mine else "Waiver target"
        items.append(
            DigestItem(
                headline=f"{label}: {name} — {result.status.replace('_', ' ')}",
                detail=result.summary,
                sources=result.citations,
                player=name,
                team=player.team if player else None,
            )
        )
    return items, claimed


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
    research: ResearchSources | None = None,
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

    # The research fan-out: one researcher per rostered player and top waiver target, across
    # every league at once, before any league's section is built (jobs/research.py).
    sources_for_research = (
        research
        if research is not None
        else ResearchSources(targets_per_league=settings.research_waiver_targets)
    )
    rostered = [
        LeagueRoster(
            data.league,
            data.rosters,
            data.roster,
            {
                pid: slot
                for slot, pid in zip(data.league.starter_slots, data.roster.starters, strict=False)
                if pid not in ("", "0")
            },
        )
        for data in fetched.values()
        if data.league is not None and data.rosters is not None and data.roster is not None
    ]
    recent = items_touching(news_report.items, set(players), now=now, hours=NEWS_WINDOW_HOURS)
    briefs = build_briefs(rostered, players, recent, sources_for_research)
    researched, research_stats = run_research(
        briefs, agent_client, settings.news_agent_model, limit=settings.research_concurrency
    )

    week_label: int | str = (
        sources_for_research.week if sources_for_research.week is not None else f"{now:%G-W%V}"
    )
    outcomes: list[DailyOutcome] = []
    sections: list[LeagueSection] = []
    pending: list[tuple[str, list[str]]] = []  # (run_id, degraded_flags) awaiting the send
    claimed: list[tuple[str, str]] = []  # (league_id, dedupe_key) to roll back if the send fails
    league_extras: list[tuple[str, str, LeagueExtras]] = []  # (league id, name, extras)

    for lid in league_ids:
        data = fetched[lid]
        run_id = store.start_run(lid, options.run_key)
        with log_context(league_id=lid, run_id=run_id):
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
                researched,
                week_label,
            )
            used = agent_client.calls[calls_before:]
            # each researcher's cost goes to the first league it serves
            paid_here = [
                r
                for r in researched.values()
                if r.league_ids[:1] == (lid,) and (r.called or r.error is not None)
            ]
            for paid in paid_here:
                store.record_agent_call(
                    league_id=lid,
                    run_id=run_id,
                    agent=RESEARCHER,
                    label=f"{RESEARCHER}:{paid.player_id}",
                    model=settings.news_agent_model,
                    tokens=paid.tokens,
                    cost_usd=paid.cost_usd,
                    latency_s=paid.latency_s,
                )
            tokens = sum(c.usage.total_tokens for c in used) + sum(r.tokens for r in paid_here)
            cost = sum(c.cost_usd for c in used) + sum(r.cost_usd for r in paid_here)
            if tokens or cost:
                store.record_usage(run_id, tokens=tokens, cost_usd=cost)

            claimed.extend((lid, key) for key in outcome.claimed_keys)
            league_extras.append((lid, outcome.section.league_name, outcome.extras))
            sections.append(outcome.section)
            pending.append((run_id, outcome.degraded_flags))
            status: RunStatus = "degraded" if outcome.degraded_flags else "success"
            flag_summary: str | None = (
                "; ".join(outcome.degraded_flags) if outcome.degraded_flags else None
            )
            outcomes.append(DailyOutcome(lid, run_id, status, flag_summary))

    if not sections:
        return DailyResult(outcomes=outcomes, sent=None, research=research_stats)

    # The same digest (same content, same job, same day) goes out once, whichever provider
    # delivered it: Postmark, the fallback, has no idempotency key (jobs/dedupe.py).
    fingerprint = digest_fingerprint(sections, options.note)
    digest_key = f"digest:{options.run_key}:{now:%Y-%m-%d}:{fingerprint}"
    # Never skipped when this run claimed a new alert: same wording can still be news.
    if not claimed and all(
        store.already_sent(s.league_id, digest_key, DIGEST_CHANNEL) for s in sections
    ):
        log.info("%s: this digest was already sent today; not sending it again", options.run_key)
        for run_id, degraded_flags in pending:
            store.finish_run(run_id, degraded_flags=degraded_flags)
        return DailyResult(
            outcomes=outcomes,
            sent=SendResult(ALREADY_SENT, digest_key),
            research=research_stats,
        )

    pushed: PushResult | None = None
    if options.push is not None:
        push_message, push_keys = _push_message(options, league_extras, now, store)
        if push_message is not None:
            try:
                pushed = options.push.send(push_message)
                for lid, push_key in push_keys:
                    store.mark_sent(lid, push_key, "push")
            except PushError as exc:
                log.warning("%s: push failed: %s", options.run_key, exc)
                pending = [(run_id, [*flags, "push_failed"]) for run_id, flags in pending]
                outcomes = [
                    DailyOutcome(o.league_id, o.run_id, "degraded", "push failed")
                    if o.status == "success"
                    else o
                    for o in outcomes
                ]

    if settings.feedback_ntfy_topic:
        sections = [
            attach_links(
                section,
                run_id,
                store,
                server=settings.ntfy_server,
                topic=settings.feedback_ntfy_topic,
            )
            for section, (run_id, _flags) in zip(sections, pending, strict=True)
        ]
    digest = Digest(generated_at=now, leagues=tuple(sections), note=options.note)
    # content-derived, so a retry is idempotent but new content is never swallowed by
    # the provider's idempotency window
    key = (
        f"{options.run_key}:{now:%Y-%m-%d}:{'-'.join(s.league_id for s in sections)}"
        f":{fingerprint[:12]}"
    )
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

    for section in sections:
        store.mark_sent(section.league_id, digest_key, DIGEST_CHANNEL)
    if result.failed:  # delivered, but by the backup provider
        log.warning("digest delivered by %s after: %s", result.provider, "; ".join(result.failed))
        pending = [(run_id, [*flags, "email_fallback"]) for run_id, flags in pending]
        outcomes = [
            DailyOutcome(o.league_id, o.run_id, "degraded", "email fallback")
            if o.status == "success"
            else o
            for o in outcomes
        ]
    for run_id, degraded_flags in pending:
        store.finish_run(run_id, degraded_flags=degraded_flags)
    return DailyResult(outcomes=outcomes, sent=result, pushed=pushed, research=research_stats)


def _push_message(
    options: JobOptions,
    league_extras: Sequence[tuple[str, str, LeagueExtras]],
    now: datetime,
    store: StateStore,
) -> tuple[PushMessage | None, list[tuple[str, str]]]:
    """One notification covering every league with something new to say (or None), and the
    push keys to mark once it's delivered."""
    lines: list[str] = []
    keys: list[tuple[str, str]] = []
    urgent = False
    for lid, name, extras in league_extras:
        fresh = []
        for i, line in enumerate(extras.push_lines):
            push_key = extras.push_keys[i] if i < len(extras.push_keys) else None
            if push_key is not None:
                if store.already_sent(lid, push_key, "push"):
                    continue
                keys.append((lid, push_key))
            fresh.append(line)
        if not fresh:
            continue
        lines.extend(f"{name}: {line}" for line in fresh)
        urgent = urgent or extras.urgent
    if not lines:
        return None, []
    priority: Priority = "urgent" if urgent else "default"
    key = re.sub(r"[^A-Za-z0-9_-]", "-", f"{options.run_key}-{now:%Y%m%d}")[:64]
    message = PushMessage(
        title=options.push_title or "Fantasy football",
        body="\n".join(lines),
        key=key,
        priority=priority,
    )
    return message, keys
