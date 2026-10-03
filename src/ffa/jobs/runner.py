"""Carrying out an Orchestrator :class:`~ffa.jobs.orchestrator.Plan`.

Every job but live leverage is :func:`ffa.jobs.daily.run_daily` — the same ingest, health gate,
News agent, Editor, dedupe, and email — with the plan's extra steps (``jobs/steps.py``) added to
each league's section, and, for the Sunday pre-kickoff run, a push sent before the email. Live
leverage is code only (``sim/leverage.py``): no agent, no email, a push when a swap clears the
bar and hasn't been pushed before.

The pre-kickoff run does nothing when no rostered player (in any configured league) plays in its
slate: no email, no push, and nothing recorded, so a later poll in the same window checks again.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from ffa.agents.base import AgentClient
from ffa.agents.evidence import Evidence
from ffa.config import Settings
from ffa.data.csv_projections import import_projections_dir
from ffa.data.fantasycalc import TradeValue, ValueFormat
from ffa.data.matching import Matcher
from ffa.data.news import SourceError
from ffa.data.news_service import NewsService
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import ProjectedStatLine
from ffa.data.schedule import GAME_LENGTH, Game, game_for_team, week_games
from ffa.data.weather import GameWeather, OpenMeteoClient, weather_evidence
from ffa.email.content import DigestItem
from ffa.email.provider import EmailProvider
from ffa.http import HttpError
from ffa.jobs.close_calls import ForecasterConfig
from ffa.jobs.daily import (
    DailyError,
    DailyResult,
    JobOptions,
    LeagueContext,
    LeagueExtras,
    run_daily,
)
from ffa.jobs.negotiation import NegotiationConfig
from ffa.jobs.orchestrator import SLATE_GAP, JobType, Plan
from ffa.jobs.research import ResearchSources
from ffa.jobs.skeptic_step import SkepticConfig
from ffa.jobs.steps import (
    BYE_CHANNEL,
    AuditInputs,
    ByeInputs,
    LineupInputs,
    TradeInputs,
    WaiverInputs,
    audit_step,
    bye_step,
    lineup_step,
    lock_list,
    recap,
    trade_step,
    waiver_step,
    weather_items,
)
from ffa.jobs.transaction_watch import WatchOutcome, run_transaction_watch, waiver_targets
from ffa.logs import log_context
from ffa.preferences import load_preferences
from ffa.push.provider import PushError, PushMessage, PushProvider
from ffa.sim.leverage import LivePlayer, evaluate_leverage, fraction_left, live_players
from ffa.sim.scout import (
    ScoutConfig,
    projected_points,
    residuals_by_player,
    unavailable_players,
)
from ffa.sim.waivers import usage_changes
from ffa.sleeper import SleeperClient
from ffa.sleeper.models import Player, TrendingPlayer
from ffa.sleeper.roster_view import EMPTY_SLOTS
from ffa.store.state import RunStatus, StateStore

log = logging.getLogger(__name__)


@dataclass
class Services:
    """Everything with I/O a run uses, built by the CLI (and faked in tests)."""

    sleeper: SleeperClient
    news: NewsService
    store: StateStore
    email: EmailProvider
    agent_client: AgentClient
    push: PushProvider | None = None
    weather: OpenMeteoClient | None = None
    # (players, season) -> nflverse weekly actuals, for waiver usage changes
    stats: Callable[[dict[str, Player], int], list[WeeklyActual]] | None = None
    # a league's value format -> FantasyCalc trade values by Sleeper id
    trade_values: Callable[[ValueFormat], Mapping[str, TradeValue]] | None = None


@dataclass(frozen=True)
class LeverageOutcome:
    league_id: str
    run_id: str
    status: RunStatus
    line: str | None = None  # the push line, when a swap cleared the bar
    reason: str | None = None


@dataclass(frozen=True)
class RunOutcome:
    plan: Plan
    daily: DailyResult | None = None
    leverage: list[LeverageOutcome] = field(default_factory=list)
    watch: list[WatchOutcome] = field(default_factory=list)
    skipped: str | None = None  # why nothing was done


def execute(
    plan: Plan,
    settings: Settings,
    league_ids: Sequence[str],
    services: Services,
    games: Sequence[Game],
    now: datetime,
) -> RunOutcome:
    if plan.job is JobType.TRANSACTION_WATCH:
        watched = run_transaction_watch(
            settings,
            league_ids,
            sleeper=services.sleeper,
            store=services.store,
            push=services.push,
            games=games,
            week=plan.week,
            season=plan.season,
            now=now,
            run_key=plan.run_key,
        )
        return RunOutcome(plan, watch=watched)
    if plan.job is JobType.LIVE_LEVERAGE:
        return RunOutcome(
            plan, leverage=run_leverage(plan, settings, league_ids, services, games, now)
        )

    sleeper = services.sleeper
    players = sleeper.get_players()
    user = sleeper.get_user(settings.sleeper_username)
    if user is None:
        raise DailyError(f"Sleeper has no user named {settings.sleeper_username!r}")

    note = None
    if plan.slate is not None:
        slate_games = [g for g in games if plan.slate <= g.kickoff <= plan.slate + SLATE_GAP]
        rostered = _my_rostered(sleeper, league_ids, user.user_id)
        teams = {players[p].team for p in rostered if p in players}
        if not any(g.teams & teams for g in slate_games):
            return RunOutcome(plan, skipped="none of your players are in this slate")
        note = "Pre-kickoff check: " + "; ".join(g.label for g in slate_games)

    parts: list[Callable[[LeagueContext], LeagueExtras]] = []
    steps = plan.steps
    if "lock_list" in steps:
        parts.append(lambda ctx: lock_list(ctx, games, plan.week, now))
    if "waivers" in steps:
        waiver_inputs = _waiver_inputs(plan, settings, services, players, games, now)
        parts.append(lambda ctx: waiver_step(ctx, waiver_inputs))
    if "recap" in steps:
        parts.append(lambda ctx: _recap(ctx, sleeper, games, plan.week, now))
    forecasts: list[GameWeather] = []
    weather_notes: tuple[str, ...] = ()
    if "weather" in steps:
        forecasts, weather_notes = _weather(services.weather, games, plan.week, now)
        parts.append(lambda ctx: weather_items(ctx, forecasts))
    if "lineup_agent" in steps:
        inputs = _lineup_inputs(plan, settings, services, players, games, forecasts, now)
        parts.append(lambda ctx: lineup_step(ctx, inputs))
    bye_keys: list[tuple[str, str]] = []  # bye alerts in this email, marked sent once it's sent
    if "byes" in steps:
        bye_inputs = _bye_inputs(plan, settings, services, players, games)
        parts.append(lambda ctx: bye_step(ctx, bye_inputs, bye_keys))
    if "audit" in steps:
        audit_inputs = _audit_inputs(plan, settings, services, players, games)
        parts.append(lambda ctx: audit_step(ctx, audit_inputs))
    if "trades" in steps:
        trade_inputs = _trade_inputs(plan, settings, services, players, games)
        parts.append(lambda ctx: trade_step(ctx, trade_inputs))
    listed: list[int] = []  # watch alerts shown in this email, marked emailed once it's sent
    if "watch_digest" in steps:
        parts.append(lambda ctx: _watch_digest(ctx, services.store, listed))

    def extras(ctx: LeagueContext) -> LeagueExtras:
        return _merge([LeagueExtras(notes=weather_notes), *(part(ctx) for part in parts)])

    options = JobOptions(
        run_key=plan.run_key,
        extras=extras,
        note=note,
        push=services.push if "push" in steps else None,
        push_title="Lineup check before kickoff" if plan.slate is not None else "",
    )
    result = run_daily(
        settings,
        league_ids,
        sleeper=sleeper,
        news=services.news,
        store=services.store,
        email=services.email,
        agent_client=services.agent_client,
        now=now,
        options=options,
        research=_research_sources(plan, settings, services, players, games, league_ids, now),
    )
    if result.sent is not None and listed:
        services.store.mark_watch_alerts_emailed(listed)
    if result.sent is not None:
        for lid, key in bye_keys:
            services.store.mark_sent(lid, key, BYE_CHANNEL)
    return RunOutcome(plan, daily=result)


def _watch_digest(ctx: LeagueContext, store: StateStore, listed: list[int]) -> LeagueExtras:
    """What the transaction watch already pushed since the last email, as FYI items."""
    alerts = store.unemailed_watch_alerts(ctx.league_id)
    listed.extend(a.id for a in alerts)
    items = tuple(
        DigestItem(headline=a.headline, detail=a.detail, sources=a.sources) for a in alerts
    )
    return LeagueExtras(fyi=items)


def _research_sources(
    plan: Plan,
    settings: Settings,
    services: Services,
    players: dict[str, Player],
    games: Sequence[Game],
    league_ids: Sequence[str],
    now: datetime,
) -> ResearchSources:
    """What the research fan-out's briefs are built from, beyond news: this week's schedule,
    nflverse usage, Sleeper's trending adds, and each league's latest waiver advice."""
    actuals: list[WeeklyActual] = []
    if services.stats is not None:
        try:
            actuals = services.stats(players, plan.season)
        except (HttpError, SourceError) as exc:
            log.warning("nflverse stats unavailable for research: %s", exc)
    return ResearchSources(
        week=plan.week,
        games=games,
        actuals=actuals,
        trending=_trending(services.sleeper),
        waiver_advice={lid: waiver_targets(services.store, lid, now) for lid in league_ids},
        targets_per_league=settings.research_waiver_targets,
    )


def _merge(parts: Sequence[LeagueExtras]) -> LeagueExtras:
    return LeagueExtras(
        action_needed=tuple(i for p in parts for i in p.action_needed),
        watch=tuple(i for p in parts for i in p.watch),
        fyi=tuple(i for p in parts for i in p.fyi),
        notes=tuple(n for p in parts for n in p.notes),
        push_lines=tuple(line for p in parts for line in p.push_lines),
        # one key (or None) per line, kept aligned when a part keys only some of its lines
        push_keys=tuple(
            p.push_keys[i] if i < len(p.push_keys) else None
            for p in parts
            for i in range(len(p.push_lines))
        ),
        urgent=any(p.urgent for p in parts),
        degraded_flags=tuple(f for p in parts for f in p.degraded_flags),
    )


def _my_rostered(sleeper: SleeperClient, league_ids: Sequence[str], user_id: str) -> set[str]:
    rostered: set[str] = set()
    for lid in league_ids:
        try:
            rosters = sleeper.get_rosters(lid)
        except HttpError:
            continue  # run_daily reports the league as failed; this is only a pre-check
        for roster in rosters:
            if roster.is_owned_by(user_id):
                rostered.update(roster.players)
    return rostered


def _trending(sleeper: SleeperClient) -> list[TrendingPlayer]:
    try:
        return sleeper.get_trending("add")
    except HttpError as exc:
        log.warning("trending adds unavailable: %s", exc)
        return []


def _recap(
    ctx: LeagueContext, sleeper: SleeperClient, games: Sequence[Game], week: int, now: datetime
) -> LeagueExtras:
    try:
        matchups = sleeper.get_matchups(ctx.league_id, week)
        users = sleeper.get_league_users(ctx.league_id)
    except HttpError as exc:
        return LeagueExtras(
            notes=(f"The week {week} recap couldn't load: {exc}",), degraded_flags=("recap",)
        )
    return recap(ctx, matchups, users, games, week, now)


def _weather(
    client: OpenMeteoClient | None, games: Sequence[Game], week: int, now: datetime
) -> tuple[list[GameWeather], tuple[str, ...]]:
    upcoming = [g for g in week_games(games, week) if not g.has_started(now)]
    if client is None:
        return [], ("Weather wasn't checked (no weather client configured).",)
    report = client.forecasts(upcoming)
    notes = tuple(f"No forecast: {why}" for why in report.skipped)
    return report.forecasts, notes


def _projections(
    settings: Settings, players: dict[str, Player], season: int, week: int
) -> tuple[list[ProjectedStatLine], tuple[str, ...]]:
    report = import_projections_dir(
        settings.projections_dir, Matcher(players), season=season, week=week
    )
    return report.items, tuple(report.files_ok)


def _trade_inputs(
    plan: Plan,
    settings: Settings,
    services: Services,
    players: dict[str, Player],
    games: Sequence[Game],
) -> TradeInputs:
    matcher = Matcher(players)
    ros = import_projections_dir(
        settings.ros_projections_dir, matcher, season=plan.season, week=plan.week
    )
    weekly, _files = _projections(settings, players, plan.season, plan.week)

    def no_values(_fmt: ValueFormat) -> dict[str, TradeValue]:
        raise SourceError("no FantasyCalc client configured")

    return TradeInputs(
        preferences=load_preferences(settings.preferences_file),
        week=plan.week,
        games=games,
        ros=ros.items,
        ros_files=tuple(ros.files_ok),
        weekly=weekly,
        fantasycalc=services.trade_values or no_values,
        users=services.sleeper.get_league_users,
        matchups=lambda lid: services.sleeper.get_matchups(lid, plan.week),
        buckets=lambda lid: services.store.latest_distribution_params(lid),
        untouchable=settings.untouchable_players,
        agent_client=services.agent_client,
        model=settings.trade_analyst_model,
        store=services.store,
        negotiation=(
            NegotiationConfig(
                services.agent_client,
                settings.trade_sim_model,
                services.store,
                runs=settings.trade_sim_runs,
                concurrency=settings.research_concurrency,
            )
            if settings.trade_sim_enabled
            else None
        ),
    )


def _audit_inputs(
    plan: Plan,
    settings: Settings,
    services: Services,
    players: dict[str, Player],
    games: Sequence[Game],
) -> AuditInputs:
    ros = import_projections_dir(
        settings.ros_projections_dir, Matcher(players), season=plan.season, week=plan.week
    )
    notes: list[str] = []
    actuals: list[WeeklyActual] = []
    previous: list[WeeklyActual] = []
    if services.stats is None:
        notes.append("nflverse stats weren't loaded: usage, games missed, and schedule unchecked.")
    else:
        for season, into in ((plan.season, actuals), (plan.season - 1, previous)):
            try:
                into.extend(services.stats(players, season))
            except (HttpError, SourceError) as exc:
                log.warning("nflverse stats %s unavailable: %s", season, exc)
                notes.append(f"nflverse {season} stats unavailable: {exc}")
    return AuditInputs(
        week=plan.week,
        games=games,
        ros=ros.items,
        ros_files=tuple(ros.files_ok),
        actuals=actuals,
        previous=previous,
        usage=usage_changes(actuals) if actuals else None,
        users=services.sleeper.get_league_users,
        agent_client=services.agent_client,
        model=settings.roster_auditor_model,
        store=services.store,
        notes=tuple(notes),
    )


def _bye_inputs(
    plan: Plan,
    settings: Settings,
    services: Services,
    players: dict[str, Player],
    games: Sequence[Game],
) -> ByeInputs:
    ros = import_projections_dir(
        settings.ros_projections_dir, Matcher(players), season=plan.season, week=plan.week
    )
    return ByeInputs(
        week=plan.week,
        games=games,
        ros=ros.items,
        ros_files=tuple(ros.files_ok),
        matchups=services.sleeper.get_matchups,
        buckets=lambda lid: services.store.latest_distribution_params(lid),
        agent_client=services.agent_client,
        model=settings.roster_planner_model,
        store=services.store,
    )


def _waiver_inputs(
    plan: Plan,
    settings: Settings,
    services: Services,
    players: dict[str, Player],
    games: Sequence[Game],
    now: datetime,
) -> WaiverInputs:
    weekly, weekly_files = _projections(settings, players, plan.season, plan.week)
    ros = import_projections_dir(
        settings.ros_projections_dir, Matcher(players), season=plan.season, week=plan.week
    )
    usage = None
    if services.stats is not None:
        try:
            usage = usage_changes(services.stats(players, plan.season))
        except (HttpError, SourceError) as exc:
            log.warning("nflverse usage unavailable: %s", exc)
    return WaiverInputs(
        preferences=load_preferences(settings.preferences_file),
        week=plan.week,
        games=games,
        weekly=weekly,
        weekly_files=weekly_files,
        ros=ros.items,
        ros_files=tuple(ros.files_ok),
        trending=_trending(services.sleeper),
        usage=usage,
        matchups=lambda lid: services.sleeper.get_matchups(lid, plan.week),
        buckets=lambda lid: services.store.latest_distribution_params(lid),
        run_time=settings.waiver_run_time_for,
        agent_client=services.agent_client,
        model=settings.waiver_agent_model,
        store=services.store,
        now=now,
        skeptic=_skeptic(settings, services),
    )


def _skeptic(settings: Settings, services: Services) -> SkepticConfig | None:
    if not settings.skeptic_enabled:
        return None
    return SkepticConfig(services.agent_client, settings.skeptic_model, services.store)


def _lineup_inputs(
    plan: Plan,
    settings: Settings,
    services: Services,
    players: dict[str, Player],
    games: Sequence[Game],
    forecasts: Sequence[GameWeather],
    now: datetime,
) -> LineupInputs:
    projections, files = _projections(settings, players, plan.season, plan.week)
    evidence: list[Evidence] = weather_evidence(forecasts)
    forecasters, actuals = None, []
    if settings.forecasters_enabled:
        forecasters = ForecasterConfig(
            services.agent_client,
            settings.forecaster_model,
            services.store,
            concurrency=settings.research_concurrency,
        )
        if services.stats is not None:
            try:
                actuals = services.stats(players, plan.season)
            except (HttpError, SourceError) as exc:
                log.warning("nflverse stats unavailable for the forecasters: %s", exc)
    return LineupInputs(
        preferences=load_preferences(settings.preferences_file),
        week=plan.week,
        games=games,
        projections=projections,
        projection_files=files,
        matchups=lambda lid: services.sleeper.get_matchups(lid, plan.week),
        buckets=lambda lid: services.store.latest_distribution_params(lid),
        weather=evidence,
        agent_client=services.agent_client,
        model=settings.lineup_agent_model,
        store=services.store,
        config=ScoutConfig.from_settings(settings),
        now=now,
        skeptic=_skeptic(settings, services),
        forecasters=forecasters,
        actuals=actuals,
    )


# -- live leverage ------------------------------------------------------------------------------


def run_leverage(
    plan: Plan,
    settings: Settings,
    league_ids: Sequence[str],
    services: Services,
    games: Sequence[Game],
    now: datetime,
    *,
    n: int = 10_000,
) -> list[LeverageOutcome]:
    """For each league where I'm trailing, the best swap of a not-yet-started starter, pushed
    once per (week, swap). Advisory: the swap is still made by hand, in Sleeper."""
    sleeper, store = services.sleeper, services.store
    user = sleeper.get_user(settings.sleeper_username)
    if user is None:
        raise DailyError(f"Sleeper has no user named {settings.sleeper_username!r}")
    players = sleeper.get_players()
    projections, _files = _projections(settings, players, plan.season, plan.week)

    outcomes: list[LeverageOutcome] = []
    claims: list[tuple[str, str]] = []  # (league id, dedupe key) to release if the push fails
    for lid in league_ids:
        run_id = store.start_run(lid, plan.run_key)
        if not projections:
            store.finish_run(run_id, degraded_flags=["projections_missing"])
            outcomes.append(LeverageOutcome(lid, run_id, "degraded", reason="no projections"))
            continue
        try:
            with log_context(league_id=lid, run_id=run_id):
                outcome, key = _league_leverage(
                    lid, run_id, plan, services, user.user_id, players, projections, games, now, n
                )
        except HttpError as exc:
            store.finish_run(run_id, status="failed", degraded_flags=[f"sleeper:{exc}"])
            outcomes.append(LeverageOutcome(lid, run_id, "failed", reason=str(exc)))
            continue
        store.finish_run(run_id)
        outcomes.append(outcome)
        if key is not None:
            claims.append((lid, key))

    lines = [o.line for o in outcomes if o.line]
    sent = False
    if lines and services.push is not None:
        message = PushMessage(
            title="Live leverage: a swap that raises your odds",
            body="\n".join(lines),
            key=f"leverage-{now:%Y%m%d%H%M}",
            priority="high",
        )
        try:
            services.push.send(message)
            sent = True
        except PushError as exc:
            log.warning("leverage push failed: %s", exc)
    if not sent:
        for lid, key in claims:
            store.unmark_sent(lid, key, "push")  # not delivered: the next poll tries again
    return outcomes


def _league_leverage(
    lid: str,
    run_id: str,
    plan: Plan,
    services: Services,
    user_id: str,
    players: dict[str, Player],
    projections: Sequence[ProjectedStatLine],
    games: Sequence[Game],
    now: datetime,
    n: int,
) -> tuple[LeverageOutcome, str | None]:
    """One league's leverage check, and the dedupe key it claimed (None: nothing to push)."""
    sleeper, store = services.sleeper, services.store
    league = sleeper.get_league(lid)
    rosters = sleeper.get_rosters(lid)
    matchups = sleeper.get_matchups(lid, plan.week)
    roster = next((r for r in rosters if r.is_owned_by(user_id)), None)
    mine = next((m for m in matchups if roster and m.roster_id == roster.roster_id), None)
    theirs = next(
        (
            m
            for m in matchups
            if mine and m.matchup_id == mine.matchup_id and m.roster_id != mine.roster_id
        ),
        None,
    )
    if mine is None or theirs is None or mine.matchup_id is None:
        return LeverageOutcome(lid, run_id, "success", reason="no matchup this week"), None

    points = projected_points(projections, league.scoring_settings, players)
    residuals = residuals_by_player(points, players, store.latest_distribution_params(lid))
    their_starters = [p for p in theirs.starters if p not in EMPTY_SLOTS]
    involved = [*mine.players, *their_starters]
    fractions: dict[str, float] = {}
    for pid in involved:
        player = players.get(pid)
        game = game_for_team(games, player.team if player else None, plan.week)
        if game is not None:
            elapsed = (now - game.kickoff).total_seconds() / 60
            fractions[pid] = fraction_left(elapsed, GAME_LENGTH.total_seconds() / 60)
    positions = {p: players[p].position or "?" for p in involved if p in players}
    live_points = {**theirs.players_points, **mine.players_points}
    unavailable = frozenset(unavailable_players(players, rosters))

    def live(ids: Sequence[str]) -> list[LivePlayer]:
        return live_players(
            ids,
            positions=positions,
            projections=points,
            residuals=residuals,
            points=live_points,
            fractions=fractions,
            unavailable=unavailable,
        )

    slots = league.starter_slots
    starters = [
        (slot, None if p in EMPTY_SLOTS else p)
        for slot, p in zip(slots, mine.starters or [""] * len(slots), strict=True)
    ]
    result = evaluate_leverage(live(mine.players), starters, live(their_starters), n=n)
    best = result.best
    if best is None:
        return LeverageOutcome(lid, run_id, "success"), None
    key = f"leverage:{plan.week}:{best.bench}:{best.start}"
    if not store.mark_sent(lid, key, "push"):
        return LeverageOutcome(lid, run_id, "success", reason="already pushed"), None
    line = (
        f"{league.name}: trailing {mine.points:.1f}-{theirs.points:.1f}. Start "
        f"{_name(players, best.start)} over {_name(players, best.bench)} "
        f"(win {result.win_probability:.0%} → {best.win_probability:.0%})"
    )
    return LeverageOutcome(lid, run_id, "success", line=line), key


def _name(players: dict[str, Player], pid: str) -> str:
    player = players.get(pid)
    return player.display_name if player else pid
