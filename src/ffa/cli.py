"""The ``ffa`` command line interface.

Some subcommands are still placeholders (they say so when run). Commands that
operate on a league take ``--league-id`` and default to every league in
``SLEEPER_LEAGUE_IDS``.
"""

import json
from collections import Counter
from datetime import UTC, datetime, time
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import anthropic
import typer

from ffa.agents.base import AgentClient
from ffa.backtest.fetch import (
    BacktestError,
    default_weeks,
    load_season,
    parse_weeks,
    past_league,
)
from ffa.backtest.replay import LABELS, VARIANTS, ReplayConfig, replay_season
from ffa.backtest.report import render_markdown, summarize, to_json
from ffa.config import Settings, get_settings
from ffa.data.csv_projections import import_projections_dir, import_projections_file
from ffa.data.fantasycalc import FantasyCalcClient
from ffa.data.feeds_config import ConfigError
from ffa.data.matching import MIN_CONFIDENCE, Matcher
from ffa.data.news import SourceError
from ffa.data.news_service import NewsService
from ffa.data.news_view import items_touching, render_news
from ffa.data.nflverse_stats import NflverseStatsSource, WeeklyActual
from ffa.data.projections import ProjectionError
from ffa.data.schedule import Game, NflverseScheduleSource, current_week
from ffa.data.weather import OpenMeteoClient
from ffa.email.digest import build_message, sample_digest
from ffa.email.dryrun import DEFAULT_OUT_DIR, FileProvider
from ffa.email.fallback import FallbackProvider
from ffa.email.postmark import PostmarkProvider
from ffa.email.provider import EmailError, EmailProvider
from ffa.email.resend import ResendProvider
from ffa.http import HttpError
from ffa.jobs.bye_view import render_grid
from ffa.jobs.daily import DailyError, run_daily
from ffa.jobs.feedback import FeedbackError, FeedbackSource, collect
from ffa.jobs.healthcheck import HealthcheckClient
from ffa.jobs.orchestrator import Plan, Trigger, plan_morning, plan_poll
from ffa.jobs.runner import RunOutcome, Services, execute
from ffa.jobs.schedule_gate import TargetTime, is_target_window, parse_local_time
from ffa.jobs.status import build_status
from ffa.jobs.status import render as render_status
from ffa.jobs.status import to_dict as status_dict
from ffa.logs import configure_logging, log_context
from ffa.preferences import PreferencesError, load_preferences
from ffa.push.dryrun import FilePushProvider
from ffa.push.ntfy import NtfyProvider
from ffa.push.provider import PushProvider
from ffa.sim.byes import build_grid
from ffa.sim.scout import ScoutConfig
from ffa.sim.variance import DEFAULT_MIN_SAMPLE, compute_distribution_params
from ffa.sim.waivers import fantasy_points, season_model
from ffa.sleeper import SleeperClient
from ffa.sleeper.models import NflState, Player
from ffa.sleeper.roster_view import build_roster_view, render_roster
from ffa.store.state import StateStore

app = typer.Typer(
    name="ffa",
    help="Fantasy football advisor for Sleeper. Advisory only: it never takes actions for you.",
    no_args_is_help=True,
)

LeagueOption = Annotated[
    list[str] | None,
    typer.Option("--league-id", help="League to act on; repeatable. Defaults to all configured."),
]


def _resolve_leagues(league_id: list[str] | None) -> list[str]:
    """Return the leagues to operate on, falling back to the configured set."""
    if league_id:
        return list(league_id)
    leagues = get_settings().league_ids
    if not leagues:
        raise typer.BadParameter(
            "No leagues configured. Set SLEEPER_LEAGUE_IDS or pass --league-id."
        )
    return leagues


def _already_succeeded_today(
    store: StateStore, league_id: str, midnight_local: datetime, job_type: str = "daily"
) -> bool:
    """Has ``league_id`` already had a non-failed ``job_type`` run since local midnight?

    Used by ``--skip-if-succeeded-today`` (a backup run): a run that is still ``running``
    (killed mid-flight, never reaching ``finish_run``) does not count, so a genuinely stuck
    primary run is retried rather than mistaken for a success.
    """
    run = store.latest_run(league_id, job_type=job_type)
    if run is None or run.started < midnight_local.astimezone(UTC):
        return False
    return run.status in ("success", "degraded")


def sleeper_client(*, refresh: bool = False) -> SleeperClient:
    """The live Sleeper client. A seam so tests can swap in a fixture-backed one."""
    return SleeperClient.from_settings(get_settings(), refresh=refresh)


def news_service(*, refresh: bool = False) -> NewsService:
    """The live news service. A seam so tests can swap in a fixture-backed one."""
    return NewsService.from_settings(get_settings(), refresh=refresh)


def nflverse_stats_source(
    matcher: Matcher, *, season: int, refresh: bool = False
) -> NflverseStatsSource:
    """The live nflverse weekly-stats client. A seam so tests can swap in a fixture-backed one."""
    return NflverseStatsSource.from_settings(
        get_settings(), matcher, season=season, refresh=refresh
    )


def email_provider(*, dry_run: bool, out_dir: Path = DEFAULT_OUT_DIR) -> EmailProvider:
    """The provider to send through. A seam so tests can swap in a fake one."""
    if dry_run:
        return FileProvider(out_dir)
    settings = get_settings()
    providers: list[EmailProvider] = []
    if settings.resend_api_key:
        providers.append(ResendProvider.from_settings(settings))
    if settings.postmark_server_token:
        providers.append(PostmarkProvider.from_settings(settings))
    if not providers:
        raise EmailError("no email provider is configured", provider="none")
    return providers[0] if len(providers) == 1 else FallbackProvider(providers)


def _can_send(settings: Settings) -> bool:
    return bool(settings.resend_api_key or settings.postmark_server_token)


def state_store() -> StateStore:
    """The durable state store. A seam so tests can swap in an in-memory one."""
    return StateStore.from_settings(get_settings())


def agent_client(*, already_spent_usd: float) -> AgentClient:
    """The live Anthropic-backed agent client. A seam so tests can swap in a fake one."""
    return AgentClient.from_settings(get_settings(), already_spent_usd=already_spent_usd)


def schedule_source(*, refresh: bool = False) -> NflverseScheduleSource:
    """The live nflverse schedule client. A seam so tests can swap in a fixture-backed one."""
    return NflverseScheduleSource.from_settings(get_settings(), refresh=refresh)


def weather_client() -> OpenMeteoClient:
    """The live Open-Meteo client. A seam so tests can swap in a fixture-backed one."""
    return OpenMeteoClient.from_settings(get_settings())


def fantasycalc_client() -> FantasyCalcClient:
    """The live FantasyCalc client. A seam so tests can swap in a fixture-backed one."""
    return FantasyCalcClient.from_settings(get_settings())


def push_provider(*, dry_run: bool, out_dir: Path = DEFAULT_OUT_DIR) -> PushProvider | None:
    """Where pushes go: a file on a dry run, ntfy when NTFY_TOPIC is set, else nowhere."""
    if dry_run:
        return FilePushProvider(out_dir)
    settings = get_settings()
    if not settings.ntfy_topic:
        return None
    return NtfyProvider.from_settings(settings)


def healthcheck_client() -> HealthcheckClient:
    """The live Healthchecks.io client. A seam so tests can swap in a fake one."""
    return HealthcheckClient.from_settings(get_settings())


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _todo(command: str, leagues: list[str]) -> None:
    """Report what a command would do once implemented."""
    typer.echo(f"[not implemented] {command} for league(s): {', '.join(leagues)}")


@app.command()
def config() -> None:
    """Show the resolved configuration, with secrets redacted."""
    settings = get_settings()
    typer.echo(f"sleeper_username: {settings.sleeper_username or '(unset)'}")
    typer.echo(f"league_ids:       {', '.join(settings.league_ids) or '(none)'}")
    typer.echo(f"email_to:         {settings.email_to or '(unset)'}")
    typer.echo(f"timezone:         {settings.timezone}")
    for name in (
        "anthropic_api_key",
        "resend_api_key",
        "postmark_server_token",
        "feedback_ntfy_topic",
        "healthcheck_url",
    ):
        typer.echo(f"{name + ':':<18} {'set' if getattr(settings, name) else '(unset)'}")


@app.command()
def roster(
    league_id: LeagueOption = None,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore cached responses and re-fetch.")
    ] = False,
) -> None:
    """Print your roster: position, team, injury status, and starter or bench."""
    username = get_settings().sleeper_username
    if not username:
        raise typer.BadParameter("SLEEPER_USERNAME is not set.")
    leagues = _resolve_leagues(league_id)

    failed = False
    try:
        with sleeper_client(refresh=refresh) as sleeper:
            user = sleeper.get_user(username)
            if user is None:
                typer.echo(f"error: Sleeper has no user named {username!r}.", err=True)
                raise typer.Exit(1)
            players = sleeper.get_players()
            for lid in leagues:
                league = sleeper.get_league(lid)
                mine = next(
                    (r for r in sleeper.get_rosters(lid) if r.is_owned_by(user.user_id)), None
                )
                if mine is None:
                    typer.echo(f"error: {username} has no roster in league {lid}.", err=True)
                    failed = True
                    continue
                members = {m.user_id: m for m in sleeper.get_league_users(lid)}
                me = members.get(user.user_id)
                team = (me.team_name if me else None) or user.display_name or username
                typer.echo(f"{league.name} [{lid}] · {league.season} · {team}")
                typer.echo(render_roster(build_roster_view(league, mine, players)))
                typer.echo("")
    except HttpError as exc:
        typer.echo(f"error: Sleeper request failed: {exc} ({exc.url})", err=True)
        raise typer.Exit(1) from exc
    if failed:
        raise typer.Exit(1)


@app.command()
def news(
    league_id: LeagueOption = None,
    hours: Annotated[
        int, typer.Option(min=1, help="Only items published in the last this-many hours.")
    ] = 24,
    min_confidence: Annotated[
        float,
        typer.Option(min=0.0, max=1.0, help="How sure the player match must be (0 to 1)."),
    ] = MIN_CONFIDENCE,
    show_unmatched: Annotated[
        bool, typer.Option("--show-unmatched", help="List items not tied to any player.")
    ] = False,
    summaries: Annotated[
        bool, typer.Option("--summaries", help="Show each item's summary, as published.")
    ] = False,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore cached responses and re-fetch.")
    ] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Log sources, failures, and unmatched items.")
    ] = False,
) -> None:
    """Show recent news that touches your roster: injuries, reports, and beat coverage."""
    settings = get_settings()
    if not settings.sleeper_username:
        raise typer.BadParameter("SLEEPER_USERNAME is not set.")
    leagues = _resolve_leagues(league_id)
    try:
        tz = ZoneInfo(settings.timezone)
    except ZoneInfoNotFoundError as exc:
        raise typer.BadParameter(f"TIMEZONE {settings.timezone!r} is not a valid zone.") from exc
    configure_logging(settings, verbose=verbose)

    now = _utcnow()
    rosters: dict[str, tuple[str, set[str]]] = {}  # league_id -> (heading, rostered player ids)
    try:
        with sleeper_client(refresh=refresh) as sleeper:
            user = sleeper.get_user(settings.sleeper_username)
            if user is None:
                typer.echo(
                    f"error: Sleeper has no user named {settings.sleeper_username!r}.", err=True
                )
                raise typer.Exit(1)
            players = sleeper.get_players()
            season = int(sleeper.get_nfl_state().season)
            for lid in leagues:
                league = sleeper.get_league(lid)
                mine = next(
                    (r for r in sleeper.get_rosters(lid) if r.is_owned_by(user.user_id)), None
                )
                if mine is None:
                    typer.echo(f"error: no roster for you in league {lid}.", err=True)
                    continue
                me = next(
                    (m for m in sleeper.get_league_users(lid) if m.user_id == user.user_id), None
                )
                team = (
                    (me.team_name if me else None) or user.display_name or settings.sleeper_username
                )
                rosters[lid] = (f"{league.name} [{lid}] · {team}", set(mine.players))
    except HttpError as exc:
        typer.echo(f"error: Sleeper request failed: {exc} ({exc.url})", err=True)
        raise typer.Exit(1) from exc
    if not rosters:
        raise typer.Exit(1)

    try:
        with news_service(refresh=refresh) as service:
            report = service.collect(
                players,
                season=season,
                roster_ids=set().union(*(ids for _, ids in rosters.values())),
                now=now,
                min_confidence=min_confidence,
            )
    except ConfigError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc

    for heading, ids in rosters.values():
        window = items_touching(report.items, ids, now=now, hours=hours)
        typer.echo(f"{heading} · news from the last {hours}h ({len(window)} item(s))")
        typer.echo(render_news(window, players, tz=tz, summaries=summaries))
        typer.echo("")

    for name, why in report.sources_failed.items():
        typer.echo(f"warning: source {name} failed: {why}", err=True)
    typer.echo(
        f"sources: {len(report.sources_ok)} ok, {len(report.sources_failed)} failed · "
        f"{len(report.unmatched)} item(s) not tied to any player"
        f"{'' if show_unmatched or not report.unmatched else ' (--show-unmatched lists them)'}"
    )
    if show_unmatched:
        for entry in report.unmatched:
            typer.echo(f"  [{entry.item.source.removeprefix('rss:')}] {entry.item.headline}")
            typer.echo(f"      why: {entry.reason}")
    if not report.sources_ok:
        raise typer.Exit(1)


@app.command()
def sync(league_id: LeagueOption = None) -> None:
    """Pull fresh league state from Sleeper into the local store."""
    _todo("sync", _resolve_leagues(league_id))


@app.command(name="import-projections")
def import_projections(
    source: Annotated[
        str | None,
        typer.Option(help="Import one specific CSV instead of scanning PROJECTIONS_DIR."),
    ] = None,
    week: Annotated[
        int | None, typer.Option(help="NFL week; defaults to the current week.")
    ] = None,
    show_unmatched: Annotated[
        bool, typer.Option("--show-unmatched", help="List rows that couldn't be matched.")
    ] = False,
    refresh: Annotated[
        bool,
        typer.Option("--refresh", help="Ignore cached responses and re-fetch Sleeper players."),
    ] = False,
) -> None:
    """Import weekly consensus projections from CSVs, matched to Sleeper players.

    Validates columns, matches each row to a Sleeper player (fuzzy name/team/position), and
    never drops a row it couldn't match — see --show-unmatched. CSV only: no scraper or paid
    API, per CLAUDE.md rule 2. Files come from PROJECTIONS_DIR (data/projections/ by default;
    see data/projections/README.md for the expected columns).
    """
    settings = get_settings()
    if not settings.sleeper_username:
        raise typer.BadParameter("SLEEPER_USERNAME is not set.")
    configure_logging(settings)

    try:
        with sleeper_client(refresh=refresh) as sleeper:
            players = sleeper.get_players()
            state = sleeper.get_nfl_state()
    except HttpError as exc:
        typer.echo(f"error: Sleeper request failed: {exc} ({exc.url})", err=True)
        raise typer.Exit(1) from exc

    resolved_week = week or state.week
    matcher = Matcher(players)

    if source is not None:
        path = Path(source)
        if not path.is_file():
            typer.echo(f"error: no such file: {path}", err=True)
            raise typer.Exit(1)
        try:
            batch = import_projections_file(
                path, matcher, season=int(state.season), week=resolved_week
            )
        except ProjectionError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise typer.Exit(1) from exc
        items, unmatched, files_ok, files_failed = (
            batch.items,
            batch.unmatched,
            [path.name],
            {},
        )
    else:
        directory = settings.projections_dir
        if not directory.is_dir():
            typer.echo(f"error: PROJECTIONS_DIR does not exist: {directory}", err=True)
            raise typer.Exit(1)
        report = import_projections_dir(
            directory, matcher, season=int(state.season), week=resolved_week
        )
        items, unmatched, files_ok, files_failed = (
            report.items,
            report.unmatched,
            report.files_ok,
            report.files_failed,
        )

    typer.echo(
        f"week {resolved_week}: {len(items)} row(s) matched, {len(unmatched)} unmatched · "
        f"{len(files_ok)} file(s) ok, {len(files_failed)} failed"
        f"{'' if show_unmatched or not unmatched else ' (--show-unmatched lists them)'}"
    )
    if show_unmatched:
        for entry in unmatched:
            typer.echo(f"  [{entry.source}] {entry.row} — {entry.reason}")
    for name, why in files_failed.items():
        typer.echo(f"warning: file {name} failed: {why}", err=True)
    if not files_ok:
        raise typer.Exit(1)


@app.command()
def simulate(league_id: LeagueOption = None) -> None:
    """Run the deterministic lineup and matchup simulation."""
    _todo("simulate", _resolve_leagues(league_id))


@app.command(name="compute-variance")
def compute_variance(
    league_id: LeagueOption = None,
    season: Annotated[
        int | None, typer.Option(help="NFL season; defaults to the current one.")
    ] = None,
    trailing_weeks: Annotated[
        int, typer.Option(help="How many of a player's most recent games to use.")
    ] = 6,
    min_sample: Annotated[
        int, typer.Option(help="Minimum pooled player-weeks before a bucket is trusted.")
    ] = DEFAULT_MIN_SAMPLE,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore cached responses and re-fetch.")
    ] = False,
) -> None:
    """Estimate outcome spread from nflverse's actual weekly stats and store it per league.

    A proxy for projection error (CLAUDE.md rule 2): this never chooses or adjusts a
    projection's mean, only how wide a range a simulator should sample around one.
    """
    settings = get_settings()
    if not settings.sleeper_username:
        raise typer.BadParameter("SLEEPER_USERNAME is not set.")
    leagues = _resolve_leagues(league_id)
    configure_logging(settings)

    try:
        with sleeper_client(refresh=refresh) as sleeper:
            players = sleeper.get_players()
            resolved_season = season or int(sleeper.get_nfl_state().season)
            matcher = Matcher(players)
            with nflverse_stats_source(
                matcher, season=resolved_season, refresh=refresh
            ) as stats_source:
                weekly_actuals = stats_source.fetch()

            weeks_seen = [w.week for w in weekly_actuals]
            week_start = min(weeks_seen) if weeks_seen else None
            week_end = max(weeks_seen) if weeks_seen else None

            with state_store() as store:
                for lid in leagues:
                    league = sleeper.get_league(lid)
                    store.upsert_league(league)
                    buckets = compute_distribution_params(
                        weekly_actuals,
                        league.scoring_settings,
                        trailing_weeks=trailing_weeks,
                        min_sample=min_sample,
                    )
                    for bucket in buckets:
                        store.save_distribution_params(
                            lid,
                            position=bucket.position,
                            tier=bucket.tier,
                            role=bucket.role,
                            season=str(resolved_season),
                            week_start=week_start,
                            week_end=week_end,
                            sample_size=bucket.sample_size,
                            payload=dict(bucket.payload),
                        )
                    typer.echo(
                        f"{lid}: {len(buckets)} bucket(s) from {len(weekly_actuals)} "
                        f"weekly stat line(s) (season {resolved_season})"
                    )
    except HttpError as exc:
        typer.echo(f"error: Sleeper request failed: {exc} ({exc.url})", err=True)
        raise typer.Exit(1) from exc
    except SourceError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def advise(league_id: LeagueOption = None) -> None:
    """Generate advice: code builds the options, agents interpret and prioritize."""
    _todo("advise", _resolve_leagues(league_id))


@app.command(name="send-email")
def send_email(
    dry_run: Annotated[bool, typer.Option(help="Render the digest without sending it.")] = False,
) -> None:
    """Render and send the daily digest."""
    typer.echo(f"[not implemented] send-email (dry_run={dry_run})")


@app.command(name="email-test")
def email_test(
    dry_run: Annotated[
        bool, typer.Option(help="Write the sample digest to out/ instead of sending it.")
    ] = False,
) -> None:
    """Send a sample digest so you can see the layout before real recommendations exist."""
    settings = get_settings()
    if not dry_run and not settings.email_to:
        raise typer.BadParameter("EMAIL_TO is not set. Set it, or pass --dry-run to preview.")
    if not dry_run and not _can_send(settings):
        raise typer.BadParameter(
            "Neither RESEND_API_KEY nor POSTMARK_SERVER_TOKEN is set. Set one, or pass "
            "--dry-run to preview."
        )

    now = _utcnow()
    digest = sample_digest(now)
    message = build_message(
        digest,
        sender=settings.email_from,
        to=settings.email_to or "preview@example.test",
        idempotency_key=f"email-test:{now.isoformat()}",
    )
    provider = email_provider(dry_run=dry_run)
    try:
        result = provider.send(message)
    except EmailError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc
    finally:
        provider.close()
    verb = "written to" if dry_run else "sent via"
    typer.echo(f"sample digest {verb} {result.provider}: {result.reference}")


@app.command()
def daily(
    league_id: LeagueOption = None,
    dry_run: Annotated[
        bool, typer.Option(help="Write the digest to out/ instead of sending it.")
    ] = False,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore cached responses and re-fetch.")
    ] = False,
    if_local_time: Annotated[
        str | None,
        typer.Option(
            "--if-local-time",
            help=(
                "Only run if TIMEZONE's current local time is within --window-minutes of this "
                "HH:MM. Lets two UTC cron firings bracket a daylight-saving change: whichever "
                "one isn't the real target exits immediately, without pinging Healthchecks.io."
            ),
        ),
    ] = None,
    window_minutes: Annotated[
        int,
        typer.Option(help="Minutes either side of --if-local-time that still count as a match."),
    ] = 20,
    skip_if_succeeded_today: Annotated[
        bool,
        typer.Option(
            "--skip-if-succeeded-today",
            help=(
                "Drop leagues that already have a success or degraded 'daily' run since local "
                "midnight. For a backup run: it only does anything for a league whose primary "
                "run today didn't record success."
            ),
        ),
    ] = False,
) -> None:
    """Ingest, validate, run the News and Editor agents, and email the digest.

    Advisory only, as always: this reads Sleeper and news, and sends one email. It
    never touches a roster, waiver, or trade.
    """
    settings = get_settings()
    if not settings.sleeper_username:
        raise typer.BadParameter("SLEEPER_USERNAME is not set.")
    if not settings.anthropic_api_key:
        raise typer.BadParameter("ANTHROPIC_API_KEY is not set.")
    if not dry_run and not settings.email_to:
        raise typer.BadParameter("EMAIL_TO is not set. Set it, or pass --dry-run.")
    if not dry_run and not _can_send(settings):
        raise typer.BadParameter(
            "Neither RESEND_API_KEY nor POSTMARK_SERVER_TOKEN is set. Set one, or pass --dry-run."
        )
    leagues = _resolve_leagues(league_id)
    try:
        tz = ZoneInfo(settings.timezone)
    except ZoneInfoNotFoundError as exc:
        raise typer.BadParameter(f"TIMEZONE {settings.timezone!r} is not a valid zone.") from exc
    configure_logging(settings)

    now = _utcnow()

    if if_local_time is not None:
        try:
            target = parse_local_time(if_local_time)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if not is_target_window(now, settings.timezone, TargetTime(target, window_minutes)):
            typer.echo(
                f"local time is {now.astimezone(tz):%H:%M} ({settings.timezone}), outside the "
                f"{if_local_time} ±{window_minutes}m window; nothing to do here "
                "(the other cron firing covers this)."
            )
            return

    # The daily cost cap resets at local midnight (CLAUDE.md: TIMEZONE governs "today").
    midnight_local = datetime.combine(now.astimezone(tz).date(), time.min, tzinfo=tz)

    with healthcheck_client() as hc, state_store() as store:
        if skip_if_succeeded_today:
            leagues = [
                lid for lid in leagues if not _already_succeeded_today(store, lid, midnight_local)
            ]
            if not leagues:
                typer.echo(
                    "every requested league already has a successful run today; nothing for "
                    "this backup run to do."
                )
                hc.ping_success()
                return

        agent = agent_client(already_spent_usd=store.spend_since(midnight_local.astimezone(UTC)))
        provider = email_provider(dry_run=dry_run)
        try:
            with sleeper_client(refresh=refresh) as sleeper, news_service(refresh=refresh) as news:
                result = run_daily(
                    settings,
                    leagues,
                    sleeper=sleeper,
                    news=news,
                    store=store,
                    email=provider,
                    agent_client=agent,
                    now=now,
                )
        except DailyError as exc:
            typer.echo(f"error: {exc}", err=True)
            hc.ping_fail()
            raise typer.Exit(1) from exc
        except HttpError as exc:
            typer.echo(f"error: Sleeper request failed: {exc} ({exc.url})", err=True)
            hc.ping_fail()
            raise typer.Exit(1) from exc
        except EmailError as exc:
            typer.echo(f"error: {exc}", err=True)
            hc.ping_fail()
            raise typer.Exit(1) from exc
        finally:
            provider.close()

        for outcome in result.outcomes:
            note = f" ({outcome.reason})" if outcome.reason else ""
            typer.echo(f"{outcome.league_id}: {outcome.status}{note}")
        if result.research is not None:
            typer.echo(result.research.line())
        if result.sent is None:
            typer.echo("nothing to email: every league was blocked or unreachable")
        else:
            verb = "written to" if dry_run else "sent via"
            typer.echo(f"digest {verb} {result.sent.provider}: {result.sent.reference}")
        typer.echo(f"agent spend this run: ${agent.run_cost_usd:.4f} ({agent.run_tokens} tokens)")

        if any(o.status == "failed" for o in result.outcomes):
            hc.ping_fail()
            raise typer.Exit(1)
        hc.ping_success()


@app.command(name="bye-grid")
def bye_grid(
    league_id: LeagueOption = None,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore cached responses and re-fetch.")
    ] = False,
) -> None:
    """Show your roster week by week: byes, injuries, unfillable slots, and projected points
    short of full strength (with rest-of-season projections imported)."""
    settings = get_settings()
    if not settings.sleeper_username:
        raise typer.BadParameter("SLEEPER_USERNAME is not set.")
    leagues = _resolve_leagues(league_id)
    try:
        with sleeper_client(refresh=refresh) as sleeper:
            user = sleeper.get_user(settings.sleeper_username)
            if user is None:
                raise typer.BadParameter(f"Sleeper has no user {settings.sleeper_username!r}.")
            players = sleeper.get_players()
            state = sleeper.get_nfl_state()
            season = int(state.season)
            with schedule_source(refresh=refresh) as schedule:
                games = schedule.fetch(season=season)
            week = current_week(games, _utcnow()) or state.week
            ros = import_projections_dir(
                settings.ros_projections_dir, Matcher(players), season=season, week=week
            ).items
            for lid in leagues:
                league = sleeper.get_league(lid)
                mine = next(
                    (r for r in sleeper.get_rosters(lid) if r.is_owned_by(user.user_id)), None
                )
                if mine is None:
                    typer.echo(f"{league.name}: you have no roster here")
                    continue
                slots = league.starter_slots
                rates = None
                if ros:
                    points = fantasy_points(ros, league.scoring_settings, players)
                    rates = dict(
                        season_model(points, players, games, from_week=week, slots=slots).rate
                    )
                grid = build_grid(
                    mine.players, players, games, slots, current_week=week, rates=rates
                )
                typer.echo(f"{league.name} — from week {week}")
                typer.echo(render_grid(grid, players))
                typer.echo("")
    except (HttpError, SourceError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def orchestrate(
    trigger: Annotated[
        str,
        typer.Option(
            help=(
                "morning: the once-a-day run (daily, Tuesday waiver prep, Wed-Fri lock reminder, "
                "Monday recap). poll: the game-day check (Sunday pre-kickoff at T-90 and its "
                "backup, live leverage), which usually has nothing to do."
            )
        ),
    ] = "morning",
    league_id: LeagueOption = None,
    dry_run: Annotated[
        bool, typer.Option(help="Write the email and push to out/ instead of sending them.")
    ] = False,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore cached responses and re-fetch.")
    ] = False,
    if_local_time: Annotated[
        str | None,
        typer.Option("--if-local-time", help="morning only: same DST gate as `ffa daily`."),
    ] = None,
    window_minutes: Annotated[
        int, typer.Option(help="Minutes either side of --if-local-time that still match.")
    ] = 20,
    skip_if_succeeded_today: Annotated[
        bool,
        typer.Option(
            "--skip-if-succeeded-today",
            help="morning only: drop leagues whose run of today's job already succeeded.",
        ),
    ] = False,
    skeptic: Annotated[
        bool | None,
        typer.Option(
            "--skeptic/--no-skeptic",
            help="Run the Skeptic on lineup and waiver advice (default: SKEPTIC_ENABLED).",
        ),
    ] = None,
    forecasters: Annotated[
        bool | None,
        typer.Option(
            "--forecasters/--no-forecasters",
            help="Put close start/sit calls to three forecasters (default: FORECASTERS_ENABLED).",
        ),
    ] = None,
    trade_sim: Annotated[
        bool | None,
        typer.Option(
            "--trade-sim/--no-trade-sim",
            help="Simulate negotiations for trade ideas, a prototype (default: TRADE_SIM_ENABLED).",
        ),
    ] = None,
) -> None:
    """Decide what today's (or right now's) job is, and run it.

    Advisory only: this reads Sleeper, the schedule, news, and weather, and sends an email
    and/or a push. It never touches a roster, waiver, or trade.
    """
    if trigger != "morning" and trigger != "poll":
        raise typer.BadParameter("--trigger must be morning or poll")
    settings = get_settings()
    toggles = {
        "skeptic_enabled": skeptic,
        "forecasters_enabled": forecasters,
        "trade_sim_enabled": trade_sim,
    }
    settings = settings.model_copy(update={k: v for k, v in toggles.items() if v is not None})
    if not settings.sleeper_username:
        raise typer.BadParameter("SLEEPER_USERNAME is not set.")
    if not settings.anthropic_api_key:
        raise typer.BadParameter("ANTHROPIC_API_KEY is not set.")
    if not dry_run and not (settings.email_to and _can_send(settings)):
        raise typer.BadParameter(
            "EMAIL_TO and RESEND_API_KEY (or POSTMARK_SERVER_TOKEN) must be set, or pass --dry-run."
        )
    leagues = _resolve_leagues(league_id)
    try:
        tz = ZoneInfo(settings.timezone)
    except ZoneInfoNotFoundError as exc:
        raise typer.BadParameter(f"TIMEZONE {settings.timezone!r} is not a valid zone.") from exc
    configure_logging(settings)

    now = _utcnow()
    morning = trigger == "morning"
    if morning and if_local_time is not None:
        try:
            target = parse_local_time(if_local_time)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        if not is_target_window(now, settings.timezone, TargetTime(target, window_minutes)):
            typer.echo(
                f"local time is {now.astimezone(tz):%H:%M} ({settings.timezone}), outside the "
                f"{if_local_time} ±{window_minutes}m window; nothing to do here."
            )
            return
    midnight_local = datetime.combine(now.astimezone(tz).date(), time.min, tzinfo=tz)

    with healthcheck_client() as hc, state_store() as store:
        # A poll pings nothing: its cadence isn't regular enough for a liveness check, and the
        # morning run's ping already proves the job runs at all.
        def fail(message: str, exc: Exception) -> typer.Exit:
            typer.echo(f"error: {message}", err=True)
            if morning:
                hc.ping_fail()
            return typer.Exit(1)

        try:
            with sleeper_client(refresh=refresh) as sleeper:
                state = sleeper.get_nfl_state()
            with schedule_source(refresh=refresh) as schedule:
                games: list[Game] = schedule.fetch(season=int(state.season))
        except (HttpError, SourceError) as exc:
            if not morning:
                raise fail(f"can't plan a game-day poll without the schedule: {exc}", exc) from exc
            typer.echo(f"warning: schedule unavailable ({exc}); planning without it", err=True)
            games = []

        if settings.feedback_ntfy_topic:
            _collect_feedback(settings, store)

        plans = _plans(
            "morning" if morning else "poll",
            now,
            settings.timezone,
            state,
            games,
            store,
            leagues,
            settings.live_leverage,
        )
        if not plans:
            typer.echo(f"{trigger}: nothing to do right now.")
            return

        for plan in plans:
            run_leagues = leagues
            if morning and skip_if_succeeded_today:
                run_leagues = [
                    lid
                    for lid in leagues
                    if not _already_succeeded_today(store, lid, midnight_local, plan.run_key)
                ]
                if not run_leagues:
                    typer.echo(f"{plan.job}: every league already succeeded today.")
                    hc.ping_success()
                    return
            typer.echo(f"{plan.reason} (week {plan.week}; runs: {', '.join(sorted(plan.steps))})")
            spent = store.spend_since(midnight_local.astimezone(UTC))
            try:
                with log_context(job=plan.job.value, run_key=plan.run_key):
                    outcome = _run_plan(
                        plan, settings, run_leagues, store, games, spent, dry_run, now
                    )
            except (DailyError, EmailError, PreferencesError) as exc:
                raise fail(str(exc), exc) from exc
            except HttpError as exc:
                raise fail(f"Sleeper request failed: {exc} ({exc.url})", exc) from exc
            if _report(outcome, dry_run) and morning:
                hc.ping_fail()
                raise typer.Exit(1)
        if morning:
            hc.ping_success()


def feedback_source(settings: Settings) -> FeedbackSource:
    """The live feedback poller. A seam so tests can swap in a fixture-backed one."""
    return FeedbackSource.from_settings(settings)


def _collect_feedback(settings: Settings, store: StateStore) -> None:
    """Record thumbs up/down clicks. Never stops a run: votes wait on ntfy for 12 hours."""
    try:
        with feedback_source(settings) as source:
            typer.echo(collect(source, store).line())
    except FeedbackError as exc:
        typer.echo(f"warning: {exc}", err=True)


def _plans(
    trigger: Trigger,
    now: datetime,
    timezone: str,
    state: NflState,
    games: list[Game],
    store: StateStore,
    leagues: list[str],
    live_leverage: bool,
) -> list[Plan]:
    if trigger == "morning":
        return [plan_morning(now, timezone=timezone, state=state, games=games)]

    def handled(run_key: str) -> bool:
        for lid in leagues:
            run = store.latest_run(lid, job_type=run_key)
            if run is None or run.status not in ("success", "degraded"):
                return False
        return True

    starts = [run.started for lid in leagues if (run := store.latest_run(lid, "transaction_watch"))]
    return plan_poll(
        now,
        state=state,
        games=games,
        handled=handled,
        live_leverage=live_leverage,
        last_watch=max(starts) if starts else None,
    )


def _run_plan(
    plan: Plan,
    settings: Settings,
    leagues: list[str],
    store: StateStore,
    games: list[Game],
    spent: float,
    dry_run: bool,
    now: datetime,
) -> RunOutcome:
    agent = agent_client(already_spent_usd=spent)
    email = email_provider(dry_run=dry_run)
    push = push_provider(dry_run=dry_run) if "push" in plan.steps else None
    if "push" in plan.steps and push is None:
        typer.echo("warning: NTFY_TOPIC is not set; no push will be sent", err=True)
    weather = weather_client() if "weather" in plan.steps else None
    values = fantasycalc_client() if "trades" in plan.steps else None
    # The pre-kickoff run re-pulls Sleeper's player file (normally once a day) so a player
    # ruled out this morning reads as Out, not as yesterday's status.
    fresh = "inactives" in plan.steps
    try:
        with sleeper_client(refresh=fresh) as sleeper, news_service(refresh=fresh) as news:
            services = Services(
                sleeper=sleeper,
                news=news,
                store=store,
                email=email,
                agent_client=agent,
                push=push,
                weather=weather,
                stats=_fetch_stats if plan.steps & {"news_agent", "waivers", "audit"} else None,
                trade_values=values.values if values is not None else None,
            )
            return execute(plan, settings, leagues, services, games, now)
    finally:
        email.close()
        if push is not None:
            push.close()
        if weather is not None:
            weather.close()
        if values is not None:
            values.close()


def _fetch_stats(players: dict[str, Player], season: int) -> list[WeeklyActual]:
    with nflverse_stats_source(Matcher(players), season=season) as source:
        return source.fetch()


def _report(outcome: RunOutcome, dry_run: bool) -> bool:
    """Print what happened; True if anything failed."""
    if outcome.skipped:
        typer.echo(f"skipped: {outcome.skipped}")
        return False
    failed = False
    if outcome.daily is not None:
        if outcome.daily.research is not None:
            typer.echo(outcome.daily.research.line())
        for o in outcome.daily.outcomes:
            note = f" ({o.reason})" if o.reason else ""
            typer.echo(f"{o.league_id}: {o.status}{note}")
            failed = failed or o.status == "failed"
        verb = "written to" if dry_run else "sent via"
        if outcome.daily.pushed is not None:
            typer.echo(f"push {verb} {outcome.daily.pushed.provider}")
        if outcome.daily.sent is not None:
            typer.echo(f"digest {verb} {outcome.daily.sent.provider}")
    for watch in outcome.watch:
        what = (
            "seeded the season's transactions"
            if watch.seeded
            else f"{len(watch.alerts)} new alert(s)"
        )
        typer.echo(f"{watch.league_id}: {watch.status}, {watch.reason or what}")
        failed = failed or watch.status == "failed"
    for lev in outcome.leverage:
        typer.echo(f"{lev.league_id}: {lev.status} {lev.line or lev.reason or 'no swap'}")
        failed = failed or lev.status == "failed"
    return failed


def backtest_agent_client(*, budget_usd: float) -> AgentClient:
    """The backtest's own Anthropic client: its budget is --budget-usd, separate from (and not
    counted against) the live DAILY_COST_CAP_USD. A seam so tests can swap in a fake one."""
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise typer.BadParameter("ANTHROPIC_API_KEY is not set (needed for the agent variants).")
    return AgentClient(
        client=anthropic.Anthropic(api_key=settings.anthropic_api_key), daily_cap_usd=budget_usd
    )


class _NoModel:
    """Stands in for Anthropic when no agent variant runs: any call is a bug."""

    class messages:
        @staticmethod
        def create(**_kwargs: object) -> object:
            raise AssertionError("no agent variant was requested, so no model call is allowed")


@app.command()
def backtest(
    league_id: LeagueOption = None,
    past_league_id: Annotated[
        str | None,
        typer.Option(help="Replay this league directly instead of --league-id's previous one."),
    ] = None,
    weeks: Annotated[
        str | None,
        typer.Option(help="Weeks to replay, e.g. 1-14 or 3,5,9-11 (default: regular season)."),
    ] = None,
    variants: Annotated[
        str,
        typer.Option(
            help="Comma-separated: actual, baseline, single_agent, multi_agent. The first two "
            "cost nothing; the agent variants call the models."
        ),
    ] = "actual,baseline,single_agent,multi_agent",
    blind: Annotated[
        bool,
        typer.Option(
            "--blind/--no-blind",
            help="Replace player names with pseudonyms in every prompt (default), so a model "
            "that has read about the season has less to recognize.",
        ),
    ] = True,
    budget_usd: Annotated[
        float, typer.Option(help="Stop making model calls once the backtest has spent this.")
    ] = 10.0,
    projections_dir: Annotated[
        Path | None,
        typer.Option(
            help="Per-week consensus CSVs: <dir>/week01/*.csv, ... "
            "(default: PROJECTIONS_DIR/backtest/<season>)."
        ),
    ] = None,
    out: Annotated[Path, typer.Option(help="Where the report goes.")] = DEFAULT_OUT_DIR
    / "backtest",
    n: Annotated[int, typer.Option(help="Simulations per lineup.")] = 10_000,
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Ignore cached responses and re-fetch.")
    ] = False,
) -> None:
    """Replay a past season week by week and compare your actual lineups, a projections-only
    baseline, a single agent, and the full multi-agent system.

    Every input is limited to what was known 90 minutes before each week's first Sunday
    kickoff, and the report lists anything that couldn't be guaranteed. Advisory only: it
    reads Sleeper and never touches a league.
    """
    settings = get_settings()
    if not settings.sleeper_username:
        raise typer.BadParameter("SLEEPER_USERNAME is not set.")
    chosen = {v.strip() for v in variants.split(",") if v.strip()}
    unknown = chosen - set(VARIANTS)
    if unknown or not chosen:
        raise typer.BadParameter(f"unknown variant(s) {sorted(unknown)}; choose from {VARIANTS}")
    uses_models = bool(chosen & {"single_agent", "multi_agent"})
    client = (
        backtest_agent_client(budget_usd=budget_usd)
        if uses_models
        else AgentClient(client=_NoModel(), daily_cap_usd=budget_usd)
    )
    configure_logging(settings)
    leagues = [past_league_id] if past_league_id else _resolve_leagues(league_id)
    out.mkdir(parents=True, exist_ok=True)
    try:
        with sleeper_client(refresh=refresh) as sleeper, news_service(refresh=refresh) as news:
            players = sleeper.get_players()
            user = sleeper.get_user(settings.sleeper_username)
            for lid in leagues:
                league = past_league(
                    sleeper, lid, past_league_id, user_id=user.user_id if user else None
                )
                season = int(league.season)
                replay_weeks = parse_weeks(weeks) if weeks else default_weeks(league)
                typer.echo(
                    f"{league.name} ({season}): loading weeks {replay_weeks[0]}-"
                    f"{replay_weeks[-1]}..."
                )

                def schedule_for(year: int) -> list[Game]:
                    with schedule_source(refresh=refresh) as source:
                        return source.fetch(season=year)

                def stats_for(year: int) -> list[WeeklyActual]:
                    try:
                        with nflverse_stats_source(
                            Matcher(players), season=year, refresh=refresh
                        ) as source:
                            return source.fetch()
                    except (HttpError, SourceError) as exc:
                        typer.echo(f"warning: nflverse {year} stats unavailable: {exc}", err=True)
                        return []

                def injuries_for(year: int) -> list[dict[str, str]]:
                    rows, _updated = news.injury_report(season=year).fetch_rows()
                    return rows

                data = load_season(
                    sleeper,
                    league,
                    username=settings.sleeper_username,
                    players=players,
                    weeks=replay_weeks,
                    schedule=schedule_for,
                    stats=stats_for,
                    injury_rows=injuries_for,
                    projections_dir=projections_dir
                    or settings.projections_dir / "backtest" / str(season),
                )
                stem = f"backtest-{league.league_id}-{season}"
                config = ReplayConfig(
                    client=client,
                    store=StateStore(out / f"{stem}.sqlite"),
                    lineup_model=settings.lineup_agent_model,
                    single_agent_model=settings.lineup_agent_model,
                    researcher_model=settings.news_agent_model,
                    skeptic_model=settings.skeptic_model,
                    forecaster_model=settings.forecaster_model,
                    scout=ScoutConfig.from_settings(settings),
                    variants=frozenset(chosen),  # type: ignore[arg-type]
                    blind=blind,
                    n=n,
                    concurrency=settings.research_concurrency,
                )
                result = replay_season(data, replay_weeks, config, league_name=league.name)
                names = {
                    pid: f"{p.display_name} ({p.position or '?'})" for pid, p in players.items()
                }
                by_label = Counter(c.label.split(":")[0] or "unlabeled" for c in client.calls)
                cost = {
                    "usd": client.run_cost_usd,
                    "calls": len(client.calls),
                    "tokens": client.run_tokens,
                    "by_label": dict(by_label),
                }
                report_path = out / f"{stem}.md"
                report_path.write_text(render_markdown(result, names, cost=cost), encoding="utf-8")
                (out / f"{stem}.json").write_text(to_json(result), encoding="utf-8")
                for v, summary in summarize(result).items():
                    typer.echo(
                        f"  {LABELS[v]}: {summary.points:.1f} points, {summary.wins}-"
                        f"{summary.losses}" + (f"-{summary.ties}" if summary.ties else "")
                    )
                if result.skipped:
                    typer.echo(f"  skipped {len(result.skipped)} week(s); see the report")
                typer.echo(f"  ${client.run_cost_usd:.2f} spent; report: {report_path}")
    except (HttpError, SourceError, BacktestError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def status(
    league_id: LeagueOption = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of text.")] = False,
) -> None:
    """Show the last run of each job per league, each league's health, and today's model
    spend. Reads only the state store: no network."""
    settings = get_settings()
    leagues = list(league_id) if league_id else settings.league_ids
    try:
        preferences = load_preferences(settings.preferences_file)
    except PreferencesError as exc:
        raise typer.BadParameter(str(exc)) from exc
    with state_store() as store:
        report = build_status(
            store,
            leagues,
            now=_utcnow(),
            timezone=settings.timezone,
            cap=settings.daily_cost_cap_usd,
            preferences=preferences,
        )
    typer.echo(json.dumps(status_dict(report), indent=2) if as_json else render_status(report))


@app.command(name="healthcheck-test")
def healthcheck_test(
    fail: Annotated[
        bool, typer.Option("--fail", help="Ping /fail instead of a success ping.")
    ] = False,
) -> None:
    """Ping Healthchecks.io directly, to test alerting without touching Sleeper or email.

    Use this to confirm the monitor actually alerts you: run with --fail, then check that
    Healthchecks.io shows the check as down and that you get notified.
    """
    settings = get_settings()
    if not settings.healthcheck_url:
        raise typer.BadParameter("HEALTHCHECK_URL is not set.")
    with healthcheck_client() as hc:
        if fail:
            hc.ping_fail()
            typer.echo("pinged .../fail")
        else:
            hc.ping_success()
            typer.echo("pinged success")


if __name__ == "__main__":  # pragma: no cover
    app()
