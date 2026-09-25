"""What each of the Orchestrator's jobs adds to one league's section, beyond the news digest.

Every builder here returns a :class:`~ffa.jobs.daily.LeagueExtras` for one league (rule 5) and
is deterministic — except :func:`lineup_step`, which runs the Matchup Scout, the Lineup agent
(through ``validate/output.py``'s retry-and-fallback gate), and turns the approved lineup into
a digest item and a push line. Wording chosen from numbers is code's (rule 1); every item cites
where its facts came from (rule 4): a URL when there is one, otherwise a plain label (the
projection file you imported, the simulation).
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import Protocol

import numpy as np

from ffa.agents.auditor_agent import AGENT_NAME as AUDITOR_AGENT
from ffa.agents.auditor_agent import fallback_report, write_report
from ffa.agents.base import AgentClient, AgentError
from ffa.agents.bye_agent import AGENT_NAME as PLANNER_AGENT
from ffa.agents.bye_agent import ByeIssue, Stage, fallback_plans, plan_fixes, summarize
from ffa.agents.evidence import Evidence, players_concerned
from ffa.agents.lineup_agent import AGENT_NAME as LINEUP_AGENT
from ffa.agents.lineup_agent import recommend_lineup
from ffa.agents.skeptic import Confidence, SkepticFinding, adjust_confidence
from ffa.agents.trade_agent import AGENT_NAME as TRADE_AGENT
from ffa.agents.trade_agent import fallback_picks, pick_trades
from ffa.agents.waiver_agent import AGENT_NAME as WAIVER_AGENT
from ffa.agents.waiver_agent import RankedOption, WaiverAdvice, advise_waivers, fallback_advice
from ffa.data.fantasycalc import ATTRIBUTION as TRADE_VALUE_CREDIT
from ffa.data.fantasycalc import SITE_URL as FANTASYCALC_URL
from ffa.data.fantasycalc import TradeValue, ValueFormat, value_format
from ffa.data.news import SourceError
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import ProjectedStatLine
from ffa.data.schedule import CITATION_URL as SCHEDULE_URL
from ffa.data.schedule import (
    EASTERN,
    Game,
    bye_teams,
    game_for_team,
    started_teams,
    week_games,
)
from ffa.data.weather import ATTRIBUTION, GameWeather
from ffa.email.content import DigestItem
from ffa.http import HttpError
from ffa.jobs.close_calls import CloseCallResult, ForecasterConfig, run_close_calls
from ffa.jobs.daily import LeagueContext, LeagueExtras
from ffa.jobs.dedupe import lineup_push_key
from ffa.jobs.negotiation import NegotiationConfig, simulate_acceptance
from ffa.jobs.skeptic_step import Flag, SkepticConfig, flag, lineup_review, waiver_review
from ffa.jobs.skeptic_step import record as record_skeptic
from ffa.preferences import RISK_SHIFT, Preferences
from ffa.sim.audit import AuditContext, audit
from ffa.sim.byes import (
    LAST_WEEK,
    ByeGrid,
    WeekRow,
    build_grid,
    cell,
    fix_options,
    needed_positions,
    team_weeks,
    week_win_probabilities,
)
from ffa.sim.negotiation import persona
from ffa.sim.scout import (
    Bucket,
    ScoutConfig,
    ScoutError,
    ScoutReport,
    projected_points,
    residuals_by_player,
    scout_matchup,
    unavailable_players,
    with_risk_shift,
)
from ffa.sim.standings import standings
from ffa.sim.trades import generate_proposals, resolve_untouchables, team_profiles
from ffa.sim.waivers import (
    STREAM_POSITIONS,
    ClaimOption,
    UsageChange,
    WaiverState,
    WeekModel,
    bid_tiers,
    build_options,
    fantasy_points,
    free_agents,
    injury_openings,
    merge_reasons,
    ros_leaders,
    season_model,
    trending_adds,
    usage_risers,
    waiver_state,
    week_model,
)
from ffa.sleeper.models import LeagueUser, Matchup, Player, TrendingPlayer
from ffa.sleeper.roster_view import EMPTY_SLOTS
from ffa.store.state import StateStore
from ffa.validate.output import (
    ApprovedLineup,
    FallbackInvalid,
    RosterFacts,
    approve_lineup,
    validate_claim,
    validate_trade,
)

log = logging.getLogger(__name__)

SLEEPER_API = "https://api.sleeper.app/v1"
SIMULATION_SOURCE = "simulation: ffa Matchup Scout (sim/scout.py)"

_POSTURE = {
    "floor": "floor-heavy (you're favored: protect the win)",
    "ceiling": "ceiling-heavy (you're the underdog: chase upside)",
    "ev": "maximize expected points (a close matchup)",
}


def _name(players: Mapping[str, Player], pid: str) -> str:
    player = players.get(pid)
    return player.display_name if player else pid


def _starters(ctx: LeagueContext) -> list[str]:
    return [p for p in ctx.roster.starters if p not in EMPTY_SLOTS]


# -- Wednesday-Friday: lock reminder --------------------------------------------------------------


def lock_list(ctx: LeagueContext, games: Sequence[Game], week: int, now: datetime) -> LeagueExtras:
    """Your starters (and bench) in games that kick off before Sunday and haven't yet: they lock
    at their own kickoff, not with the Sunday games."""
    this_week = week_games(games, week)
    sundays = [g.kickoff for g in this_week if g.kickoff.astimezone(EASTERN).weekday() == 6]
    first_sunday = min(sundays) if sundays else None
    early = [
        g
        for g in this_week
        if not g.has_started(now) and (first_sunday is None or g.kickoff < first_sunday)
    ]
    starters = set(_starters(ctx))
    items = []
    for game in early:
        mine = [p for p in ctx.roster.players if _team(ctx.players, p) in game.teams]
        if not mine:
            continue
        starting = [_name(ctx.players, p) for p in mine if p in starters]
        benched = [_name(ctx.players, p) for p in mine if p not in starters]
        detail = (
            f"Starting: {', '.join(starting) or 'none'}. Bench: {', '.join(benched) or 'none'}."
        )
        items.append(
            DigestItem(
                headline=f"Locks at kickoff: {game.label}",
                detail=f"{detail} Set these before the game starts; they can't move after.",
                sources=(SCHEDULE_URL,),
            )
        )
    return LeagueExtras(watch=tuple(items))


def _team(players: Mapping[str, Player], pid: str) -> str | None:
    player = players.get(pid)
    return player.team if player else None


# -- Tuesday: waiver prep -----------------------------------------------------------------------

MAX_CLAIMS_SHOWN = 5


@dataclass(frozen=True)
class WaiverInputs:
    """What the waiver step needs beyond one league's context, gathered once per run."""

    week: int  # the week waivers are for (the next games)
    games: Sequence[Game]
    weekly: Sequence[ProjectedStatLine]
    weekly_files: tuple[str, ...]
    ros: Sequence[ProjectedStatLine]
    ros_files: tuple[str, ...]
    trending: Sequence[TrendingPlayer]
    usage: Mapping[str, UsageChange] | None  # None: nflverse usage couldn't be loaded
    matchups: Callable[[str], list[Matchup]]
    buckets: Callable[[str], Sequence[Bucket]]
    run_time: Callable[[str], str | None]  # league id -> WAIVER_RUN_TIME
    agent_client: AgentClient
    model: str
    store: StateStore
    now: datetime
    n: int = 10_000
    skeptic: SkepticConfig | None = None  # None: SKEPTIC_ENABLED is off
    preferences: Preferences = field(default_factory=Preferences)


def waiver_step(ctx: LeagueContext, inputs: WaiverInputs) -> LeagueExtras:
    """Waiver claims (with FAAB bids) and QB/DEF/K streams for this league, valued by the
    simulation and ranked by the Waiver agent (or by code if it can't run)."""
    league, roster, players = ctx.league, ctx.roster, ctx.players
    state = waiver_state(league, roster, inputs.run_time(ctx.league_id))
    tiers = bid_tiers(state, risk=inputs.preferences.for_league(ctx.league_id).risk_tolerance)
    notes = [state.describe()]
    if not inputs.ros and not inputs.weekly:
        notes.append(
            "No projections imported (weekly or rest-of-season), so waiver options weren't valued."
        )
        return LeagueExtras(notes=tuple(notes), degraded_flags=("projections_missing",))

    scoring = league.scoring_settings
    ros_points = fantasy_points(inputs.ros, scoring, players)
    weekly_points = fantasy_points(inputs.weekly, scoring, players)
    free = free_agents(players, ctx.rosters)
    ros_label = "rest-of-season projections: " + ", ".join(inputs.ros_files or ("none",))
    week_label = "projections: " + ", ".join(inputs.weekly_files or ("none",))
    reasons = [
        ros_leaders(free, ros_points, players, source=ros_label),
        trending_adds(free, inputs.trending),
        injury_openings(free, players),
    ]
    if inputs.usage is not None:
        reasons.append(usage_risers(free, inputs.usage))
    else:
        notes.append("Usage changes weren't checked (nflverse stats unavailable).")
    pool = merge_reasons(*reasons)

    parked = {*roster.reserve, *roster.taxi}
    active = [p for p in roster.players if p not in parked]
    slots = league.starter_slots
    season = (
        season_model(ros_points, players, inputs.games, from_week=inputs.week, slots=slots)
        if ros_points
        else None
    )
    if season is None:
        notes.append("No rest-of-season projections: options are valued on this week only.")
    streamers = [
        p for p in free if players[p].position in STREAM_POSITIONS and weekly_points.get(p, 0) > 0
    ]
    week = None
    if weekly_points:
        week, note = _week_model(ctx, inputs, weekly_points, [*active, *pool, *streamers])
        if note:
            notes.append(note)
    else:
        notes.append(f"No week {inputs.week} projections: win probability and streams skipped.")

    open_spots = sum(1 for s in league.roster_positions if s not in ("IR", "TAXI")) - len(active)
    try:
        options = build_options(
            pool,
            active,
            players=players,
            season=season,
            week=week,
            open_spots=open_spots,
            droppable=active,
            streamers=streamers,
            week_source=week_label,
        )
    except ValueError as exc:  # a roster slot the optimizer doesn't know (IDP, say)
        notes.append(f"Waiver options couldn't be valued: {exc}")
        return LeagueExtras(notes=tuple(notes), degraded_flags=("waivers_unavailable",))

    facts = RosterFacts.from_sleeper(league, roster, ctx.rosters, players)
    valid = []
    for option in options:
        violations = validate_claim(option.add, option.drop, facts)
        if violations:
            inputs.store.log_rejection(
                league_id=ctx.league_id,
                run_id=ctx.run_id,
                agent=WAIVER_AGENT,
                attempt=1,
                payload=_option_payload(option),
                violations=[asdict(v) for v in violations],
            )
        else:
            valid.append(option)
    options = [replace(o, option_id=i) for i, o in enumerate(valid)]
    if not options:
        notes.append("No free agent would add projected points to your lineup right now.")
        return LeagueExtras(notes=tuple(notes))

    candidates = {o.add for o in options} | {o.drop for o in options if o.drop}
    evidence = [
        Evidence(
            kind="news",
            text=item.headline,
            source=item.source,
            url=item.url,
            player_id=item.player_id,
            published_at=item.published_at,
        )
        for item in ctx.news_items
        if item.player_id in candidates
    ]
    try:
        advice = advise_waivers(
            inputs.agent_client, inputs.model, options, state, tiers, players, evidence
        )
    except AgentError as exc:
        log.warning("%s: waiver agent failed: %s", ctx.league_id, exc)
        advice = fallback_advice(options, tiers, f"The waiver agent failed: {exc}")
        notes.append("The waiver agent couldn't run today: claims are ranked by projection only.")

    inputs.store.save_recommendation(
        league_id=ctx.league_id,
        run_id=ctx.run_id,
        agent=WAIVER_AGENT,
        payload=[
            {**_option_payload(r.option), "rank": r.rank, "tier": r.tier.label, "why": r.rationale}
            for r in advice.ranked
        ],
        sources=sorted({s for r in advice.ranked for s in r.sources}),
    )
    flags: dict[int, Flag] = {}
    if inputs.skeptic is not None:
        advice, flags = _skeptic_waivers(ctx, inputs.skeptic, advice, state, notes)
    return _waiver_items(advice, players, notes, flags)


def _shown(advice: WaiverAdvice) -> list[RankedOption]:
    """The options the digest shows: every stream, and the top claims; never a pass."""
    shown, claims = [], 0
    for ranked in advice.ranked:
        if ranked.tier.name == "pass":
            continue
        if ranked.option.kind == "claim":
            if claims >= MAX_CLAIMS_SHOWN:
                continue
            claims += 1
        shown.append(ranked)
    return shown


def _skeptic_waivers(
    ctx: LeagueContext,
    config: SkepticConfig,
    advice: WaiverAdvice,
    state: WaiverState,
    notes: list[str],
) -> tuple[WaiverAdvice, dict[int, Flag]]:
    """Review what the digest will show; lower the confidence of what the Skeptic flags."""
    findings, subjects, failed = waiver_review(ctx, config, _shown(advice), state)
    notes.extend(failed)
    ranked, flags = [], {}
    for r in advice.ranked:
        oid = r.option.option_id
        finding = findings.get(oid)
        if finding is None:
            ranked.append(r)
            continue
        after = adjust_confidence(r.confidence, finding)
        record_skeptic(config, ctx, subjects[oid], finding, r.confidence, after)
        if flagged := flag(finding, r.confidence, after):
            flags[oid] = flagged
        ranked.append(replace(r, confidence=after))
    return replace(advice, ranked=ranked), flags


class _WeekSource(Protocol):
    """What :func:`_week_model` reads from a step's inputs (waivers, trades)."""

    @property
    def week(self) -> int: ...
    @property
    def games(self) -> Sequence[Game]: ...
    @property
    def matchups(self) -> Callable[[str], list[Matchup]]: ...
    @property
    def buckets(self) -> Callable[[str], Sequence[Bucket]]: ...
    @property
    def n(self) -> int: ...


def _week_model(
    ctx: LeagueContext,
    inputs: _WeekSource,
    points: Mapping[str, float],
    pool: Sequence[str],
) -> tuple[WeekModel | None, str | None]:
    """This week's model against the Scout's predicted opponent, or why there isn't one."""
    players = ctx.players
    byes = bye_teams(inputs.games, inputs.week)
    rostered = [p for r in ctx.rosters for p in r.players]
    unavailable = unavailable_players(players, ctx.rosters) | {
        p for p in {*rostered, *pool} if _team(players, p) in byes
    }
    residuals = residuals_by_player(points, players, inputs.buckets(ctx.league_id))
    try:
        report = scout_matchup(
            league=ctx.league,
            week=inputs.week,
            matchups=inputs.matchups(ctx.league_id),
            my_roster_id=ctx.roster.roster_id,
            players=players,
            points=points,
            residuals=residuals,
            unavailable=unavailable,
            config=ScoutConfig(n_candidates=1),
            n=1_000,
        )
    except (ScoutError, HttpError) as exc:
        return None, f"This week's win probability wasn't computed: {exc}"
    opponent = [a.player_id for a in report.opponent_lineup if a.player_id is not None]
    model = week_model(
        pool,
        players=players,
        points=points,
        residuals=residuals,
        unavailable=unavailable,
        opponent=opponent,
        slots=ctx.league.starter_slots,
        n=inputs.n,
    )
    return model, None


def _option_payload(option: ClaimOption) -> dict[str, object]:
    return {
        "kind": option.kind,
        "add": option.add,
        "drop": option.drop,
        "season_gain": option.season_gain,
        "week_gain": option.week_gain,
        "win_before": option.win_before,
        "win_after": option.win_after,
        "reasons": [r.detail for r in option.reasons],
    }


def _waiver_items(
    advice: WaiverAdvice,
    players: Mapping[str, Player],
    notes: list[str],
    flags: Mapping[int, Flag] | None = None,
) -> LeagueExtras:
    claims: list[DigestItem] = []
    streams: list[DigestItem] = []
    passed = 0
    for ranked in advice.ranked:
        option = ranked.option
        if ranked.tier.name == "pass":
            passed += 1
            continue
        add = players.get(option.add)
        position, team = (add.position or "?", add.team or "?") if add else ("?", "?")
        who = f"{_name(players, option.add)} ({position}, {team})"
        drop = f", drop {_name(players, option.drop)}" if option.drop else ""
        numbers = []
        if option.season_gain is not None:
            numbers.append(f"{option.season_gain:+.1f} projected lineup points rest of season")
        if option.week_gain is not None:
            numbers.append(f"{option.week_gain:+.1f} this week")
        if option.win_before is not None and option.win_after is not None:
            numbers.append(f"win probability {option.win_before:.0%} → {option.win_after:.0%}")
        detail = ranked.rationale + (f" ({'; '.join(numbers)}.)" if numbers else "")
        sources: tuple[str, ...] = (*ranked.sources, SIMULATION_SOURCE)
        flagged = (flags or {}).get(option.option_id)
        caveat = flagged.caveat if flagged else None
        if flagged:
            sources = tuple(dict.fromkeys((*sources, *flagged.sources)))
        if option.kind == "stream":
            streams.append(
                DigestItem(
                    headline=f"Stream {position}: {who}{drop} — {ranked.tier.label}",
                    detail=detail,
                    sources=sources,
                    caveat=caveat,
                )
            )
        elif len(claims) < MAX_CLAIMS_SHOWN:
            claims.append(
                DigestItem(
                    headline=f"#{len(claims) + 1} Claim {who}{drop} — {ranked.tier.label}",
                    detail=detail,
                    sources=sources,
                    caveat=caveat,
                )
            )
    if passed:
        notes.append(f"{passed} other option(s) reviewed and passed on.")
    if advice.note:
        notes.append(advice.note)
    return LeagueExtras(action_needed=tuple(claims), watch=tuple(streams), notes=tuple(notes))


# -- Tuesday: byes and injuries, weeks ahead ------------------------------------------------------

BYE_CHANNEL = "bye"
HEADS_UP_AHEAD = (2, 3)  # three weeks out (or two, when a problem first appears late)
REMINDER_AHEAD = 1  # the week before
SLEEPER_PLAYERS = f"{SLEEPER_API}/players/nfl"


@dataclass(frozen=True)
class ByeInputs:
    """What the bye step needs beyond one league's context, gathered once per run."""

    week: int  # the coming week
    games: Sequence[Game]
    ros: Sequence[ProjectedStatLine]
    ros_files: tuple[str, ...]
    matchups: Callable[[str, int], list[Matchup]]  # (league id, week) -> that week's matchups
    buckets: Callable[[str], Sequence[Bucket]]
    agent_client: AgentClient
    model: str
    store: StateStore
    n: int = 4_000


def bye_step(ctx: LeagueContext, inputs: ByeInputs, pending: list[tuple[str, str]]) -> LeagueExtras:
    """Heads-ups (three weeks out) and reminders (the week before) for weeks the bye grid says
    will hurt. Silent when nothing is due (rule 3). Keys go in ``pending``: the caller marks
    them sent once the email carrying them is actually sent."""
    league, players, roster = ctx.league, ctx.players, ctx.roster
    week, slots = inputs.week, league.starter_slots
    rates = None
    if inputs.ros:
        ros_points = fantasy_points(inputs.ros, league.scoring_settings, players)
        rates = dict(
            season_model(ros_points, players, inputs.games, from_week=week, slots=slots).rate
        )
    try:
        grid = build_grid(
            roster.players, players, inputs.games, slots, current_week=week, rates=rates
        )
    except ValueError as exc:  # a slot the optimizer doesn't know (IDP, say)
        return LeagueExtras(notes=(f"The bye grid couldn't be built: {exc}",))

    due: list[tuple[WeekRow, Stage, str]] = []
    for row in grid.rows:
        ahead = row.week - week
        stage: Stage | None = (
            "reminder"
            if ahead == REMINDER_AHEAD
            else "heads_up"
            if ahead in HEADS_UP_AHEAD
            else None
        )
        if stage is None or not row.is_problem():
            continue
        key = f"bye:{row.week}:{stage}"
        if not inputs.store.already_sent(ctx.league_id, key, BYE_CHANNEL):
            due.append((row, stage, key))
    if not due:
        return LeagueExtras()

    notes: list[str] = []
    if rates is None:
        notes.append("No rest-of-season projections: bye weeks are flagged, not scored.")
    plays = team_weeks(inputs.games, [row.week for row, _, _ in due])
    free = sorted(free_agents(players, ctx.rosters))
    deadline_week = league.settings.trade_deadline
    if deadline_week is not None and deadline_week > LAST_WEEK:
        deadline_week = None  # a deadline week past the season (Sleeper's 99) means none
    issues = []
    for i, (row, stage, _key) in enumerate(due):
        if rates is not None:
            row = _with_win_probabilities(ctx, inputs, row, grid, rates, plays)
        needed = tuple(needed_positions(row, grid.positions))
        options = fix_options(
            row,
            current_week=week,
            trade_deadline_week=deadline_week,
            needed=needed,
            free_agents=free,
            players=players,
            rates=rates or {},
            plays=plays,
        )
        issues.append(ByeIssue(i, row, stage, needed, tuple(options)))

    try:
        plans = plan_fixes(inputs.agent_client, inputs.model, issues, players)
    except AgentError as exc:
        log.warning("%s: roster planner failed: %s", ctx.league_id, exc)
        plans = fallback_plans(issues, players)
        notes.append("The roster planner couldn't run today: fixes are picked by a fixed order.")

    inputs.store.save_recommendation(
        league_id=ctx.league_id,
        run_id=ctx.run_id,
        agent=PLANNER_AGENT,
        payload=[
            {
                "week": p.issue.row.week,
                "stage": p.issue.stage,
                "choice": p.choice.kind,
                "alternative": p.alternative.kind if p.alternative else None,
                "message": p.message,
                "points_lost": p.issue.row.points_lost,
            }
            for p in plans
        ],
        sources=[SCHEDULE_URL, SLEEPER_PLAYERS],
    )
    pending.extend((ctx.league_id, key) for _row, _stage, key in due)

    sources = (
        SCHEDULE_URL,
        SLEEPER_PLAYERS,
        *(f"rest-of-season projections: {f}" for f in inputs.ros_files),
    )
    heads_up: list[DigestItem] = []
    reminders: list[DigestItem] = []
    for plan in plans:
        row = plan.issue.row
        facts = []
        if row.actual_points is not None and row.full_points is not None:
            facts.append(
                f"Projected {row.actual_points:.1f} lineup points vs {row.full_points:.1f} at full "
                "strength"
            )
        if row.win_actual is not None and row.win_full is not None:
            facts.append(f"win probability {row.win_full:.0%} → {row.win_actual:.0%}")
        if row.injured_byes:
            facts.append(f"bye lands on already-injured {_names(players, row.injured_byes)}")
        also = f" Or: {plan.alternative.detail}." if plan.alternative else ""
        detail = plan.message + also + (f" ({'; '.join(facts)}.)" if facts else "")
        summary = summarize(row, plan.issue.needed, players)
        item = DigestItem(
            headline=("Next week: " if plan.issue.stage == "reminder" else "Heads-up: ") + summary,
            detail=detail,
            sources=(*sources, SIMULATION_SOURCE) if rates is not None else sources,
        )
        (reminders if plan.issue.stage == "reminder" else heads_up).append(item)
    return LeagueExtras(action_needed=tuple(reminders), watch=tuple(heads_up), notes=tuple(notes))


def _team_names(ctx: LeagueContext, users: Callable[[str], list[LeagueUser]]) -> dict[int, str]:
    """Roster id -> the manager's team name (or display name), for naming trade partners."""
    try:
        by_id = {u.user_id: u for u in users(ctx.league_id)}
    except HttpError:
        by_id = {}
    names = {}
    for r in ctx.rosters:
        user = by_id.get(r.owner_id or "")
        names[r.roster_id] = (user.team_name or user.display_name if user else None) or (
            f"Team {r.roster_id}"
        )
    return names


def _names(players: Mapping[str, Player], ids: Sequence[str]) -> str:
    return ", ".join(_name(players, p) for p in ids)


def _with_win_probabilities(
    ctx: LeagueContext,
    inputs: ByeInputs,
    row: WeekRow,
    grid: ByeGrid,
    rates: Mapping[str, float],
    plays: Mapping[str, frozenset[int]],
) -> WeekRow:
    """The week's win probability at full strength and as it will be, against that week's
    Sleeper opponent (their best available lineup), or the row unchanged if there's none."""
    try:
        matchups = inputs.matchups(ctx.league_id, row.week)
    except HttpError:
        return row
    mine = next((m for m in matchups if m.roster_id == ctx.roster.roster_id), None)
    theirs = next(
        (
            m
            for m in matchups
            if mine
            and m.matchup_id is not None
            and m.matchup_id == mine.matchup_id
            and m.roster_id != mine.roster_id
        ),
        None,
    )
    opponent = next((r for r in ctx.rosters if theirs and r.roster_id == theirs.roster_id), None)
    if opponent is None:
        return row
    players = ctx.players
    positions = {
        **{p: (players[p].position or "?") for p in opponent.players if p in players},
        **grid.positions,
    }
    residuals = residuals_by_player(rates, players, inputs.buckets(ctx.league_id))
    win_full, win_actual = week_win_probabilities(
        row,
        roster=ctx.roster.players,
        opponent=opponent.players,
        opponent_cells={
            p: cell(players.get(p), row.week, grid.current_week, plays) for p in opponent.players
        },
        positions=positions,
        rates=rates,
        residuals=residuals,
        slots=ctx.league.starter_slots,
        n=inputs.n,
    )
    return replace(row, win_full=win_full, win_actual=win_actual)


# -- Wednesday: the weekly roster audit ------------------------------------------------------------

AUDIT_ITEMS_SHOWN = 6


@dataclass(frozen=True)
class AuditInputs:
    """What the audit step needs beyond one league's context, gathered once per run."""

    week: int
    games: Sequence[Game]
    ros: Sequence[ProjectedStatLine]
    ros_files: tuple[str, ...]
    actuals: Sequence[WeeklyActual]  # this season, from nflverse
    previous: Sequence[WeeklyActual]  # last season
    usage: Mapping[str, UsageChange] | None
    users: Callable[[str], list[LeagueUser]]
    agent_client: AgentClient
    model: str
    store: StateStore
    notes: tuple[str, ...] = ()  # what couldn't be loaded, for every league


def audit_step(ctx: LeagueContext, inputs: AuditInputs) -> LeagueExtras:
    """The weekly weakness report: code's findings (bye weeks folded in), prioritized and fixed
    by the Roster Auditor, top :data:`AUDIT_ITEMS_SHOWN` in the email."""
    notes = list(inputs.notes)
    if not inputs.ros:
        notes.append("No rest-of-season projections imported, so the roster audit didn't run.")
        return LeagueExtras(notes=tuple(notes), degraded_flags=("projections_missing",))
    league, players, roster = ctx.league, ctx.players, ctx.roster
    slots, week = league.starter_slots, inputs.week
    ros_points = fantasy_points(inputs.ros, league.scoring_settings, players)
    season = season_model(ros_points, players, inputs.games, from_week=week, slots=slots)
    parked = {*roster.reserve, *roster.taxi}
    active = [p for p in roster.players if p not in parked]
    names = _team_names(ctx, inputs.users)
    audit_ctx = AuditContext(
        roster=active,
        rosters=ctx.rosters,
        my_roster_id=roster.roster_id,
        players=players,
        slots=slots,
        season=season,
        free_agents=free_agents(players, ctx.rosters),
        team_names=names,
        tendencies={t.roster_id: t.metrics for t in inputs.store.latest_tendencies(ctx.league_id)},
        ros_source="rest-of-season projections: " + ", ".join(inputs.ros_files),
    )
    try:
        grid = build_grid(
            active, players, inputs.games, slots, current_week=week, rates=season.rate
        )
        findings = audit(
            audit_ctx,
            actuals=inputs.actuals,
            previous=inputs.previous,
            usage=inputs.usage or {},
            games=inputs.games,
            current_week=week,
            scoring=league.scoring_settings,
            grid=grid,
        )
    except ValueError as exc:  # a roster slot the optimizer doesn't know (IDP, say)
        notes.append(f"The roster audit couldn't run: {exc}")
        return LeagueExtras(notes=tuple(notes), degraded_flags=("audit_unavailable",))
    if not findings:
        notes.append("Roster audit: no weaknesses found this week.")
        return LeagueExtras(notes=tuple(notes))

    try:
        report = write_report(inputs.agent_client, inputs.model, findings)
    except AgentError as exc:
        log.warning("%s: roster auditor failed: %s", ctx.league_id, exc)
        report = fallback_report(findings)
        notes.append("The roster auditor couldn't run today: findings are ranked by impact only.")

    inputs.store.save_recommendation(
        league_id=ctx.league_id,
        run_id=ctx.run_id,
        agent=AUDITOR_AGENT,
        payload=[
            {
                "rank": item.rank,
                "kind": item.finding.kind,
                "headline": item.finding.headline,
                "facts": list(item.finding.facts),
                "fix": item.fix.kind if item.fix else None,
                "fix_detail": item.fix.detail if item.fix else None,
                "note": item.note,
            }
            for item in report.items
        ],
        sources=sorted({s for item in report.items for s in item.finding.sources}),
    )
    shown = report.items[:AUDIT_ITEMS_SHOWN]
    items = tuple(
        DigestItem(
            headline=f"Audit #{item.rank}: {item.finding.headline}",
            detail=item.note
            + (f" Move: {item.fix.detail}." if item.fix else " No move for now.")
            + f" ({'; '.join(item.finding.facts)}.)",
            sources=(*item.finding.sources, SIMULATION_SOURCE),
        )
        for item in shown
    )
    if len(report.items) > len(shown):
        notes.append(
            f"Roster audit: {len(report.items) - len(shown)} lower-priority finding(s) not shown."
        )
    return LeagueExtras(watch=items, notes=tuple(notes))


# -- Thursday: trade ideas ------------------------------------------------------------------------


ANALYST_POOL = 10  # proposals the Trade Analyst chooses among
TRADE_SIM_POOL = 40  # ...and the deeper pool a simulated manager's counters come from
TRADE_SIM_SOURCE = "simulation: trade negotiation (AI stand-ins; prototype)"


@dataclass(frozen=True)
class TradeInputs:
    """What the trade step needs beyond one league's context, gathered once per run."""

    week: int
    games: Sequence[Game]
    ros: Sequence[ProjectedStatLine]
    ros_files: tuple[str, ...]
    weekly: Sequence[ProjectedStatLine]
    fantasycalc: Callable[[ValueFormat], Mapping[str, TradeValue]]
    users: Callable[[str], list[LeagueUser]]
    matchups: Callable[[str], list[Matchup]]
    buckets: Callable[[str], Sequence[Bucket]]
    untouchable: str  # UNTOUCHABLE_PLAYERS, as configured
    agent_client: AgentClient
    model: str
    store: StateStore
    n: int = 4_000
    negotiation: NegotiationConfig | None = None  # None: TRADE_SIM_ENABLED is off
    preferences: Preferences = field(default_factory=Preferences)


def trade_step(ctx: LeagueContext, inputs: TradeInputs) -> LeagueExtras:
    """Trade proposals from complementary partners, code-scored, picked and pitched by the
    Trade Analyst. Never offers an untouchable player; stops at the trade deadline."""
    league, players, roster = ctx.league, ctx.players, ctx.roster
    week, slots = inputs.week, league.starter_slots
    deadline = league.settings.trade_deadline
    if deadline is not None and deadline <= LAST_WEEK and week > deadline:
        return LeagueExtras(notes=(f"The trade deadline (week {deadline}) has passed.",))
    raw = inputs.preferences.for_league(ctx.league_id).untouchables_with(inputs.untouchable)
    untouchable, unresolved = resolve_untouchables(raw, players)
    notes: list[str] = []
    if unresolved:
        notes.append(
            "UNTOUCHABLE_PLAYERS entries matching no player (fix them so they're protected): "
            + ", ".join(unresolved)
        )
    if not inputs.ros:
        notes.append("No rest-of-season projections imported, so no trade ideas this week.")
        return LeagueExtras(notes=tuple(notes), degraded_flags=("projections_missing",))
    try:
        values = inputs.fantasycalc(value_format(league))
    except (HttpError, SourceError) as exc:
        notes.append(f"FantasyCalc trade values are unavailable: {exc}")
        return LeagueExtras(notes=tuple(notes), degraded_flags=("trade_values_unavailable",))

    ros_points = fantasy_points(inputs.ros, league.scoring_settings, players)
    season = season_model(ros_points, players, inputs.games, from_week=week, slots=slots)
    names = _team_names(ctx, inputs.users)
    tendencies = {t.roster_id: t.metrics for t in inputs.store.latest_tendencies(ctx.league_id)}
    try:
        profiles = team_profiles(ctx.rosters, season, slots, names, tendencies)
        me = profiles[roster.roster_id]
        week_model_ = None
        if inputs.weekly:
            weekly_points = fantasy_points(inputs.weekly, league.scoring_settings, players)
            pool = [p for prof in profiles.values() for p in prof.players]
            week_model_, note = _week_model(ctx, inputs, weekly_points, pool)
            if note:
                notes.append(note)
        # the simulator's counters come from a deeper pool than the Analyst's ten
        proposals = generate_proposals(
            me,
            profiles,
            season=season,
            values=values,
            untouchable=untouchable,
            week=week_model_,
            limit=TRADE_SIM_POOL if inputs.negotiation else ANALYST_POOL,
        )
    except ValueError as exc:  # a roster slot the optimizer doesn't know (IDP, say)
        notes.append(f"Trade ideas couldn't be built: {exc}")
        return LeagueExtras(notes=tuple(notes), degraded_flags=("trades_unavailable",))

    facts = RosterFacts.from_sleeper(league, roster, ctx.rosters, players)
    rosters = {r.roster_id: r for r in ctx.rosters}
    valid = []
    for proposal in proposals:
        violations = validate_trade(
            proposal.give, proposal.get, rosters[proposal.partner], facts, untouchable
        )
        if violations:
            inputs.store.log_rejection(
                league_id=ctx.league_id,
                run_id=ctx.run_id,
                agent=TRADE_AGENT,
                attempt=1,
                payload={
                    "give": list(proposal.give),
                    "get": list(proposal.get),
                    "partner": proposal.partner,
                },
                violations=[asdict(v) for v in violations],
            )
        else:
            valid.append(proposal)
    proposals = [replace(p, proposal_id=i) for i, p in enumerate(valid)]
    if not proposals:
        notes.append("No fair trade this week would add projected points to your lineup.")
        return LeagueExtras(notes=tuple(notes))

    offer_pool, proposals = proposals, proposals[:ANALYST_POOL]
    try:
        advice = pick_trades(inputs.agent_client, inputs.model, proposals, me, profiles, players)
    except AgentError as exc:
        log.warning("%s: trade analyst failed: %s", ctx.league_id, exc)
        advice = fallback_picks(proposals, players)
        notes.append("The trade analyst couldn't run today: ideas are ranked by projection only.")

    inputs.store.save_recommendation(
        league_id=ctx.league_id,
        run_id=ctx.run_id,
        agent=TRADE_AGENT,
        payload=[
            {
                "rank": pick.rank,
                "kind": pick.proposal.kind,
                "partner": pick.proposal.partner_name,
                "give": list(pick.proposal.give),
                "get": list(pick.proposal.get),
                "fairness": round(pick.proposal.fairness, 3),
                "my_gain": pick.proposal.my_gain,
                "partner_gain": pick.proposal.partner_gain,
                "rationale": pick.rationale,
                "message": pick.message,
            }
            for pick in advice.picks
        ],
        sources=[FANTASYCALC_URL],
    )
    odds: dict[int, str] = {}
    if inputs.negotiation is not None:
        by_roster = {st.roster_id: st for st in standings(ctx.rosters, names)}
        worth = {pid: v.value for pid, v in values.items()}
        personas = {
            prof.roster_id: persona(
                prof, by_roster.get(prof.roster_id), len(ctx.rosters), players, worth
            )
            for prof in profiles.values()
            if prof.roster_id != roster.roster_id
        }
        tallies = simulate_acceptance(
            inputs.negotiation,
            [pick.proposal for pick in advice.picks],
            offer_pool,
            personas,
            players,
            ctx.team_name,
            league_id=ctx.league_id,
            run_id=ctx.run_id,
        )
        by_id = {p.proposal_id: p for p in offer_pool}
        odds = {pid: t.phrase(by_id, players) for pid, t in tallies.items()}
    ros_label = "rest-of-season projections: " + ", ".join(inputs.ros_files)
    items = []
    for pick in advice.picks:
        p = pick.proposal
        sim = odds.get(p.proposal_id)
        numbers = [
            f"{TRADE_VALUE_CREDIT}: you send {p.give_value}, you get {p.get_value} "
            f"({p.fairness:.0%} even)",
            f"rest of season {p.my_gain:+.1f} projected lineup points for you, "
            f"{p.partner_gain:+.1f} for them",
        ]
        if p.win_before is not None and p.win_after is not None:
            numbers.append(f"win probability this week {p.win_before:.0%} → {p.win_after:.0%}")
        items.append(
            DigestItem(
                headline=f"Trade idea #{pick.rank}: send {_names(players, p.give)} to "
                f"{p.partner_name} for {_names(players, p.get)}",
                detail=f"{pick.rationale} ({'; '.join(numbers)}.) "
                f"Message draft: \u201c{pick.message}\u201d" + (f" {sim}" if sim else ""),
                sources=(FANTASYCALC_URL, ros_label, SIMULATION_SOURCE)
                + ((TRADE_SIM_SOURCE,) if sim else ()),
            )
        )
    protected = sorted(untouchable & set(roster.players))
    if protected:
        notes.append(f"Protected from trade ideas: {_names(players, protected)}.")
    return LeagueExtras(watch=tuple(items), notes=tuple(notes))


# -- Monday: recap -------------------------------------------------------------------------------


def recap(
    ctx: LeagueContext,
    matchups: Sequence[Matchup],
    users: Sequence[LeagueUser],
    games: Sequence[Game],
    week: int,
    now: datetime,
) -> LeagueExtras:
    """The week's score so far, and who is still to play (Monday night)."""
    mine = next((m for m in matchups if m.roster_id == ctx.roster.roster_id), None)
    if mine is None or mine.matchup_id is None:
        return LeagueExtras(notes=(f"No week {week} matchup for your team (a bye week?)",))
    theirs = next(
        (m for m in matchups if m.matchup_id == mine.matchup_id and m.roster_id != mine.roster_id),
        None,
    )
    owner = {r.roster_id: r.owner_id for r in ctx.rosters}
    names = {u.user_id: (u.team_name or u.display_name or u.user_id) for u in users}
    opponent = names.get(owner.get(theirs.roster_id) or "", "your opponent") if theirs else "?"

    def left(m: Matchup) -> int:
        return sum(
            1
            for p in m.starters
            if p not in EMPTY_SLOTS
            and (g := game_for_team(games, _team(ctx.players, p), week)) is not None
            and not g.has_started(now)
        )

    their_points = theirs.points if theirs else 0.0
    status = (
        "Final."
        if all(g.is_over(now) for g in week_games(games, week))
        else f"Still to play: {left(mine)} of your starters, "
        f"{left(theirs) if theirs else 0} of theirs."
    )
    scored = sorted(
        zip(mine.starters, mine.starters_points, strict=False), key=lambda x: x[1], reverse=True
    )
    best = (
        f" Top scorer: {_name(ctx.players, scored[0][0])} ({scored[0][1]:.2f})." if scored else ""
    )
    item = DigestItem(
        headline=f"Week {week}: {mine.points:.2f} to {their_points:.2f} vs {opponent}",
        detail=f"{status}{best}",
        sources=(f"{SLEEPER_API}/league/{ctx.league_id}/matchups/{week}",),
    )
    return LeagueExtras(fyi=(item,))


# -- Sunday pre-kickoff: weather ------------------------------------------------------------------


def weather_items(ctx: LeagueContext, forecasts: Sequence[GameWeather]) -> LeagueExtras:
    """A watch item for each notable forecast in a game one of your players is in."""
    items = []
    lines = []
    starters = set(_starters(ctx))
    for forecast in forecasts:
        reasons = forecast.notable()
        if not reasons:
            continue
        mine = [p for p in ctx.roster.players if _team(ctx.players, p) in forecast.game.teams]
        if not mine:
            continue
        items.append(
            DigestItem(
                headline=f"Weather: {'; '.join(reasons)} ({forecast.game.label})",
                detail=f"{forecast.summary()} Your players: "
                f"{', '.join(_name(ctx.players, p) for p in mine)}. {ATTRIBUTION}",
                sources=(forecast.url,),
            )
        )
        if starters & set(mine):
            lines.append(f"weather — {forecast.game.label}: {'; '.join(reasons)}")
    return LeagueExtras(watch=tuple(items), push_lines=tuple(lines))


# -- lineup (lock reminder, pre-kickoff) -----------------------------------------------------


@dataclass(frozen=True)
class LineupInputs:
    """What the lineup step needs beyond one league's context, gathered once per run."""

    week: int
    games: Sequence[Game]
    projections: Sequence[ProjectedStatLine]
    projection_files: tuple[str, ...]
    matchups: Callable[[str], list[Matchup]]  # league id -> this week's matchups
    buckets: Callable[[str], Sequence[Bucket]]  # league id -> stored spread estimates
    weather: Sequence[Evidence]
    agent_client: AgentClient
    model: str
    store: StateStore
    config: ScoutConfig
    now: datetime
    n: int = 10_000
    skeptic: SkepticConfig | None = None  # None: SKEPTIC_ENABLED is off
    forecasters: ForecasterConfig | None = None  # None: FORECASTERS_ENABLED is off
    actuals: Sequence[WeeklyActual] = ()  # this season's nflverse stats, for the forecasters
    seed: int | None = None  # fixes the Scout's draws (the backtest scores lineups on one set)
    preferences: Preferences = field(default_factory=Preferences)


@dataclass(frozen=True)
class ScoutedWeek:
    """The Scout's view of one league's week, and the facts the validator checks against."""

    report: ScoutReport
    points: Mapping[str, float]
    facts: RosterFacts
    notes: tuple[str, ...]


def scout_week(ctx: LeagueContext, inputs: LineupInputs) -> ScoutedWeek:
    """Score projections, work out byes/locks/unavailability, and scout the matchup (all code).
    Raises ``ScoutError`` (or ``HttpError`` fetching matchups)."""
    week = inputs.week
    league, players, roster = ctx.league, ctx.players, ctx.roster
    points = projected_points(inputs.projections, league.scoring_settings, players)
    buckets = inputs.buckets(ctx.league_id)
    residuals = residuals_by_player(points, players, buckets)
    notes: list[str] = []
    if not buckets:
        notes.append(
            "No spread estimates stored for this league (run `ffa compute-variance`): win "
            "probabilities treat every projection as exact."
        )
    risk = inputs.preferences.for_league(ctx.league_id).risk_tolerance
    config = with_risk_shift(inputs.config, RISK_SHIFT[risk])
    if risk != "balanced":
        notes.append(
            f"Risk tolerance: {risk} (your preferences): floor lineups above a "
            f"{config.favorite_threshold:.0%} win probability, ceiling below "
            f"{config.underdog_threshold:.0%}."
        )
    byes = bye_teams(inputs.games, week)
    started = started_teams(inputs.games, week, inputs.now)
    rostered = [p for r in ctx.rosters for p in r.players]
    unavailable = unavailable_players(players, ctx.rosters) | {
        p for p in rostered if _team(players, p) in byes
    }
    locked = {p for p in roster.players if _team(players, p) in started}
    evidence = [Evidence.from_news(c) for c in ctx.classified if c.action != "ignore"]
    evidence += inputs.weather
    teams = {p: _team(players, p) for p in roster.players}
    report = scout_matchup(
        league=league,
        week=week,
        matchups=inputs.matchups(ctx.league_id),
        my_roster_id=roster.roster_id,
        players=players,
        points=points,
        residuals=residuals,
        unavailable=unavailable,
        cover=players_concerned(evidence, roster.players, teams),
        locked=locked,
        config=config,
        n=inputs.n,
        rng=np.random.default_rng(inputs.seed) if inputs.seed is not None else None,
    )
    facts = RosterFacts.from_sleeper(
        league, roster, ctx.rosters, players, bye_teams=byes, locked=locked
    )
    return ScoutedWeek(report, points, facts, tuple(notes))


@dataclass(frozen=True)
class LineupDecision:
    """Everything the lineup pipeline decided for one league's week: the Scout's report, the
    approved lineup, the Skeptic's finding, and the close-call forecasts."""

    scouted: ScoutedWeek
    approved: ApprovedLineup
    skeptic: SkepticFinding | None
    skeptic_flag: Flag | None
    close_calls: tuple[CloseCallResult, ...]
    notes: tuple[str, ...]


def decide_lineup(ctx: LeagueContext, inputs: LineupInputs) -> LineupDecision:
    """The whole lineup pipeline — Scout, Lineup agent, validator, Skeptic, forecasters — as
    data, shared by :func:`lineup_step` and the backtest (``backtest/replay.py``). Raises
    ``ScoutError``, ``HttpError``, or ``FallbackInvalid``."""
    scouted = scout_week(ctx, inputs)
    report, points = scouted.report, scouted.points
    approved = approve_lineup(
        scouted.facts,
        week=inputs.week,
        points=points,
        recommend=lambda feedback: recommend_lineup(
            inputs.agent_client,
            inputs.model,
            report,
            ctx.league,
            ctx.players,
            news=ctx.classified,
            weather=inputs.weather,
            feedback=feedback,
        ),
        store=inputs.store,
        run_id=ctx.run_id,
    )
    if approved.recommendation is not None:
        inputs.store.save_recommendation(
            league_id=ctx.league_id,
            run_id=ctx.run_id,
            agent=LINEUP_AGENT,
            payload=approved.recommendation.model_dump(mode="json"),
            sources=[e.url for e in approved.recommendation.evidence],
        )
    notes = list(scouted.notes)
    finding, lineup_flag = None, None
    if inputs.skeptic is not None:
        approved, finding, lineup_flag = _skeptic_lineup(ctx, inputs, approved, points, notes)
    close_calls: list[CloseCallResult] = []
    if inputs.forecasters is not None and report.close_calls:
        close_calls = run_close_calls(
            ctx,
            inputs.forecasters,
            report,
            week=inputs.week,
            games=inputs.games,
            actuals=inputs.actuals,
            weather=inputs.weather,
        )
    return LineupDecision(scouted, approved, finding, lineup_flag, tuple(close_calls), tuple(notes))


def lineup_step(ctx: LeagueContext, inputs: LineupInputs) -> LeagueExtras:
    """Scout the matchup, let the Lineup agent choose, gate it, and say what to do."""
    if not inputs.projections:
        return LeagueExtras(
            notes=(
                f"No projections imported for week {inputs.week}, so the lineup wasn't checked.",
            ),
            degraded_flags=("projections_missing",),
        )
    try:
        decision = decide_lineup(ctx, inputs)
    except (ScoutError, HttpError, FallbackInvalid) as exc:
        log.warning("%s: lineup step failed: %s", ctx.league_id, exc)
        return LeagueExtras(
            notes=(f"The lineup couldn't be checked: {exc}",),
            degraded_flags=("lineup_unavailable",),
        )
    approved = decision.approved
    extras = lineup_items(
        ctx, approved, decision.scouted.report, inputs.projection_files, decision.skeptic_flag
    )
    return LeagueExtras(
        action_needed=extras.action_needed,
        fyi=(*extras.fyi, *(c.item for c in decision.close_calls)),
        notes=(*decision.notes, *extras.notes),
        push_lines=extras.push_lines,
        push_keys=extras.push_keys,
        urgent=extras.urgent,
        degraded_flags=("lineup_fallback",) if approved.source == "fallback" else (),
    )


def _skeptic_lineup(
    ctx: LeagueContext,
    inputs: LineupInputs,
    approved: ApprovedLineup,
    points: Mapping[str, float],
    notes: list[str],
) -> tuple[ApprovedLineup, SkepticFinding | None, Flag | None]:
    """Let the Skeptic try to break the approved lineup; lower its confidence if flagged. A
    fallback lineup has no agent confidence, so it's reviewed from medium."""
    assert inputs.skeptic is not None
    finding, subject, failed = lineup_review(
        ctx,
        inputs.skeptic,
        approved,
        points=points,
        games=inputs.games,
        week=inputs.week,
        weather=inputs.weather,
    )
    notes.extend(failed)
    if finding is None:
        return approved, None, None
    rec = approved.recommendation
    before: Confidence = rec.confidence if rec else "medium"
    after = adjust_confidence(before, finding)
    record_skeptic(inputs.skeptic, ctx, subject, finding, before, after)
    if rec is not None and after != before:
        approved = replace(approved, recommendation=rec.model_copy(update={"confidence": after}))
    return approved, finding, flag(finding, before, after)


def lineup_items(
    ctx: LeagueContext,
    approved: ApprovedLineup,
    report: ScoutReport,
    projection_files: Sequence[str],
    skeptic: Flag | None = None,
) -> LeagueExtras:
    """The approved lineup as a digest item and a push line: what to change, or that nothing
    needs to."""
    players = ctx.players
    current = set(_starters(ctx))
    recommended = {p for _, p in approved.lineup if p is not None}
    start = sorted(recommended - current, key=lambda p: _name(players, p))
    bench = sorted(current - recommended, key=lambda p: _name(players, p))
    rec = approved.recommendation

    sources: list[str] = [e.url for e in rec.evidence] if rec else []
    sources += [f"projections: {name}" for name in projection_files]
    posture = f"Posture: {_POSTURE[report.posture]}."
    notes = []
    caveat = skeptic.caveat if skeptic else None
    if skeptic:
        sources = list(dict.fromkeys((*sources, *skeptic.sources)))
    if approved.flagged:
        flagged = ", ".join(_name(players, p) for p in sorted(approved.flagged))
        notes.append(f"Kept in the lineup despite an Out/IR-type status (locked): {flagged}.")

    if rec is not None:
        sources.append(SIMULATION_SOURCE)
        odds = (
            f"Simulated win probability: {rec.current_win_probability:.0%} as set, "
            f"{rec.recommended_win_probability:.0%} recommended."
        )
        why = rec.rationale
        if rec.verdict == "deviates_from_optimizer":
            top = rec.optimizer_win_probability
            why += f" (Deviates from the projections' pick, which wins {top:.0%}.)"
    else:
        odds = ""
        why = approved.note or ""

    if not start and not bench:
        wp = f" (win {rec.recommended_win_probability:.0%})" if rec else ""
        item = DigestItem(
            headline="Lineup set: no changes",
            detail=" ".join(part for part in (why, odds, posture) if part),
            sources=tuple(sources),
            caveat=caveat,
        )
        return LeagueExtras(
            fyi=(item,),
            notes=tuple(notes),
            push_lines=(f"lineup set{wp}",),
            push_keys=(lineup_push_key(approved.week, (), ()),),
        )

    move = f"Start {', '.join(_name(players, p) for p in start) or '—'}; " + (
        f"bench {', '.join(_name(players, p) for p in bench) or '—'}"
    )
    item = DigestItem(
        headline=move,
        detail=" ".join(part for part in (why, odds, posture) if part),
        sources=tuple(sources),
        caveat=caveat,
    )
    wp = (
        f" (win {rec.current_win_probability:.0%} → {rec.recommended_win_probability:.0%})"
        if rec
        else " (fallback: best by projected points)"
    )
    return LeagueExtras(
        action_needed=(item,),
        notes=tuple(notes),
        push_lines=(f"{move}{wp}",),
        push_keys=(lineup_push_key(approved.week, start, bench),),
        urgent=True,
    )
