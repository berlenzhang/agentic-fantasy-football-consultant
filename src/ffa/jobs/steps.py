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
from dataclasses import dataclass
from datetime import datetime

from ffa.agents.base import AgentClient
from ffa.agents.evidence import Evidence, players_concerned
from ffa.agents.lineup_agent import AGENT_NAME as LINEUP_AGENT
from ffa.agents.lineup_agent import recommend_lineup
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
from ffa.jobs.daily import LeagueContext, LeagueExtras
from ffa.sim.scout import (
    Bucket,
    ScoutConfig,
    ScoutError,
    ScoutReport,
    projected_points,
    residuals_by_player,
    scout_matchup,
    unavailable_players,
)
from ffa.sleeper.models import LeagueUser, Matchup, Player, TrendingPlayer
from ffa.sleeper.roster_view import EMPTY_SLOTS
from ffa.store.state import StateStore
from ffa.validate.output import ApprovedLineup, FallbackInvalid, RosterFacts, approve_lineup

log = logging.getLogger(__name__)

SLEEPER_API = "https://api.sleeper.app/v1"
TRENDING_URL = f"{SLEEPER_API}/players/nfl/trending/add"
SIMULATION_SOURCE = "simulation: ffa Matchup Scout (sim/scout.py)"
WAIVER_WATCH_LIMIT = 5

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


def waiver_watch(
    ctx: LeagueContext, trending: Sequence[TrendingPlayer], *, limit: int = WAIVER_WATCH_LIMIT
) -> LeagueExtras:
    """Sleeper's most-added players of the last day who are free agents in this league. A list
    to look at, not a recommendation: nothing here judges whether any of them fits your team."""
    rostered = {p for r in ctx.rosters for p in r.players}
    items = []
    for entry in trending:
        player = ctx.players.get(entry.player_id)
        if entry.player_id in rostered or player is None or player.team is None:
            continue
        items.append(
            DigestItem(
                headline=f"Trending add: {player.display_name}",
                detail=(
                    f"Added in {entry.count:,} Sleeper leagues in the last 24 hours, and a free "
                    "agent in this league. Trending data from Sleeper."
                ),
                sources=(TRENDING_URL,),
                player=player.display_name,
                team=player.team,
            )
        )
        if len(items) == limit:
            break
    return LeagueExtras(fyi=tuple(items))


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


def lineup_step(ctx: LeagueContext, inputs: LineupInputs) -> LeagueExtras:
    """Scout the matchup, let the Lineup agent choose, gate it, and say what to do."""
    week = inputs.week
    if not inputs.projections:
        return LeagueExtras(
            notes=(f"No projections imported for week {week}, so the lineup wasn't checked.",),
            degraded_flags=("projections_missing",),
        )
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

    try:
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
            config=inputs.config,
            n=inputs.n,
        )
        facts = RosterFacts.from_sleeper(
            league, roster, ctx.rosters, players, bye_teams=byes, locked=locked
        )
        approved = approve_lineup(
            facts,
            week=week,
            points=points,
            recommend=lambda feedback: recommend_lineup(
                inputs.agent_client,
                inputs.model,
                report,
                league,
                players,
                news=ctx.classified,
                weather=inputs.weather,
                feedback=feedback,
            ),
            store=inputs.store,
            run_id=ctx.run_id,
        )
    except (ScoutError, HttpError, FallbackInvalid) as exc:
        log.warning("%s: lineup step failed: %s", ctx.league_id, exc)
        return LeagueExtras(
            notes=(*notes, f"The lineup couldn't be checked: {exc}"),
            degraded_flags=("lineup_unavailable",),
        )

    if approved.recommendation is not None:
        inputs.store.save_recommendation(
            league_id=ctx.league_id,
            run_id=ctx.run_id,
            agent=LINEUP_AGENT,
            payload=approved.recommendation.model_dump(mode="json"),
            sources=[e.url for e in approved.recommendation.evidence],
        )
    extras = lineup_items(ctx, approved, report, inputs.projection_files)
    return LeagueExtras(
        action_needed=extras.action_needed,
        fyi=extras.fyi,
        notes=(*notes, *extras.notes),
        push_lines=extras.push_lines,
        urgent=extras.urgent,
        degraded_flags=("lineup_fallback",) if approved.source == "fallback" else (),
    )


def lineup_items(
    ctx: LeagueContext,
    approved: ApprovedLineup,
    report: ScoutReport,
    projection_files: Sequence[str],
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
        )
        return LeagueExtras(fyi=(item,), notes=tuple(notes), push_lines=(f"lineup set{wp}",))

    move = f"Start {', '.join(_name(players, p) for p in start) or '—'}; " + (
        f"bench {', '.join(_name(players, p) for p in bench) or '—'}"
    )
    item = DigestItem(
        headline=move,
        detail=" ".join(part for part in (why, odds, posture) if part),
        sources=tuple(sources),
    )
    wp = (
        f" (win {rec.current_win_probability:.0%} → {rec.recommended_win_probability:.0%})"
        if rec
        else " (fallback: best by projected points)"
    )
    return LeagueExtras(
        action_needed=(item,), notes=tuple(notes), push_lines=(f"{move}{wp}",), urgent=True
    )
