"""The research fan-out: one researcher per rostered player and per top waiver target, run
concurrently, merged back per league.

Replaces the one-call-per-league news classification. Code builds a narrow :class:`~ffa.agents.
researcher.Brief` for each player — his news, his usage trend, his matchup, his role in each
league — and :func:`run_research` runs every researcher with ``asyncio`` behind a semaphore of
``RESEARCH_CONCURRENCY``. A player on several of my rosters gets one researcher, not one per
league (the brief lists every role); his result is merged into each league it serves.

Cost: a brief with nothing new costs nothing (rule 3: code answers "No change from
projections."), so a quiet day makes few calls however big the rosters are. The daily cost cap
still holds across concurrent calls — ``AgentClient`` reserves each request's worst case before
sending it — and a researcher refused by the cap comes back with an error the digest reports,
never a guess. Every run logs its totals: researchers, model calls, tokens, cost, wall-clock time,
and the slowest call.

Waiver targets: per league, the players my latest waiver advice said to claim, then Sleeper's
trending adds that are free agents here, up to ``RESEARCH_WAIVER_TARGETS``.
"""

import asyncio
import logging
import statistics
import time
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

from ffa.agents.base import AgentClient
from ffa.agents.researcher import Brief, Fact, ResearchResult, research
from ffa.data.news import NewsItem
from ffa.data.nflverse_stats import CITATION_URL as STATS_URL
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.schedule import CITATION_URL as SCHEDULE_URL
from ffa.data.schedule import EASTERN, Game, game_for_team
from ffa.sim.audit import SOS_MIN_WEEKS, points_allowed_ranks
from ffa.sim.waivers import USAGE_MIN_GAIN, UsageChange, usage_changes
from ffa.sleeper.models import League, Player, Roster, TrendingPlayer

log = logging.getLogger(__name__)

# A usage change counts as new information past these (the waiver rule, in either direction).
USAGE_UP_RATIO = 1.25
USAGE_DOWN_RATIO = 0.75


@dataclass(frozen=True)
class ResearchSources:
    """What briefs are built from beyond news. Every piece is optional: a run without the
    schedule or nflverse stats still researches news, and the brief says what's missing."""

    week: int | None = None
    games: Sequence[Game] = ()
    actuals: Sequence[WeeklyActual] = ()  # this season, nflverse
    trending: Sequence[TrendingPlayer] = ()
    waiver_advice: Mapping[str, Collection[str]] = field(default_factory=dict)  # league -> ids
    targets_per_league: int = 5


@dataclass(frozen=True)
class LeagueRoster:
    league: League
    rosters: Sequence[Roster]
    mine: Roster
    starters: Mapping[str, str]  # my player id -> slot, for starters only


@dataclass(frozen=True)
class FanOutStats:
    researchers: int
    calls: int  # researchers that asked the model
    skipped: int  # nothing new: answered by code
    failed: int
    tokens: int
    cost_usd: float
    wall_s: float
    slowest_s: float
    mean_call_s: float

    def line(self) -> str:
        return (
            f"research: {self.researchers} researcher(s), {self.calls} model call(s), "
            f"{self.skipped} with nothing new, {self.failed} failed; {self.tokens} tokens, "
            f"${self.cost_usd:.4f}; {self.wall_s:.1f}s wall clock, slowest call "
            f"{self.slowest_s:.1f}s, mean {self.mean_call_s:.1f}s"
        )


def targets_for_league(
    entry: LeagueRoster,
    players: Mapping[str, Player],
    sources: ResearchSources,
) -> list[str]:
    rostered = {p for r in entry.rosters for p in r.players}
    advised = [
        p for p in sources.waiver_advice.get(entry.league.league_id, ()) if p not in rostered
    ]
    trending = [
        t.player_id
        for t in sources.trending
        if t.player_id not in rostered and t.player_id in players and players[t.player_id].team
    ]
    return list(dict.fromkeys([*advised, *trending]))[: sources.targets_per_league]


def usage_fact(change: UsageChange | None) -> tuple[Fact | None, bool]:
    """The usage fact, and whether it's new information (a change past the threshold)."""
    if change is None:
        return None, False
    delta = change.recent - change.before
    changed = abs(delta) >= USAGE_MIN_GAIN and (
        change.recent >= change.before * USAGE_UP_RATIO
        or change.recent <= change.before * USAGE_DOWN_RATIO
    )
    direction = "up" if delta > 0 else "down" if delta < 0 else "flat"
    text = (
        f"targets + carries {change.recent:.1f} a game over his last two games, "
        f"{change.before:.1f} before ({direction})"
    )
    return Fact("U", text, STATS_URL), changed


def matchup_fact(
    player: Player,
    sources: ResearchSources,
    ranks: Mapping[tuple[str, str], int],
    weeks_of_data: int,
) -> Fact | None:
    if sources.week is None or player.team is None:
        return None
    game = game_for_team(sources.games, player.team, sources.week)
    if game is None:
        return Fact("M", f"week {sources.week}: bye", SCHEDULE_URL)
    opponent = next(iter(game.teams - {player.team}))
    where = "home" if game.home_team == player.team else "away"
    when = game.kickoff.astimezone(EASTERN).strftime("%a %-I:%M %p ET")
    text = f"week {sources.week}: {where} vs {opponent}, {when}"
    rank = ranks.get((opponent, player.position or ""))
    if rank is not None and weeks_of_data >= SOS_MIN_WEEKS:
        text += (
            f"; {opponent} ranks {rank} of 32 in fantasy points allowed to {player.position}s "
            f"(1 = allows the most, {weeks_of_data} weeks of data)"
        )
    return Fact("M", text, SCHEDULE_URL)


def build_briefs(
    leagues: Sequence[LeagueRoster],
    players: Mapping[str, Player],
    news: Sequence[NewsItem],
    sources: ResearchSources,
) -> list[Brief]:
    """One brief per unique player across every league: my rostered players, then waiver
    targets. ``news`` should already be windowed to what's recent."""
    roles: dict[str, list[str]] = defaultdict(list)
    served: dict[str, list[str]] = defaultdict(list)
    scoring: Mapping[str, float] = leagues[0].league.scoring_settings if leagues else {}
    for entry in leagues:
        name = entry.league.name
        parked = {*entry.mine.reserve, *entry.mine.taxi}
        for pid in entry.mine.players:
            if pid in entry.starters:
                roles[pid].append(f"starter ({entry.starters[pid]}) in {name}")
            else:
                roles[pid].append(f"{'IR/taxi' if pid in parked else 'bench'} in {name}")
            served[pid].append(entry.league.league_id)
        for pid in targets_for_league(entry, players, sources):
            roles[pid].append(f"waiver target (free agent) in {name}")
            served[pid].append(entry.league.league_id)

    by_player: dict[str, list[NewsItem]] = defaultdict(list)
    for item in news:
        by_player[item.player_id].append(item)
    changes = usage_changes(sources.actuals) if sources.actuals else {}
    ranks, weeks_of_data = (
        points_allowed_ranks(sources.actuals, scoring) if sources.actuals else ({}, 0)
    )

    briefs = []
    for pid, player_roles in roles.items():
        player = players.get(pid)
        if player is None:
            continue
        usage, usage_changed = usage_fact(changes.get(pid))
        matchup = matchup_fact(player, sources, ranks, weeks_of_data)
        items = tuple(by_player.get(pid, ()))
        briefs.append(
            Brief(
                player_id=pid,
                name=player.display_name,
                position=player.position or "?",
                team=player.team or "no team",
                roles=tuple(player_roles),
                league_ids=tuple(dict.fromkeys(served[pid])),
                news=items,
                facts=tuple(f for f in (usage, matchup) if f is not None),
                new_information=bool(items) or usage_changed,
            )
        )
    return briefs


async def _fan_out(
    briefs: Sequence[Brief], client: AgentClient, model: str, limit: int
) -> list[ResearchResult]:
    semaphore = asyncio.Semaphore(max(1, limit))

    async def one(brief: Brief) -> ResearchResult:
        async with semaphore:
            return await research(client, model, brief)

    return list(await asyncio.gather(*(one(b) for b in briefs)))


def run_research(
    briefs: Sequence[Brief], client: AgentClient, model: str, *, limit: int
) -> tuple[dict[str, ResearchResult], FanOutStats]:
    """Every researcher, at most ``limit`` at a time; results by player id, and the totals
    (also logged)."""
    started = time.perf_counter()
    results = asyncio.run(_fan_out(briefs, client, model, limit)) if briefs else []
    wall = time.perf_counter() - started
    called = [r for r in results if r.called]
    latencies = [r.latency_s for r in results if r.called or r.error]
    stats = FanOutStats(
        researchers=len(results),
        calls=len(called),
        skipped=sum(1 for r in results if not r.called and r.error is None),
        failed=sum(1 for r in results if r.error is not None),
        tokens=sum(r.tokens for r in results),
        cost_usd=sum(r.cost_usd for r in results),
        wall_s=wall,
        slowest_s=max(latencies, default=0.0),
        mean_call_s=statistics.fmean(latencies) if latencies else 0.0,
    )
    log.info(stats.line())
    for result in results:
        if result.error:
            log.warning("researcher %s failed: %s", result.player_id, result.error)
    return {r.player_id: r for r in results}, stats
