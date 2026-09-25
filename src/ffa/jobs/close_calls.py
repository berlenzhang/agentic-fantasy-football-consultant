"""Close start/sit calls, put to three independent forecasters (``agents/forecasters.py``).

Code picks the questions — the Scout's close calls, toss-ups first, at most
:data:`MAX_CLOSE_CALLS` — and builds one fact sheet per approach, each from its own data:

* usage: nflverse targets + carries a game, the last two games against before (``sim/waivers.py``'s
  ``usage_changes``);
* matchup: the opponent's rank in fantasy points allowed to the position in this league's scoring
  (once :data:`~ffa.sim.audit.SOS_MIN_WEEKS` weeks exist) and notable Open-Meteo weather;
* game script: nflverse's betting line for the game — spread, total, and the implied team points
  (arithmetic done here, rule 1).

Each close call becomes one digest item stating the agreement (or "coin flip") with every
forecaster's one-line reason and its sources; the forecasts are saved as a ``forecasters``
recommendation. This reports; it never changes the lineup the Lineup agent chose.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ffa.agents.base import AgentClient
from ffa.agents.evidence import Evidence
from ffa.agents.forecasters import (
    AGENT_NAME,
    APPROACHES,
    LABELS,
    Approach,
    Consensus,
    Forecast,
    ForecastFact,
    Question,
    consensus,
    run_forecasters,
)
from ffa.agents.lineup_agent import top_diff
from ffa.data.nflverse_stats import CITATION_URL as STATS_URL
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.schedule import CITATION_URL as SCHEDULE_URL
from ffa.data.schedule import Game, game_for_team
from ffa.email.content import DigestItem
from ffa.jobs.daily import LeagueContext
from ffa.sim.audit import SOS_MIN_WEEKS, points_allowed_ranks
from ffa.sim.scout import ScoutReport
from ffa.sim.waivers import usage_changes
from ffa.sleeper.models import Player
from ffa.store.state import StateStore

log = logging.getLogger(__name__)

MAX_CLOSE_CALLS = 2
_PREFIX: Mapping[Approach, str] = {"usage": "U", "matchup": "M", "game_script": "G"}


@dataclass(frozen=True)
class ForecasterConfig:
    client: AgentClient
    model: str
    store: StateStore
    concurrency: int = 6


def _who(players: Mapping[str, Player], pid: str) -> str:
    p = players.get(pid)
    return f"{p.display_name} ({p.position or '?'}, {p.team or 'no team'})" if p else pid


def _names(players: Mapping[str, Player], ids: Sequence[str]) -> str:
    return ", ".join(_who(players, p) for p in sorted(ids, key=lambda p: _who(players, p)))


class _Sheet:
    def __init__(self, approach: Approach) -> None:
        self.prefix = _PREFIX[approach]
        self.facts: list[ForecastFact] = []

    def add(self, text: str, source: str) -> None:
        self.facts.append(ForecastFact(f"{self.prefix}{len(self.facts)}", text, source))


def fact_sheets(
    involved: Sequence[str],
    players: Mapping[str, Player],
    *,
    week: int,
    games: Sequence[Game],
    actuals: Sequence[WeeklyActual],
    scoring: Mapping[str, float],
    weather: Sequence[Evidence],
) -> dict[Approach, list[ForecastFact]]:
    """One sheet per approach, about ``involved`` only. A sheet stays empty when its data says
    nothing beyond the schedule (no usage history, no ranks yet, no line, calm weather)."""
    sheets = {a: _Sheet(a) for a in APPROACHES}
    changes = usage_changes(actuals) if actuals else {}
    ranks, weeks_of_data = points_allowed_ranks(actuals, scoring) if actuals else ({}, 0)
    for pid in involved:
        player = players.get(pid)
        if player is None:
            continue
        who = _who(players, pid)
        change = changes.get(pid)
        if change is not None:
            delta = change.recent - change.before
            direction = "up" if delta > 0 else "down" if delta < 0 else "flat"
            sheets["usage"].add(
                f"{who}: targets + carries {change.recent:.1f} a game over his last two games, "
                f"{change.before:.1f} a game before that ({direction})",
                STATS_URL,
            )
        game = game_for_team(games, player.team, week)
        if game is None or player.team is None:
            continue
        opponent = next(iter(game.teams - {player.team}))
        where = "at home vs" if game.home_team == player.team else "away at"
        rank = ranks.get((opponent, player.position or ""))
        if rank is not None and weeks_of_data >= SOS_MIN_WEEKS:
            sheets["matchup"].add(
                f"{who} plays {where} {opponent}; {opponent} ranks {rank} of 32 in fantasy points "
                f"allowed to {player.position}s (1 = allows the most; {weeks_of_data} weeks of "
                "data, this league's scoring)",
                STATS_URL,
            )
        for item in weather:
            if item.team == player.team:
                sheets["matchup"].add(f"{who}'s game: {item.text}", item.url)
        favored = game.favored_by(player.team)
        implied = game.implied_points(player.team)
        if favored is not None and implied is not None and game.total_line is not None:
            line = (
                f"favored by {favored:g}"
                if favored > 0
                else f"a {-favored:g}-point underdog"
                if favored < 0
                else "a pick'em"
            )
            sheets["game_script"].add(
                f"{who}: {player.team} is {line} {where} {opponent}; over/under "
                f"{game.total_line:g}, so the line implies {implied:.1f} points for {player.team}",
                SCHEDULE_URL,
            )
    return {a: s.facts for a, s in sheets.items()}


@dataclass(frozen=True)
class CloseCallResult:
    """One close call as data: the question, each forecast, the agreement, and the item."""

    question: Question
    side_a: frozenset[str]  # player ids only the optimizer's pick starts
    side_b: frozenset[str]  # ...and only the alternative starts
    forecasts: tuple[Forecast, ...]
    consensus: Consensus
    item: DigestItem


def close_call_items(
    ctx: LeagueContext,
    config: ForecasterConfig,
    report: ScoutReport,
    *,
    week: int,
    games: Sequence[Game],
    actuals: Sequence[WeeklyActual],
    weather: Sequence[Evidence],
) -> list[DigestItem]:
    """One item per close call (none when there are none): the forecasters' agreement."""
    results = run_close_calls(
        ctx, config, report, week=week, games=games, actuals=actuals, weather=weather
    )
    return [r.item for r in results]


def run_close_calls(
    ctx: LeagueContext,
    config: ForecasterConfig,
    report: ScoutReport,
    *,
    week: int,
    games: Sequence[Game],
    actuals: Sequence[WeeklyActual],
    weather: Sequence[Evidence],
) -> list[CloseCallResult]:
    """Put each close call (toss-ups first, at most :data:`MAX_CLOSE_CALLS`) to the three
    forecasters; save the forecasts as a ``forecasters`` recommendation."""
    players = ctx.players
    by_id = {c.candidate_id: c for c in report.candidates}
    calls = sorted(
        (c for c in report.close_calls if c.candidate_id in by_id),
        key=lambda c: (c.confidence != "toss_up", abs(c.win_probability_gap), c.candidate_id),
    )[:MAX_CLOSE_CALLS]
    work = []
    sides: dict[int, tuple[frozenset[str], frozenset[str]]] = {}
    for call in calls:
        started, benched = top_diff(report.top, by_id[call.candidate_id])
        if not started or not benched:
            continue
        question = Question(
            call.candidate_id,
            "toss-up" if call.confidence == "toss_up" else "close call",
            f"start {_names(players, sorted(benched))}",
            f"start {_names(players, sorted(started))} instead",
        )
        sheets = fact_sheets(
            [*sorted(benched), *sorted(started)],
            players,
            week=week,
            games=games,
            actuals=actuals,
            scoring=ctx.league.scoring_settings,
            weather=weather,
        )
        work.append((question, sheets))
        sides[call.candidate_id] = (frozenset(benched), frozenset(started))
    if not work:
        return []
    results = run_forecasters(config.client, config.model, work, limit=config.concurrency)

    out: list[CloseCallResult] = []
    saved = []
    for question, _ in work:
        forecasts = results[question.call_id]
        agreed = consensus(forecasts)
        lines = []
        for f in forecasts:
            label = LABELS[f.approach].capitalize()
            if f.error:
                lines.append(f"{label}: couldn't run ({f.error}).")
            elif f.pick == "no_edge":
                lines.append(f"{label}: no edge. {f.reason}".strip())
            else:
                lines.append(f"{label}: favors {f.pick}. {f.reason}")
        side_a = question.side_a
        side_b = question.side_b.removesuffix(" instead")
        sources = [s for f in forecasts for s in f.sources] or ["simulation: ffa (sim/)"]
        item = DigestItem(
            headline=f"Close call ({question.kind}): A {side_a}, or B {side_b}?",
            detail=f"{agreed.phrase('A', 'B')} " + " ".join(lines),
            sources=tuple(dict.fromkeys(sources)),
        )
        a_ids, b_ids = sides[question.call_id]
        out.append(CloseCallResult(question, a_ids, b_ids, tuple(forecasts), agreed, item))
        saved.append(
            {
                "candidate_id": question.call_id,
                "kind": question.kind,
                "side_a": side_a,
                "side_b": side_b,
                "verdict": agreed.verdict,
                "confidence": agreed.confidence,
                "forecasts": [
                    {
                        "approach": f.approach,
                        "pick": f.pick,
                        "reason": f.reason,
                        "facts": list(f.fact_ids),
                        "called": f.called,
                        "error": f.error,
                    }
                    for f in forecasts
                ],
            }
        )
    config.store.save_recommendation(
        league_id=ctx.league_id,
        run_id=ctx.run_id,
        agent=AGENT_NAME,
        payload=saved,
        sources=sorted({s for r in out for s in r.item.sources}),
    )
    return out
