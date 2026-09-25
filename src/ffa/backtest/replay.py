"""Replaying past weeks: four lineups per week, scored against what actually happened.

For each week, from :func:`~ffa.backtest.data.as_of`'s view at the decision time:

* **(a) actual** — the lineup you actually played (Sleeper's record);
* **(b) baseline** — the best lineup by projected points under the league's rules, no agent
  (``validate/output.py``'s ``fallback_lineup``, the same one the live system falls back to);
* **(c) single agent** — one request with every fact, picking among the Scout's candidates
  (``agents/single_agent.py``);
* **(d) multi-agent** — the live pipeline itself, ``jobs/steps.py``'s ``decide_lineup``: the
  research fan-out over the week's injury report, the Lineup agent, the validator, the Skeptic,
  and the close-call forecasters.

Every lineup's win probability comes from the same Scout simulation with the same seeded draws
(one seed per week), so differences are the lineups', not sampling noise. Results are read only
after all four have decided (:func:`~ffa.backtest.data.outcome`).

**Scoring.** Each lineup is scored with the actual fantasy points Sleeper recorded for this
league. Slots the system doesn't model (DEF, K, anything without a projection) are scored as you
actually set them in every variant, so the comparison isolates the decisions the system makes. A
week is won when the lineup's total beats your opponent's actual total (a tie is not a win).
"""

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Literal

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.forecasters import ForecastFact
from ffa.agents.news_agent import ClassifiedNews
from ffa.agents.single_agent import pick_lineup
from ffa.backtest.data import NoReplay, SeasonData, WeekInputs, as_of, empty, outcome
from ffa.backtest.guard import Ledger
from ffa.jobs.close_calls import CloseCallResult, ForecasterConfig, fact_sheets
from ffa.jobs.daily import LeagueContext
from ffa.jobs.research import LeagueRoster, ResearchSources, build_briefs, run_research
from ffa.jobs.skeptic_step import SkepticConfig
from ffa.jobs.steps import LineupInputs, decide_lineup, scout_week
from ffa.sim.scoring import score
from ffa.sim.scout import MODELED_POSITIONS, ScoutConfig, ScoutError
from ffa.store.state import StateStore
from ffa.validate.gate import HealthReport
from ffa.validate.output import FallbackInvalid, fallback_lineup

log = logging.getLogger(__name__)

Variant = Literal["actual", "baseline", "single_agent", "multi_agent"]
VARIANTS: tuple[Variant, ...] = ("actual", "baseline", "single_agent", "multi_agent")
LABELS: Mapping[Variant, str] = {
    "actual": "(a) Your actual lineups",
    "baseline": "(b) Projections-only baseline",
    "single_agent": "(c) Single agent",
    "multi_agent": "(d) Multi-agent system",
}
Lineup = tuple[tuple[str, str | None], ...]


@dataclass(frozen=True)
class ReplayConfig:
    client: AgentClient
    store: StateStore  # the backtest's own store, never the live one
    lineup_model: str
    single_agent_model: str
    researcher_model: str
    skeptic_model: str
    forecaster_model: str
    scout: ScoutConfig
    variants: frozenset[Variant] = frozenset(VARIANTS)
    blind: bool = True
    n: int = 10_000
    seed: int = 20_260_925
    concurrency: int = 4


@dataclass(frozen=True)
class Played:
    variant: Variant
    lineup: Lineup
    win_probability: float | None  # None: couldn't be simulated (see note)
    points: float
    won: bool
    tie: bool
    note: str = ""


@dataclass(frozen=True)
class CloseCallCheck:
    kind: str
    side_a: tuple[str, ...]
    side_b: tuple[str, ...]
    verdict: str  # favor_a, favor_b, coin_flip, no_edge
    confidence: str | None
    a_points: float
    b_points: float

    @property
    def correct(self) -> bool | None:
        """Whether the favored side outscored the other; None for a coin flip or no edge."""
        if self.verdict == "favor_a":
            return self.a_points > self.b_points
        if self.verdict == "favor_b":
            return self.b_points > self.a_points
        return None


@dataclass(frozen=True)
class WeekResult:
    week: int
    decision_time: datetime
    opponent_points: float
    played: Mapping[Variant, Played]
    close_calls: tuple[CloseCallCheck, ...] = ()
    skeptic: Mapping[str, str] | None = None  # verdict, severity, flagged, concern
    deviation: str | None = None  # why the multi-agent lineup left the Scout's pick
    notes: tuple[str, ...] = ()


@dataclass
class BacktestResult:
    league_name: str
    season: int
    weeks: list[WeekResult] = field(default_factory=list)
    skipped: dict[int, str] = field(default_factory=dict)
    ledger: Ledger = field(default_factory=Ledger)
    blind: bool = True
    models: Mapping[str, str] = field(default_factory=dict)


def _lineup(assignments: Sequence[tuple[str, str | None]]) -> Lineup:
    return tuple((slot, None if empty(pid) else pid) for slot, pid in assignments)


def _starters(lineup: Lineup) -> list[str]:
    return [pid or "0" for _slot, pid in lineup]


class _Week:
    """One replayed week's shared state: the league context and the Scout's inputs."""

    def __init__(self, data: SeasonData, wk: WeekInputs, config: ReplayConfig) -> None:
        self.data, self.wk, self.config = data, wk, config
        league = data.league
        run_id = config.store.start_run(league.league_id, f"backtest:{data.season}:w{wk.week}")
        mine = next(r for r in wk.rosters if r.roster_id == data.my_roster_id)
        self.ctx = LeagueContext(
            league_id=league.league_id,
            run_id=run_id,
            league=league,
            rosters=wk.rosters,
            roster=mine,
            team_name=data.team_names.get(data.my_roster_id, "Me"),
            players=wk.players,
            health=HealthReport(league.league_id, wk.decision_time, (), ()),
            classified=[],
            news_items=wk.injury_items,
        )
        self.inputs = LineupInputs(
            week=wk.week,
            games=data.games,
            projections=wk.projections,
            projection_files=wk.projection_files,
            matchups=lambda _lid: list(wk.matchups),
            buckets=lambda _lid: list(wk.buckets),
            weather=[],
            agent_client=config.client,
            model=config.lineup_model,
            store=config.store,
            config=config.scout,
            now=wk.decision_time,
            n=config.n,
            actuals=wk.actuals,
            seed=config.seed + wk.week,
        )

    def win_probability(self, lineup: Lineup) -> float | None:
        """The Scout's win probability for ``lineup``, on this week's seeded draws."""
        starters = _starters(lineup)
        roster = set(self.ctx.roster.players)
        if any(p != "0" and p not in roster for p in starters):
            return None  # started someone added after the decision time: not on the roster then
        matchups = [
            m.model_copy(update={"starters": starters})
            if m.roster_id == self.ctx.roster.roster_id
            else m
            for m in self.wk.matchups
        ]
        inputs = replace(self.inputs, matchups=lambda _lid: matchups)
        return scout_week(self.ctx, inputs).report.current.win_probability


def _single_agent_facts(week: _Week) -> list[ForecastFact]:
    """Everything the multi-agent pipeline spreads across its agents, as one fact list."""
    ctx, wk = week.ctx, week.wk
    mine = set(ctx.roster.players)
    facts = [
        ForecastFact(f"N{i}", item.headline, item.url)
        for i, item in enumerate(i for i in wk.injury_items if i.player_id in mine)
    ]
    sheets = fact_sheets(
        sorted(mine),
        ctx.players,
        week=wk.week,
        games=week.data.games,
        actuals=wk.actuals,
        scoring=ctx.league.scoring_settings,
        weather=[],
    )
    return facts + [f for sheet in sheets.values() for f in sheet]


def _research(week: _Week) -> list[ClassifiedNews]:
    ctx, wk, config = week.ctx, week.wk, week.config
    starters = {
        pid: slot
        for slot, pid in zip(ctx.league.starter_slots, ctx.roster.starters, strict=False)
        if not empty(pid)
    }
    entry = LeagueRoster(ctx.league, ctx.rosters, ctx.roster, starters)
    sources = ResearchSources(
        week=wk.week, games=week.data.games, actuals=wk.actuals, targets_per_league=0
    )
    briefs = build_briefs([entry], ctx.players, wk.injury_items, sources)
    results, _stats = run_research(
        briefs, config.client, config.researcher_model, limit=config.concurrency
    )
    return [c for pid in ctx.roster.players if pid in results for c in results[pid].classified]


def _points(
    data: SeasonData,
    week: int,
    lineup: Lineup,
    actual: Sequence[str],
    points: Mapping[str, float],
    positions: Mapping[str, str | None],
) -> float:
    """Actual points for ``lineup``; unmodeled slots as actually set (see module docstring)."""
    total = 0.0
    for i, (_slot, pid) in enumerate(lineup):
        if pid is None or positions.get(pid) not in MODELED_POSITIONS:
            real = actual[i] if i < len(actual) else "0"
            total += points.get(real, 0.0) if not empty(real) else 0.0
        elif pid in points:
            total += points[pid]
        else:  # rostered at decision time, dropped before the games: score nflverse's line
            row = next((a for a in data.actuals if a.player_id == pid and a.week == week), None)
            if row is not None:
                total += score(
                    row.stats.model_dump(), data.league.scoring_settings, position=row.position
                ).total
    return round(total, 2)


def replay_week(data: SeasonData, week: int, ledger: Ledger, config: ReplayConfig) -> WeekResult:
    """Raises :class:`~ffa.backtest.data.NoReplay` for a week that can't be replayed."""
    wk = as_of(data, week, ledger, blind=config.blind)
    state = _Week(data, wk, config)
    try:
        scouted = scout_week(state.ctx, state.inputs)
    except ScoutError as exc:
        raise NoReplay(f"the Scout couldn't read week {week}: {exc}") from exc
    report = scouted.report
    notes: list[str] = list(scouted.notes)
    decided: dict[Variant, tuple[Lineup, str]] = {}

    # -- decide: nothing below this line and above `outcome` sees a result -------------------
    try:
        base = _lineup(fallback_lineup(scouted.facts, scouted.points).lineup)
    except FallbackInvalid as exc:
        raise NoReplay(f"no legal lineup by projections in week {week}: {exc}") from exc
    decided["baseline"] = (base, "")

    if "single_agent" in config.variants:
        by_id = {c.candidate_id: c for c in report.candidates}
        try:
            pick = pick_lineup(
                config.client,
                config.single_agent_model,
                report,
                _single_agent_facts(state),
                wk.players,
            )
            chosen = by_id[pick.candidate_id]
            note = pick.reason if pick.candidate_id != 0 else ""
        except AgentError as exc:
            chosen, note = report.top, f"single agent failed ({exc}); kept the Scout's pick"
            notes.append(f"single agent: {exc}")
        decided["single_agent"] = (
            _lineup([(a.slot, a.player_id) for a in chosen.assignments]),
            note,
        )

    close_calls: tuple[CloseCallResult, ...] = ()
    skeptic: dict[str, str] | None = None
    deviation: str | None = None
    if "multi_agent" in config.variants:
        ctx = replace(state.ctx, classified=_research(state))
        inputs = replace(
            state.inputs,
            skeptic=SkepticConfig(config.client, config.skeptic_model, config.store),
            forecasters=ForecasterConfig(
                config.client, config.forecaster_model, config.store, config.concurrency
            ),
        )
        try:
            decision = decide_lineup(ctx, inputs)
        except (ScoutError, FallbackInvalid) as exc:
            raise NoReplay(f"the pipeline couldn't run week {week}: {exc}") from exc
        notes += decision.notes
        approved = decision.approved
        rec = approved.recommendation
        if approved.source == "fallback":
            deviation = f"validator fell back to projections: {approved.note or ''}".strip()
        elif rec is not None and rec.verdict == "deviates_from_optimizer":
            deviation = rec.rationale
        decided["multi_agent"] = (_lineup(approved.lineup), deviation or "")
        if decision.skeptic is not None:
            f = decision.skeptic
            skeptic = {
                "verdict": f.verdict,
                "severity": f.severity,
                "flagged": str(f.flagged),
                "concern": f.concern,
            }
        close_calls = decision.close_calls

    # -- results --------------------------------------------------------------------------------
    result = outcome(data, week)
    decided["actual"] = (
        _lineup(list(zip(data.league.starter_slots, result.my_starters, strict=False))),
        "",
    )
    positions = {pid: p.position for pid, p in wk.players.items()}
    played: dict[Variant, Played] = {}
    for variant, (lineup, note) in decided.items():
        if variant not in config.variants:
            continue
        pts = _points(data, week, lineup, result.my_starters, result.points, positions)
        wp = state.win_probability(lineup)
        if wp is None:
            note = (note + " " if note else "") + "not simulated: started a later addition"
        played[variant] = Played(
            variant,
            lineup,
            wp,
            pts,
            won=pts > result.opponent_points,
            tie=pts == result.opponent_points,
            note=note,
        )
    checks = tuple(
        CloseCallCheck(
            c.question.kind,
            tuple(sorted(c.side_a)),
            tuple(sorted(c.side_b)),
            c.consensus.verdict,
            c.consensus.confidence,
            round(sum(result.points.get(p, 0.0) for p in c.side_a), 2),
            round(sum(result.points.get(p, 0.0) for p in c.side_b), 2),
        )
        for c in close_calls
    )
    return WeekResult(
        week,
        wk.decision_time,
        result.opponent_points,
        played,
        checks,
        skeptic,
        deviation,
        tuple(dict.fromkeys(notes)),
    )


def replay_season(
    data: SeasonData, weeks: Collection[int], config: ReplayConfig, *, league_name: str
) -> BacktestResult:
    result = BacktestResult(
        league_name,
        data.season,
        blind=config.blind,
        models={
            "lineup": config.lineup_model,
            "single agent": config.single_agent_model,
            "researchers": config.researcher_model,
            "skeptic": config.skeptic_model,
            "forecasters": config.forecaster_model,
        },
    )
    ledger = result.ledger
    ledger.note(
        "no_web_search",
        "agents",
        "guaranteed",
        "Nothing searches the web or fetches a page during a replay: every agent answers one "
        "forced tool call with no tools, and every fetch is a source listed here, made before "
        "any week is replayed.",
    )
    ledger.note(
        "model_knowledge",
        "Anthropic models",
        "not_guaranteed",
        f"The models may have been trained on text about the {data.season} season. "
        + (
            "Player names are replaced with pseudonyms in every prompt, but teams, opponents, "
            "betting lines, and week numbers remain, so a model could still recognize a game."
            if config.blind
            else "Player names were sent as-is (--no-blind)."
        ),
    )
    ledger.note(
        "no_news_feeds",
        "news",
        "missing",
        "RSS feeds keep no history, so past news can't be replayed: the agents saw only the "
        "official injury report, never beat-writer news.",
    )
    ledger.note(
        "no_inactives",
        "Sleeper",
        "missing",
        "Game-day inactives (announced about 90 minutes before kickoff) aren't recorded "
        "historically: a late scratch the live system would catch is invisible here.",
    )
    ledger.note(
        "no_weather",
        "Open-Meteo",
        "missing",
        "Forecasts as they stood before kickoff aren't replayed (Open-Meteo's archive is "
        "stitched from later model runs, which would leak), so no weather evidence was used.",
    )
    for week in sorted(weeks):
        try:
            result.weeks.append(replay_week(data, week, ledger, config))
        except NoReplay as exc:
            result.skipped[week] = str(exc)
            log.warning("backtest: week %d skipped: %s", week, exc)
    return result
