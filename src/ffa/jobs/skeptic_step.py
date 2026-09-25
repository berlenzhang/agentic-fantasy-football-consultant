"""Running the Skeptic (``agents/skeptic.py``) on lineup and waiver recommendations.

Code builds each fact sheet from the same underlying data the recommendation came from —
projections, Sleeper injury designations, the schedule, weather, news headlines, simulated win
probabilities, FAAB — and never from the recommending agent's rationale or cited evidence. News
goes in as the publisher's own headline, without any agent's classification of it.

Toggle: ``SKEPTIC_ENABLED`` (or ``ffa orchestrate --skeptic/--no-skeptic``). Off, no review runs
and nothing changes; on, every review is saved as a ``skeptic`` recommendation with the confidence
before and after, so runs with and without it can be compared.

Rule 3 for lineups: with no injury designation, bye, weather, or news touching the starters, no
deviation and no fallback, the sheet holds nothing to cite against the lineup — code records
``agree`` without a call. Waiver claims always get a review: a bid is a judgment worth checking.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.evidence import Evidence
from ffa.agents.skeptic import (
    AGENT_NAME,
    Confidence,
    SkepticFact,
    SkepticFinding,
    Subject,
    agree_without_asking,
    findings_by_subject,
    review,
)
from ffa.agents.waiver_agent import RankedOption
from ffa.data.news import NewsItem
from ffa.data.schedule import Game, game_for_team
from ffa.jobs.daily import LeagueContext
from ffa.sim.waivers import WaiverState
from ffa.sleeper.models import Player
from ffa.sleeper.roster_view import EMPTY_SLOTS
from ffa.store.state import StateStore
from ffa.validate.output import ApprovedLineup

log = logging.getLogger(__name__)

SLEEPER_PLAYERS = "https://api.sleeper.app/v1/players/nfl"
SIMULATION = "simulation: ffa (sim/)"
BENCH_SHOWN = 3


@dataclass(frozen=True)
class SkepticConfig:
    client: AgentClient
    model: str
    store: StateStore


@dataclass(frozen=True)
class Flag:
    """What a flagged finding adds to a digest item: the caveat, and the facts' sources."""

    caveat: str
    sources: tuple[str, ...]


def flag(finding: SkepticFinding | None, before: Confidence, after: Confidence) -> Flag | None:
    caveat = finding.caveat(before, after) if finding else None
    return Flag(caveat, finding.evidence) if caveat and finding else None


class _Sheet:
    def __init__(self) -> None:
        self.facts: list[SkepticFact] = []

    def add(self, text: str, source: str) -> str:
        fact_id = f"F{len(self.facts)}"
        self.facts.append(SkepticFact(fact_id, text, source))
        return fact_id


def _name(players: Mapping[str, Player], pid: str) -> str:
    player = players.get(pid)
    if player is None:
        return pid
    return f"{player.display_name} ({player.position or '?'}, {player.team or 'no team'})"


def _status(players: Mapping[str, Player], pid: str) -> str:
    player = players.get(pid)
    return (player.injury_status if player else None) or "none"


def _headlines(
    sheet: _Sheet, news: Sequence[NewsItem], who: set[str], players: Mapping[str, Player]
) -> list[str]:
    return [
        sheet.add(f"News about {_name(players, item.player_id)}: {item.headline}", item.url)
        for item in news
        if item.player_id in who
    ]


def record(
    config: SkepticConfig,
    ctx: LeagueContext,
    subject: Subject,
    finding: SkepticFinding,
    before: Confidence,
    after: Confidence,
) -> None:
    """Every review is saved, agree included, so runs with and without it can be compared."""
    config.store.save_recommendation(
        league_id=ctx.league_id,
        run_id=ctx.run_id,
        agent=AGENT_NAME,
        payload={
            "kind": subject.kind,
            "recommendation": subject.recommendation,
            "verdict": finding.verdict,
            "severity": finding.severity,
            "concern": finding.concern,
            "facts": list(finding.fact_ids),
            "confidence_before": before,
            "confidence_after": after,
        },
        sources=list(finding.evidence),
    )


# -- lineups ---------------------------------------------------------------------------------------


def lineup_review(
    ctx: LeagueContext,
    config: SkepticConfig,
    approved: ApprovedLineup,
    *,
    points: Mapping[str, float],
    games: Sequence[Game],
    week: int,
    weather: Sequence[Evidence],
) -> tuple[SkepticFinding | None, Subject, list[str]]:
    """``(finding, subject, notes)``; the finding is None only when the review failed."""
    players = ctx.players
    sheet = _Sheet()
    starters = [pid for _slot, pid in approved.lineup if pid is not None]
    risky = approved.source == "fallback"
    for slot, pid in approved.lineup:
        if pid is None:
            sheet.add(f"{slot} is left empty", SLEEPER_PLAYERS)
            risky = True
            continue
        player = players.get(pid)
        game = game_for_team(games, player.team if player else None, week)
        status = _status(players, pid)
        risky = risky or status != "none" or game is None
        sheet.add(
            f"Starts at {slot}: {_name(players, pid)}, projected {points.get(pid, 0.0):.1f}; "
            f"injury designation: {status}; "
            + (game.label if game else f"no game in week {week} (bye)"),
            SLEEPER_PLAYERS,
        )
    bench = sorted(
        (p for p in ctx.roster.players if p not in starters and points.get(p, 0.0) > 0),
        key=lambda p: -points.get(p, 0.0),
    )[:BENCH_SHOWN]
    for pid in bench:
        sheet.add(
            f"On the bench: {_name(players, pid)}, projected {points.get(pid, 0.0):.1f}; "
            f"injury designation: {_status(players, pid)}",
            SLEEPER_PLAYERS,
        )
    rec = approved.recommendation
    if rec is not None:
        sheet.add(
            f"Simulated win probability: {rec.recommended_win_probability:.0%} with this lineup, "
            f"{rec.optimizer_win_probability:.0%} with the projections' own pick, "
            f"{rec.current_win_probability:.0%} as currently set",
            SIMULATION,
        )
        risky = risky or rec.verdict == "deviates_from_optimizer"
    if approved.source == "fallback":
        sheet.add(
            "Chosen by projected points after the lineup agent's pick was rejected", SIMULATION
        )
    teams = {players[p].team for p in starters if p in players}
    for item in weather:
        if item.team in teams:
            sheet.add(item.text, item.url)
            risky = True
    if _headlines(sheet, ctx.news_items, set(starters) | set(bench), players):
        risky = True

    changes = sorted(set(starters) - {p for p in ctx.roster.starters if p not in EMPTY_SLOTS})
    statement = "Start " + "; ".join(
        f"{slot} {_name(players, pid)}" for slot, pid in approved.lineup if pid
    )
    if changes:
        statement += " (new starters: " + ", ".join(_name(players, p) for p in changes) + ")"
    subject = Subject(0, "lineup", statement, tuple(f.fact_id for f in sheet.facts))
    if not risky:
        return agree_without_asking(subject), subject, []
    try:
        [finding] = review(config.client, config.model, [subject], sheet.facts)
    except AgentError as exc:
        log.warning("%s: skeptic failed on the lineup: %s", ctx.league_id, exc)
        return None, subject, [f"The skeptic couldn't review the lineup: {exc}"]
    return finding, subject, []


# -- waivers ---------------------------------------------------------------------------------------


def waiver_review(
    ctx: LeagueContext,
    config: SkepticConfig,
    shown: Sequence[RankedOption],
    state: WaiverState,
) -> tuple[dict[int, SkepticFinding], dict[int, Subject], list[str]]:
    """Findings and subjects by option id for every shown (non-pass) option, one call."""
    players = ctx.players
    sheet = _Sheet()
    budget = sheet.add(state.describe(), f"https://api.sleeper.app/v1/league/{ctx.league_id}")
    subjects = []
    for ranked in shown:
        o = ranked.option
        ids = [budget]
        ids.append(
            sheet.add(
                f"Add {_name(players, o.add)}: injury designation {_status(players, o.add)}",
                SLEEPER_PLAYERS,
            )
        )
        ids += [
            sheet.add(f"Why {_name(players, o.add)} surfaced: {r.detail}", r.source)
            for r in o.reasons
        ]
        if o.drop:
            ids.append(
                sheet.add(
                    f"Drop {_name(players, o.drop)}: injury designation {_status(players, o.drop)}",
                    SLEEPER_PLAYERS,
                )
            )
        numbers = []
        if o.season_gain is not None:
            numbers.append(f"{o.season_gain:+.1f} projected lineup points rest of season")
        if o.week_gain is not None:
            numbers.append(f"{o.week_gain:+.1f} this week")
        if o.win_before is not None and o.win_after is not None:
            numbers.append(f"win probability this week {o.win_before:.0%} -> {o.win_after:.0%}")
        if numbers:
            ids.append(sheet.add("Value of the move: " + "; ".join(numbers), SIMULATION))
        ids += _headlines(sheet, ctx.news_items, {o.add, *([o.drop] if o.drop else [])}, players)
        drop = f", dropping {_name(players, o.drop)}" if o.drop else " (open roster spot)"
        subjects.append(
            Subject(
                o.option_id,
                "stream" if o.kind == "stream" else "waiver claim",
                f"Claim {_name(players, o.add)}{drop}; bid: {ranked.tier.label}",
                tuple(ids),
            )
        )
    by_id = {s.subject_id: s for s in subjects}
    if not subjects:
        return {}, by_id, []
    try:
        findings = review(config.client, config.model, subjects, sheet.facts)
    except AgentError as exc:
        log.warning("%s: skeptic failed on waivers: %s", ctx.league_id, exc)
        return {}, by_id, [f"The skeptic couldn't review the waiver claims: {exc}"]
    return dict(findings_by_subject(findings)), by_id, []
