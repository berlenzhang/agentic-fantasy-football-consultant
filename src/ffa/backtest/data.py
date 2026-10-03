"""A past season's data, and the as-of view of it that a replayed week is allowed to see.

:class:`SeasonData` holds everything fetched for the season, including results. Deciders never
see it: they get :func:`as_of`'s :class:`WeekInputs`, filtered to the simulated decision time,
while results come only from :func:`outcome`, which the replay reads after every variant has
decided. Each filter records its guarantee in the :class:`~ffa.backtest.guard.Ledger`.

**Decision time** is 90 minutes before the week's first Sunday kickoff (the live pre-kickoff
run). Players whose game kicked off earlier (Thursday, Saturday, an early international game) are
locked where you actually started them, in every variant, as they were in Sleeper.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from ffa.backtest.guard import Ledger, require_prior_weeks
from ffa.data.csv_projections import import_projections_dir
from ffa.data.matching import FANTASY_POSITIONS, MIN_CONFIDENCE, Matcher
from ffa.data.news import NewsItem
from ffa.data.nflverse_injuries import report_item
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import ProjectedStatLine
from ffa.data.schedule import EASTERN, Game, week_games
from ffa.data.teams import normalize_team
from ffa.sim.variance import BucketDistribution, compute_distribution_params
from ffa.sleeper.models import TX_COMPLETE, League, Matchup, Player, Roster, Transaction
from ffa.sleeper.roster_view import EMPTY_SLOTS

DECISION_LEAD = timedelta(minutes=90)
DESIGNATIONS = frozenset({"Out", "Doubtful", "Questionable"})  # the report's game statuses


@dataclass(frozen=True)
class SeasonData:
    """Everything fetched for one past league-season. Results live here too, so nothing that
    decides may hold a reference to it: see :func:`as_of` and :func:`outcome`."""

    league: League  # the past league (Sleeper's copy as it is now: its final settings)
    my_roster_id: int
    team_names: Mapping[int, str]
    players: Mapping[str, Player]  # Sleeper's index today: identity (names, positions) only
    games: Sequence[Game]  # this season's schedule
    actuals: Sequence[WeeklyActual]  # this season's nflverse stats, every week played
    prior_actuals: Sequence[WeeklyActual]  # last season's, for spread estimates
    injury_rows: Sequence[Mapping[str, str]]  # this season's nflverse injury report, every week
    matchups: Mapping[int, Sequence[Matchup]]  # week -> Sleeper's final matchups
    transactions: Mapping[int, Sequence[Transaction]]  # week -> Sleeper's transactions
    projections_dir: Path  # <dir>/week<NN>/*.csv, your consensus projections per week

    @property
    def season(self) -> int:
        return int(self.league.season)


@dataclass(frozen=True)
class WeekInputs:
    """What a replayed week may know at its decision time. No results in here."""

    week: int
    decision_time: datetime
    players: dict[str, Player]  # as-of teams and injury designations; pseudonyms when blind
    rosters: list[Roster]  # rosters at decision time, with the lineups set then
    matchups: list[Matchup]  # the same lineups, as the Scout reads them (no points)
    projections: list[ProjectedStatLine]
    projection_files: tuple[str, ...]
    actuals: list[WeeklyActual]  # weeks before this one only
    injury_items: list[NewsItem]  # this week's injury report, matched to players
    buckets: list[BucketDistribution]  # spread, from last season only
    locked_teams: frozenset[str]
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class WeekOutcome:
    """What actually happened: read only after every variant has decided."""

    points: Mapping[str, float]  # my players' actual fantasy points (Sleeper's, this league)
    my_starters: tuple[str, ...]  # what I actually started, by slot
    my_points: float
    opponent_points: float


class NoReplay(Exception):
    """This week can't be replayed (no projections, no opponent, no schedule)."""


def decision_time(games: Sequence[Game], week: int) -> datetime:
    this_week = week_games(games, week)
    if not this_week:
        raise NoReplay(f"no games scheduled in week {week}")
    sundays = [g.kickoff for g in this_week if g.kickoff.astimezone(EASTERN).weekday() == 6]
    return min(sundays or [g.kickoff for g in this_week]) - DECISION_LEAD


def blind_name(player_id: str) -> str:
    """A stable pseudonym, the same for a player in every prompt of a backtest."""
    return "Player " + hashlib.sha1(player_id.encode()).hexdigest()[:5].upper()


def _slots(league: League) -> list[str]:
    return list(league.starter_slots)


def _lineup_then(
    previous: Sequence[str] | None,
    actual: Sequence[str],
    roster: set[str],
    locked: set[str],
    slots: int,
) -> list[str]:
    """The lineup set in Sleeper at decision time, as nearly as the record allows: last week's
    lineup carried over (Sleeper carries lineups forward) with anyone no longer on the roster
    emptied, and every locked player where he was actually started (already fixed by then)."""
    start = list(previous or [])[:slots]
    start += ["0"] * (slots - len(start))
    start = [p if p in roster and p not in locked else "0" for p in start]
    for i, pid in enumerate(list(actual)[:slots]):
        if pid in locked:
            start[i] = pid
    return start


def _roster_then(
    players_now: Sequence[str],
    roster_id: int,
    transactions: Sequence[Transaction],
    decision: datetime,
) -> tuple[list[str], int]:
    """The roster at decision time: this week's final roster, with every move made after the
    decision undone (Sleeper timestamps each transaction). Returns (roster, moves undone)."""
    roster = list(players_now)
    undone = 0
    cutoff = decision.timestamp() * 1000
    for txn in transactions:
        if txn.status != TX_COMPLETE or txn.created is None or txn.created <= cutoff:
            continue
        for pid, rid in txn.adds.items():
            if rid == roster_id and pid in roster:
                roster.remove(pid)
                undone += 1
        for pid, rid in txn.drops.items():
            if rid == roster_id and pid not in roster:
                roster.append(pid)
                undone += 1
    return roster, undone


def as_of(data: SeasonData, week: int, ledger: Ledger, *, blind: bool) -> WeekInputs:
    """Week ``week`` as it stood at its decision time. Raises :class:`NoReplay`."""
    decision = decision_time(data.games, week)
    this_week = week_games(data.games, week)
    locked_teams = frozenset(t for g in this_week if g.kickoff < decision for t in g.teams)
    ledger.note(
        "schedule",
        "nflverse schedule",
        "guaranteed",
        "Kickoffs, byes, and roofs are fixed well before the week.",
    )
    ledger.note(
        "betting_lines",
        "nflverse schedule",
        "assumed",
        "spread_line/total_line are closing lines, which settle at kickoff: up to a few hours "
        "after the decision time. The game-script forecaster reads them.",
    )

    # -- stats: weeks before this one only ------------------------------------------------------
    prior = [a for a in data.actuals if a.season == data.season and a.week < week]
    require_prior_weeks((a.week for a in prior), week, "nflverse stats")
    ledger.note(
        "stats",
        "nflverse player stats",
        "assumed",
        "Only weeks before the replayed week are used. The file today may include stat "
        "corrections made after the decision (the NFL posts them within days of a game).",
    )
    team_then: dict[str, str] = {}
    for a in sorted(prior, key=lambda a: a.week):
        if a.team:
            team_then[a.player_id] = a.team

    # -- players: identity from today's index, team and status from the record then ----------
    players: dict[str, Player] = {
        pid: p.model_copy(
            update={
                "team": team_then.get(pid, p.team),
                "injury_status": None,
                "injury_body_part": None,
                "injury_notes": None,
                "news_updated": None,
                "depth_chart_order": None,
                "search_rank": None,
            }
        )
        for pid, p in data.players.items()
    }
    ledger.note(
        "players_index",
        "Sleeper /players/nfl",
        "assumed",
        "Names and positions come from today's index; its injury, depth-chart, and news fields "
        "are discarded, and teams come from the record at the time (see team_today).",
    )

    # -- the week's injury report ------------------------------------------------------------
    matcher = Matcher(players)
    items: list[NewsItem] = []
    reported_team: set[str] = set()
    rows = [
        r
        for r in data.injury_rows
        if str(r.get("week")) == str(week) and r.get("position") in FANTASY_POSITIONS
    ]
    for row in rows:
        raw = report_item(dict(row), decision, decision)
        outcome_ = matcher.match(raw)
        accepted = [m for m in outcome_.matches if m.confidence >= MIN_CONFIDENCE]
        if len(accepted) != 1:
            continue
        pid = accepted[0].player_id
        status = row.get("report_status") or ""
        player = players[pid]
        update: dict[str, object] = {}
        if status in DESIGNATIONS:
            update["injury_status"] = status
        if pid not in team_then and normalize_team(row.get("team")):
            update["team"] = normalize_team(row.get("team"))
            reported_team.add(pid)
        if update:
            players[pid] = player.model_copy(update=update)
        shown = dict(row)
        if blind:
            shown["full_name"] = blind_name(pid)
        raw_shown = report_item(shown, decision, decision)
        items.append(
            NewsItem(
                player_id=pid,
                source=raw_shown.source,
                url=raw_shown.url,
                published_at=decision,
                headline=raw_shown.headline,
                summary=raw_shown.summary,
                fetched_at=decision,
                confidence=accepted[0].confidence,
                match=accepted[0].method,
            )
        )
    ledger.note(
        "injury_report",
        "nflverse injury report",
        "assumed",
        "The week's final report. The file has no per-row timestamps, so this assumes it was "
        "final before the decision (the NFL publishes it Friday for Sunday games, Saturday for "
        "Monday) and wasn't revised afterwards.",
    )
    ledger.note(
        "no_ir",
        "nflverse injury report",
        "missing",
        "IR/PUP/suspension aren't on the weekly report, and past weeks' IR slots aren't "
        "recorded: those players are only kept out by having no projection.",
    )

    # -- projections -------------------------------------------------------------------------
    week_dir = data.projections_dir / f"week{week:02d}"
    if not week_dir.is_dir():
        raise NoReplay(f"no projections for week {week} (expected CSVs in {week_dir})")
    imported = import_projections_dir(week_dir, matcher, season=data.season, week=week)
    if not imported.items:
        raise NoReplay(f"no projections matched for week {week} ({week_dir})")
    ledger.note(
        "projections",
        "your projection CSVs",
        "not_guaranteed",
        "Supplied by you. The files carry no publication time, so the backtest can't check "
        "that each was published before its week's decision, or never revised afterwards.",
    )

    # -- spread: last season only ------------------------------------------------------------
    last_season = [a for a in data.prior_actuals if a.season < data.season]
    buckets = compute_distribution_params(last_season, data.league.scoring_settings)
    ledger.note(
        "spread",
        "nflverse player stats",
        "guaranteed",
        "Outcome spread is estimated from the previous season only.",
    )

    # -- rosters and lineups at decision time -------------------------------------------------
    finals = list(data.matchups.get(week, ()))
    mine = next((m for m in finals if m.roster_id == data.my_roster_id), None)
    if mine is None or mine.matchup_id is None:
        raise NoReplay(f"no matchup for your team in week {week}")
    previous = {m.roster_id: m.starters for m in data.matchups.get(week - 1, ())}
    txns = list(data.transactions.get(week, ()))
    slots = len(_slots(data.league))
    rosters, matchups, undone = [], [], 0
    for m in finals:
        roster_ids, moved = _roster_then(m.players, m.roster_id, txns, decision)
        undone += moved
        locked = {p for p in roster_ids if players.get(p, Player(player_id=p)).team in locked_teams}
        lineup = _lineup_then(previous.get(m.roster_id), m.starters, set(roster_ids), locked, slots)
        rosters.append(
            Roster(
                roster_id=m.roster_id,
                league_id=data.league.league_id,
                owner_id=f"roster-{m.roster_id}",
                players=roster_ids,
                starters=lineup,
            )
        )
        matchups.append(
            Matchup(
                roster_id=m.roster_id,
                matchup_id=m.matchup_id,
                starters=lineup,
                players=roster_ids,
            )
        )
    ledger.note(
        "rosters",
        "Sleeper transactions",
        "guaranteed",
        "Each roster is the week's final roster with every transaction timestamped after the "
        "decision undone.",
    )
    ledger.note(
        "moves_after_decision",
        "Sleeper transactions",
        "guaranteed",
        "Roster moves made after a decision time and undone for the replay.",
        count=undone,
    )
    ledger.note(
        "lineups_then",
        "Sleeper matchups",
        "assumed",
        "Lineups as set at decision time aren't recorded. Each team starts from its previous "
        "week's lineup (Sleeper carries lineups over), with locked players where they were "
        "actually started. The Scout then predicts the opponent by filling holes from their "
        "bench by projection.",
    )

    rostered = {p for r in rosters for p in r.players}
    today_team = [p for p in rostered if p not in team_then and players.get(p) is not None]
    ledger.note(
        "team_today",
        "Sleeper /players/nfl",
        "not_guaranteed",
        "Rostered player-weeks whose team came from today's index (no earlier stats row or "
        "injury-report entry that week): a player traded or signed since may be on the wrong "
        "team, and so on the wrong bye.",
        count=sum(1 for p in today_team if p not in reported_team),
    )

    if blind:
        players = {
            pid: p.model_copy(
                update={"full_name": blind_name(pid), "first_name": "Player", "last_name": None}
            )
            if p.position != "DEF"
            else p
            for pid, p in players.items()
        }
    return WeekInputs(
        week=week,
        decision_time=decision,
        players=players,
        rosters=rosters,
        matchups=matchups,
        projections=imported.items,
        projection_files=tuple(imported.files_ok),
        actuals=prior,
        injury_items=items,
        buckets=buckets,
        locked_teams=locked_teams,
    )


def outcome(data: SeasonData, week: int) -> WeekOutcome:
    finals = list(data.matchups.get(week, ()))
    mine = next(m for m in finals if m.roster_id == data.my_roster_id)
    theirs = next(
        (m for m in finals if m.matchup_id == mine.matchup_id and m.roster_id != mine.roster_id),
        None,
    )
    if theirs is None:
        raise NoReplay(f"no opponent in week {week}")
    return WeekOutcome(
        points=dict(mine.players_points),
        my_starters=tuple(mine.starters),
        my_points=float(mine.points),
        opponent_points=float(theirs.points),
    )


def empty(pid: str | None) -> bool:
    return pid is None or pid in EMPTY_SLOTS
