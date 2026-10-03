"""sim.audit: each deterministic check, its facts, and the fixes it offers."""

from dataclasses import replace
from typing import Any

import pytest

from conftest import load_games
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import StatLine
from ffa.sim.audit import (
    AuditContext,
    Fixer,
    audit,
    games_missed,
    injury_risks,
    missing_handcuffs,
    points_allowed_ranks,
    thin_positions,
    tough_schedules,
    typical_starters,
    usage_declines,
)
from ffa.sim.byes import build_grid
from ffa.sim.waivers import UsageChange, free_agents, season_model
from ffa.sleeper.models import Player, Roster

WEEK3 = [g for g in load_games() if g.week == 3]
GAMES = [replace(g, week=w, game_id=f"{g.game_id}-{w}") for w in range(3, 9) for g in WEEK3]
SLOTS = ["QB", "RB", "RB", "WR", "FLEX"]


def p(pid: str, pos: str, team: str, **kw: Any) -> Player:
    return Player(player_id=pid, full_name=f"P {pid}", position=pos, team=team, **kw)


PLAYERS = {
    "qb": p("qb", "QB", "KC", years_exp=5),
    "rb1": p("rb1", "RB", "SF", depth_chart_order=1, years_exp=4),
    "rb2": p("rb2", "RB", "DET", years_exp=2),
    "wr1": p("wr1", "WR", "LAR", years_exp=3),
    "wr2": p("wr2", "WR", "CIN", years_exp=3),
    "sf_rb2": p("sf_rb2", "RB", "SF", depth_chart_order=2),  # rb1's handcuff, a free agent
    "fa_rb": p("fa_rb", "RB", "TEN"),
    "fa_wr": p("fa_wr", "WR", "TB"),
    "rival_rb": p("rival_rb", "RB", "ATL"),
}
ROS = {  # points a game x 6 games (weeks 3-8)
    "qb": 20 * 6,
    "rb1": 15 * 6,
    "rb2": 10 * 6,
    "wr1": 14 * 6,
    "wr2": 8 * 6,
    "sf_rb2": 4 * 6,
    "fa_rb": 9 * 6,
    "fa_wr": 9 * 6,
    "rival_rb": 13 * 6,
}
MINE = ["qb", "rb1", "rb2", "wr1", "wr2"]
ROSTERS = [
    Roster(roster_id=1, league_id="L", owner_id="U1", players=MINE),
    Roster(roster_id=2, league_id="L", owner_id="U2", players=["rival_rb"]),
]


def ctx(**overrides: Any) -> AuditContext:
    players = overrides.pop("players", PLAYERS)
    rosters = overrides.pop("rosters", ROSTERS)
    base: dict[str, Any] = dict(
        roster=[pid for r in rosters if r.roster_id == 1 for pid in r.players],
        rosters=rosters,
        my_roster_id=1,
        players=players,
        slots=SLOTS,
        season=season_model(ROS, players, GAMES, from_week=3, slots=SLOTS),
        free_agents=free_agents(players, rosters),
        team_names={2: "Rival Two"},
        tendencies={2: {"trades": 3, "activity": "high"}},
        ros_source="rest-of-season projections: ros.csv",
    )
    return AuditContext(**{**base, **overrides})


def test_thin_and_below_replacement_offer_valued_waiver_and_trade_fixes() -> None:
    c = ctx()
    starters = typical_starters(c)
    assert set(starters) == {"qb", "rb1", "rb2", "wr1", "wr2"}
    found = {f.kind: f for f in thin_positions(c, Fixer(c), starters)}
    thin_wr = next(f for f in thin_positions(c, Fixer(c), starters) if f.position == "WR")
    assert thin_wr.headline.startswith("Thin at WR: 1 above replacement for 1 starting slot")
    assert "Replacement level: P fa_wr (WR, TB) at 9.0 a game" in thin_wr.facts
    below = found["below_replacement"]  # wr2 (8) starts at FLEX below fa_wr (9)
    assert below.players == ("wr2",)
    kinds = [f.kind for f in below.fixes]
    assert kinds[0] == "waiver_add" and kinds[-1] == "monitor"
    rb = next(f for f in thin_positions(c, Fixer(c), starters) if f.position == "RB")
    trade = next(f for f in rb.fixes if f.kind == "trade_target")
    assert trade.add == "rival_rb" and trade.owner == "Rival Two"
    assert "(3 trades this season, high activity)" in trade.detail
    assert "before what you'd send back" in trade.detail
    assert trade.season_gain is not None and trade.season_gain > 0


def test_games_missed_counts_last_season_and_this_one() -> None:
    player = PLAYERS["rb1"]
    this_season = [WeeklyActual("rb1", 2026, 3, "RB", StatLine())]
    last_season = [WeeklyActual("rb1", 2025, w, "RB", StatLine()) for w in range(1, 10)]
    missed, window = games_missed("rb1", player, this_season, last_season, GAMES, current_week=6)
    assert (missed, window) == ((17 - 9) + (3 - 1), 17 + 3)
    rookie = p("r", "RB", "SF", years_exp=0)
    assert games_missed("r", rookie, [], [], GAMES, current_week=6) == (3, 3)


def test_an_injury_risk_needs_missed_time_and_no_real_backup() -> None:
    c = ctx()
    starters = typical_starters(c)
    healthy = [WeeklyActual(pid, 2025, w, "RB", StatLine()) for pid in MINE for w in range(1, 18)]
    [risk] = injury_risks(c, Fixer(c), starters, [], healthy[17:], GAMES, current_week=3)
    assert risk.players == ("qb",) and "no stat line in 17 of his last 17" in risk.facts[0]
    covered = injury_risks(c, Fixer(c), starters, [], healthy, GAMES, current_week=3)
    assert covered == []


def test_usage_down_flags_a_starter_losing_his_role() -> None:
    c = ctx()
    changes = {"wr1": UsageChange(recent=3.0, before=9.0), "rb2": UsageChange(11.0, 12.0)}
    [finding] = usage_declines(c, Fixer(c), typical_starters(c), changes)
    assert finding.players == ("wr1",) and "3.0 a game" in finding.facts[0]


def test_a_missing_handcuff_names_him_wherever_he_is() -> None:
    c = ctx()
    [finding] = missing_handcuffs(c, Fixer(c), typical_starters(c))
    assert finding.headline == "No handcuff for P rb1 (RB, SF)"
    assert "P sf_rb2 (RB, SF), a free agent" in finding.facts[0]
    assert finding.fixes[0].kind == "waiver_add" and finding.fixes[0].add == "sf_rb2"
    owned = [ROSTERS[0], ROSTERS[1].model_copy(update={"players": ["rival_rb", "sf_rb2"]})]
    [rival] = missing_handcuffs(ctx(rosters=owned), Fixer(ctx(rosters=owned)), ["rb1"])
    assert rival.fixes[0].kind == "trade_target" and rival.fixes[0].owner == "Rival Two"
    mine = [ROSTERS[0].model_copy(update={"players": [*MINE, "sf_rb2"]}), ROSTERS[1]]
    assert missing_handcuffs(ctx(rosters=mine), Fixer(ctx(rosters=mine)), ["rb1"]) == []


def actual(pid: str, week: int, pos: str, opp: str, yards: float) -> WeeklyActual:
    return WeeklyActual(pid, 2026, week, pos, StatLine(rec_yd=yards), team="X", opponent=opp)


def test_schedule_strength_ranks_defenses_by_points_allowed() -> None:
    rows = [
        actual(f"x{w}{opp}", w, "WR", opp, yards)
        for w in (1, 2, 3)
        for opp, yards in (("DEN", 40.0), ("NYG", 400.0), ("TB", 200.0))
    ]
    ranks, weeks = points_allowed_ranks(rows, {"rec_yd": 0.1})
    assert weeks == 3 and ranks[("NYG", "WR")] == 1 and ranks[("DEN", "WR")] == 3
    assert points_allowed_ranks(rows[:6], {"rec_yd": 0.1})[1] == 2


def test_a_tough_remaining_schedule_is_flagged_once_there_is_data() -> None:
    c = ctx()
    # LAR (wr1) plays DEN every week of this fixture; DEN allows the least to WRs
    teams = sorted({t for g in WEEK3 for t in g.teams} - {"DEN"})
    rows = [actual(f"x{w}{t}", w, "WR", t, 300.0) for w in (1, 2, 3) for t in teams]
    rows += [actual(f"x{w}DEN", w, "WR", "DEN", 10.0) for w in (1, 2, 3)]
    [finding] = tough_schedules(c, Fixer(c), ["wr1"], rows, GAMES, 3, {"rec_yd": 0.1})
    assert finding.players == ("wr1",) and "rank 32 of 32 on average" in finding.facts[0]
    assert tough_schedules(c, Fixer(c), ["wr1"], rows[:60], GAMES, 3, {"rec_yd": 0.1}) == []


def test_the_audit_folds_in_bye_weeks_and_numbers_findings_by_impact() -> None:
    games = [g for g in GAMES if not (g.week == 5 and g.teams & {"SF", "DET"})]
    c = ctx(season=season_model(ROS, PLAYERS, games, from_week=3, slots=SLOTS))
    grid = build_grid(c.roster, PLAYERS, games, SLOTS, current_week=3, rates=c.season.rate)
    findings = audit(
        c,
        actuals=[],
        previous=[],
        usage={},
        games=games,
        current_week=3,
        scoring={"rec_yd": 0.1},
        grid=grid,
    )
    assert [f.finding_id for f in findings] == list(range(len(findings)))
    assert any(f.kind == "bye_week" and f.headline == "Week 5 is short-handed" for f in findings)
    impacts = [f.impact for f in findings]
    assert impacts == sorted(impacts, reverse=True)
    assert pytest.approx(max(impacts)) == findings[0].impact
