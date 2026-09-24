"""sim.byes: the week-by-week grid, points short of full strength, flags, and fix options."""

from dataclasses import replace

import numpy as np
import pytest

from conftest import load_games
from ffa.data.schedule import Game
from ffa.jobs.bye_view import render_grid
from ffa.sim.byes import (
    build_grid,
    fix_options,
    needed_positions,
    team_weeks,
    week_win_probabilities,
)
from ffa.sleeper.models import Player

WEEK3 = [g for g in load_games() if g.week == 3]
SLOTS = ["QB", "RB", "WR", "FLEX"]


def season(byes: dict[int, set[str]], weeks: range = range(3, 9)) -> list[Game]:
    """The real week-3 slate copied into ``weeks``, minus the games of teams on bye."""
    return [
        replace(g, week=w, game_id=f"{g.game_id}-{w}")
        for w in weeks
        for g in WEEK3
        if not g.teams & byes.get(w, set())
    ]


def p(pid: str, pos: str, team: str | None, status: str | None = None) -> Player:
    return Player(
        player_id=pid, full_name=f"Player {pid}", position=pos, team=team, injury_status=status
    )


PLAYERS = {
    "qb": p("qb", "QB", "KC"),
    "rb1": p("rb1", "RB", "SF"),
    "rb2": p("rb2", "RB", "DET"),
    "wr1": p("wr1", "WR", "LAR"),
    "wr2": p("wr2", "WR", "CIN"),
    "ir": p("ir", "WR", "BUF", "IR"),
    "out": p("out", "RB", "NO", "Out"),  # NO plays LV: a NO bye touches nobody else here
    "q": p("q", "WR", "SEA", "Questionable"),
    "cut": p("cut", "WR", None),
    "fa_rb": p("fa_rb", "RB", "TEN"),
}
ROSTER = ["qb", "rb1", "rb2", "wr1", "wr2", "ir", "out", "q", "cut"]
RATES = {
    "qb": 20.0,
    "rb1": 15.0,
    "rb2": 9.0,
    "wr1": 14.0,
    "wr2": 11.0,
    "ir": 16.0,
    "out": 12.0,
    "q": 8.0,
    "fa_rb": 10.0,
}


def grid(byes: dict[int, set[str]], rates: dict[str, float] | None = RATES):  # type: ignore[no-untyped-def]
    return build_grid(ROSTER, PLAYERS, season(byes), SLOTS, current_week=3, rates=rates)


def test_cells_follow_the_schedule_and_the_stated_injury_rule() -> None:
    g = grid({5: {"SF"}})
    week3, week4, week5 = g.row(3), g.row(4), g.row(5)
    assert week5.cells["rb1"].status == "bye" and week4.cells["rb1"].status == "ok"
    # IR: out for the whole grid; Out: this week only; Questionable: marked this week only
    assert {r.cells["ir"].status for r in g.rows} == {"out"}
    assert (week3.cells["out"].status, week4.cells["out"].status) == ("out", "ok")
    assert (week3.cells["q"].status, week4.cells["q"].status) == ("flagged", "ok")
    assert week3.cells["cut"].status == "no_team"
    assert [r.week for r in g.rows] == [3, 4, 5, 6, 7, 8]


def test_points_short_of_full_strength_and_viable_starters() -> None:
    g = grid({5: {"SF"}})
    week4, week5 = g.row(4), g.row(5)
    # full strength: qb (20), rb1 (15) at RB, ir (16) at WR, wr1 (14) at FLEX
    assert week4.full_points == pytest.approx(20 + 15 + 16 + 14)
    # week 4: ir is still out; wr1 (14) takes WR and out (12, back from Out) takes FLEX
    assert week4.actual_points == pytest.approx(20 + 15 + 14 + 12)
    assert week4.points_lost == pytest.approx(4.0)
    # week 5: rb1 on bye too; out (12) moves to RB and wr2 (11) takes FLEX
    assert week5.points_lost == pytest.approx(65 - (20 + 12 + 14 + 11))
    assert week5.viable["RB"] == 2 and week5.viable["FLEX"] == 5
    assert week5.missing == ("rb1", "ir")


def test_empty_slots_and_overlapping_byes_are_problems() -> None:
    g = grid({6: {"SF", "DET", "NO"}})  # every RB off in week 6
    week6 = g.row(6)
    assert week6.empty_slots == ("RB",)
    assert week6.overlap == ("rb1",) or week6.overlap == ()
    two = grid({6: {"SF", "LAR"}}).row(6)  # rb1 and wr1: two full-strength starters together
    assert two.overlap == ("rb1", "wr1")
    assert week6.is_problem()
    # week 7 is short of full strength only by the IR player every week shares: not a problem
    week7 = g.row(7)
    assert week7.points_lost == pytest.approx(4.0) and week7.week_cost == pytest.approx(0.0)
    assert not week7.is_problem()


def test_a_bye_on_an_injured_player_is_flagged() -> None:
    assert grid({7: {"BUF"}}).row(7).injured_byes == ("ir",)


def test_without_projections_the_grid_still_flags_byes() -> None:
    week6 = grid({6: {"SF", "DET", "NO"}}, rates=None).row(6)
    assert week6.points_lost is None and week6.empty_slots == ("RB",) and week6.is_problem()


def test_fix_options_are_code_built_and_only_offered_when_possible() -> None:
    games = season({6: {"SF", "DET", "NO"}})
    row = build_grid(ROSTER, PLAYERS, games, SLOTS, current_week=3, rates=RATES).row(6)
    needed = needed_positions(row, {pid: pl.position or "?" for pid, pl in PLAYERS.items()})
    assert needed[0] == "RB"
    plays = team_weeks(games, [6])
    options = fix_options(
        row,
        current_week=3,
        trade_deadline_week=10,
        needed=needed,
        free_agents=["fa_rb"],
        players=PLAYERS,
        rates=RATES,
        plays=plays,
    )
    assert [o.kind for o in options] == [
        "stash_now",
        "add_week_before",
        "trade_before_deadline",
        "accept",
    ]
    assert options[0].player == "fa_rb" and "plays week 6" in options[0].detail
    late = fix_options(
        row,
        current_week=5,
        trade_deadline_week=4,
        needed=needed,
        free_agents=[],
        players=PLAYERS,
        rates=RATES,
        plays=plays,
    )
    assert [o.kind for o in late] == ["accept"]  # no free agent, no time, past the deadline


def test_win_probability_drops_when_starters_are_on_bye() -> None:
    games = season({6: {"SF", "DET", "NO"}})
    g = build_grid(ROSTER, PLAYERS, games, SLOTS, current_week=3, rates=RATES)
    opponent = {
        "o1": p("o1", "QB", "PHI"),
        "o2": p("o2", "RB", "ATL"),
        "o3": p("o3", "WR", "GB"),
        "o4": p("o4", "WR", "TB"),
    }
    rates = {**RATES, "o1": 20.0, "o2": 15.0, "o3": 14.0, "o4": 12.0}  # an even matchup
    positions = {pid: pl.position or "?" for pid, pl in {**PLAYERS, **opponent}.items()}
    full, actual = week_win_probabilities(
        g.row(6),
        roster=ROSTER,
        opponent=list(opponent),
        opponent_cells={o: g.row(6).cells["qb"] for o in opponent},  # all playing
        positions=positions,
        rates=rates,
        residuals={pid: (-8.0, 0.0, 8.0) for pid in rates},
        slots=SLOTS,
        n=4_000,
        rng=np.random.default_rng(1),
    )
    assert full > actual


def test_the_rendered_grid_marks_every_state() -> None:
    text = render_grid(grid({6: {"SF", "LAR"}, 7: {"BUF"}}), PLAYERS)
    header, *rows = text.splitlines()
    assert header.split() == ["W3", "W4", "W5", "W6", "W7", "W8"]
    by_name = {line[:26].strip(): line[26:].split() for line in rows if line[:4].strip()}
    assert by_name["RB  Player rb1"][3] == "BYE"
    assert by_name["WR  Player ir"][0] == "IR"
    assert by_name["WR  Player q"][:2] == ["Q", "·"]
    assert by_name["WR  Player cut"][0] == "FA"
    assert "ov2" in text and "inj" in text
