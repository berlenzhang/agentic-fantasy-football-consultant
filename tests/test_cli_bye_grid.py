"""`ffa bye-grid`: the grid, printed per league, from Sleeper and the schedule seams."""

from dataclasses import replace
from datetime import datetime
from typing import Any

import pytest
from typer.testing import CliRunner

import ffa.cli
from conftest import load_games
from ffa.cli import app
from ffa.data.schedule import EASTERN
from ffa.sleeper.models import League, NflState, Player, Roster

runner = CliRunner()
WEEK3 = [g for g in load_games() if g.week == 3]
GAMES = [
    replace(g, week=w, game_id=f"{g.game_id}-{w}")
    for w in range(3, 7)
    for g in WEEK3
    if not (w == 5 and "SF" in g.teams)
]


class Ctx:
    def __init__(self, **attrs: Any) -> None:
        self.__dict__.update(attrs)

    def __enter__(self) -> "Ctx":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture(autouse=True)
def seams(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.setenv("SLEEPER_USERNAME", "me")
    monkeypatch.setenv("SLEEPER_LEAGUE_IDS", "L1")
    monkeypatch.setenv("ROS_PROJECTIONS_DIR", str(tmp_path / "none"))
    players = {
        "rb": Player(player_id="rb", full_name="San Fran Back", position="RB", team="SF"),
        "wr": Player(
            player_id="wr", full_name="Hurt Receiver", position="WR", team="LAR", injury_status="IR"
        ),
    }
    league = League(
        league_id="L1",
        name="Grid League",
        season="2026",
        status="in_season",
        roster_positions=["RB", "WR", "BN"],
    )
    roster = Roster(roster_id=1, league_id="L1", owner_id="U1", players=["rb", "wr"])
    sleeper = Ctx(
        get_user=lambda _name: Ctx(user_id="U1"),
        get_players=lambda: players,
        get_nfl_state=lambda: NflState(season="2026", season_type="regular", week=3),
        get_league=lambda _lid: league,
        get_rosters=lambda _lid: [roster],
    )
    monkeypatch.setattr(ffa.cli, "sleeper_client", lambda *, refresh=False: sleeper)
    monkeypatch.setattr(
        ffa.cli, "schedule_source", lambda *, refresh=False: Ctx(fetch=lambda *, season: GAMES)
    )
    monkeypatch.setattr(ffa.cli, "_utcnow", lambda: datetime(2026, 9, 22, 12, tzinfo=EASTERN))


def test_the_grid_is_printed_per_league() -> None:
    result = runner.invoke(app, ["bye-grid"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "Grid League — from week 3"
    assert lines[1].split() == ["W3", "W4", "W5", "W6"]
    rb = next(line for line in lines if "San Fran Back" in line)
    assert rb[26:].split() == ["·", "·", "BYE", "·"]
    wr = next(line for line in lines if "Hurt Receiver" in line)
    assert wr[26:].split() == ["IR", "IR", "IR", "IR"]
    empty = next(line for line in lines if line.startswith("Empty slots"))
    assert empty[26:].split() == ["1", "1", "2", "1"]  # WR every week (IR); RB too on the bye
    assert "Pts short" not in result.output  # no ROS projections: flagged, not scored
