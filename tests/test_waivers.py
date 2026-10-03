"""sim.waivers: FAAB and priority state, bid tiers, candidates, and season/week valuation."""

import numpy as np
import pytest

from conftest import load_games
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import ProjectedStatLine, StatLine
from ffa.sim.waivers import (
    USAGE_SOURCE,
    BidTier,
    WaiverState,
    bid_tiers,
    build_options,
    fantasy_points,
    free_agents,
    injury_openings,
    merge_reasons,
    ros_leaders,
    season_model,
    trending_adds,
    usage_changes,
    usage_risers,
    waiver_state,
    week_model,
)
from ffa.sleeper.models import League, Player, Roster, TrendingPlayer

GAMES = load_games()  # 2026 weeks 3-4: every team plays both weeks
SLOTS = ["QB", "RB", "WR", "FLEX", "DEF"]


def league(**settings: object) -> League:
    return League(
        league_id="L",
        name="t",
        season="2026",
        status="in_season",
        roster_positions=[*SLOTS, "BN", "BN", "BN"],
        settings=settings,  # type: ignore[arg-type]
        scoring_settings={"rec_yd": 0.1, "rush_yd": 0.1, "pass_yd": 0.04},
    )


def p(pid: str, pos: str, team: str | None = "KC", **kw: object) -> Player:
    return Player(player_id=pid, full_name=f"Player {pid.upper()}", position=pos, team=team, **kw)  # type: ignore[arg-type]


PLAYERS = {
    "qb": p("qb", "QB", "BUF"),
    "rb": p("rb", "RB", "DET"),
    "wr": p("wr", "WR", "MIA"),
    "wr_weak": p("wr_weak", "WR", "NYJ"),
    "te_bench": p("te_bench", "TE", "LV"),
    "def": p("def", "DEF", "SEA"),
    "fa_wr": p("fa_wr", "WR", "CIN"),
    "fa_rb": p("fa_rb", "RB", "HOU", depth_chart_order=2),
    "fa_def": p("fa_def", "DEF", "PIT"),
    "hurt_rb": p("hurt_rb", "RB", "HOU", injury_status="IR", depth_chart_order=1),
    "their_wr": p("their_wr", "WR", "TB"),
    "cut": p("cut", "WR", None),
}
MINE = ["qb", "rb", "wr", "wr_weak", "te_bench", "def"]
ROSTERS = [
    Roster(roster_id=1, league_id="L", players=MINE, starters=["qb", "rb", "wr", "wr_weak", "def"]),
    Roster(roster_id=2, league_id="L", players=["their_wr", "hurt_rb"]),
]


def proj(pid: str, points: float = 0.0, *, own: float | None = None) -> ProjectedStatLine:
    return ProjectedStatLine(
        player_id=pid,
        season=2026,
        week=3,
        source="f.csv",
        stats=StatLine(rec_yd=points * 10),
        projected_points=own,
        match_confidence=1.0,
        match_method="exact",
    )


# -- state and bids -------------------------------------------------------------------------------


def test_faab_state_is_budget_minus_what_ive_spent() -> None:
    roster = Roster(roster_id=1, league_id="L", settings={"waiver_budget_used": 37})  # type: ignore[arg-type]
    state = waiver_state(
        league(waiver_type=2, waiver_budget=100, waiver_day_of_week=2), roster, "Wed 03:00"
    )
    assert (state.kind, state.budget, state.remaining) == ("faab", 100, 63)
    assert state.describe() == (
        "FAAB: $63 of $100 left. Waivers run: Wed 03:00; Sleeper's waiver_day_of_week is 2."
    )


def test_a_non_faab_league_tracks_waiver_priority() -> None:
    roster = Roster(roster_id=1, league_id="L", settings={"waiver_position": 4})  # type: ignore[arg-type]
    state = waiver_state(league(waiver_type=0, num_teams=12), roster, None)
    assert (state.kind, state.priority) == ("priority", 4)
    assert "Waiver priority: #4 of 12" in state.describe()
    assert "not set (WAIVER_RUN_TIME)" in state.describe()
    assert [t.name for t in bid_tiers(state)] == ["pass", "claim", "wait"]


def test_faab_tiers_are_code_computed_and_capped_at_what_i_have() -> None:
    full = WaiverState("faab", 100, 100, None, 12, None, None)
    assert [(t.name, t.low, t.high) for t in bid_tiers(full)] == [
        ("pass", None, None),
        ("minimum", 0, 1),
        ("low", 1, 5),
        ("medium", 5, 12),
        ("high", 12, 25),
        ("aggressive", 25, 50),
    ]
    broke = WaiverState("faab", 100, 8, None, 12, None, None)
    assert [(t.name, t.low, t.high) for t in bid_tiers(broke)] == [
        ("pass", None, None),
        ("minimum", 0, 1),
        ("low", 1, 5),
        ("medium", 5, 8),  # capped at the $8 left; high and aggressive aren't affordable
    ]
    assert BidTier("low", 3, 3).label == "low: $3"


# -- points and candidates -----------------------------------------------------------------------


def test_skill_players_are_scored_and_def_k_use_the_sources_points() -> None:
    points = fantasy_points(
        [proj("wr", 12.0), proj("def", own=8.5), proj("fa_def")], {"rec_yd": 0.1}, PLAYERS
    )
    assert points == {"wr": pytest.approx(12.0), "def": 8.5}  # fa_def: no proj_pts, skipped
    with pytest.raises(ValueError, match="two projections"):
        fantasy_points([proj("wr", 1), proj("wr", 2)], {}, PLAYERS)


def test_free_agents_are_teamed_unrostered_waiver_positions() -> None:
    assert free_agents(PLAYERS, ROSTERS) == {"fa_wr", "fa_rb", "fa_def"}


def test_each_candidate_source_cites_where_it_came_from() -> None:
    free = free_agents(PLAYERS, ROSTERS)
    ros = ros_leaders(free, {"fa_wr": 90.0, "fa_rb": 40.0}, PLAYERS, source="ros: r.csv")
    assert (
        ros["fa_wr"].detail.startswith("#1 free-agent WR") and ros["fa_wr"].source == "ros: r.csv"
    )
    trending = trending_adds(
        free,
        [
            TrendingPlayer(player_id="their_wr", count=9),
            TrendingPlayer(player_id="fa_def", count=5),
        ],
    )
    assert list(trending) == ["fa_def"]  # rostered players never trend onto the list
    injury = injury_openings(free, PLAYERS)
    assert list(injury) == ["fa_rb"] and "listed IR" in injury["fa_rb"].detail
    pool = merge_reasons(ros, trending, injury)
    assert [r.kind for r in pool["fa_rb"]] == ["ros_value", "injury_opening"]


def test_usage_risers_need_a_real_jump_in_targets_and_carries() -> None:
    def week(pid: str, n: int, tgt: float, att: float = 0.0) -> WeeklyActual:
        return WeeklyActual(pid, 2026, n, "WR", StatLine(rec_tgt=tgt, rush_att=att))

    rows = [
        *(week("fa_wr", n, t) for n, t in [(1, 2), (2, 3), (3, 9), (4, 10)]),
        *(week("fa_rb", n, 1, a) for n, a in [(1, 10), (2, 10), (3, 11), (4, 12)]),
    ]
    changes = usage_changes(rows)
    assert changes["fa_wr"].before == 2.5 and changes["fa_wr"].recent == 9.5
    risers = usage_risers({"fa_wr", "fa_rb"}, changes)
    assert list(risers) == ["fa_wr"] and risers["fa_wr"].source == USAGE_SOURCE


# -- valuation ----------------------------------------------------------------------------


ROS = {
    "qb": 40.0,
    "rb": 30.0,
    "wr": 28.0,
    "wr_weak": 6.0,
    "te_bench": 4.0,
    "def": 14.0,
    "fa_wr": 24.0,
}


def test_a_bye_counts_zero_and_the_season_sums_the_best_lineup_each_week() -> None:
    no_bills_week4 = [g for g in GAMES if not (g.week == 4 and "BUF" in g.teams)]
    model = season_model(ROS, PLAYERS, no_bills_week4, from_week=3, slots=SLOTS)
    assert model.weeks == (3, 4)
    assert model.plays["qb"] == {3} and model.rate["qb"] == 40.0  # all 40 in his one game
    assert model.rate["rb"] == 15.0  # 30 over two games
    week3 = 40 + 15 + 14 + 3 + 7  # QB, RB, WR (wr), FLEX (wr_weak 3 beats te_bench 2), DEF
    week4 = 0 + 15 + 14 + 3 + 7  # the QB is on bye
    assert model.points(MINE) == pytest.approx(week3 + week4)


def test_options_pair_adds_with_the_cheapest_drops_and_skip_what_gains_nothing() -> None:
    model = season_model(ROS, PLAYERS, GAMES, from_week=3, slots=SLOTS)
    pool = {"fa_wr": (), "fa_def": ()}  # fa_def has no ROS projection: worth nothing to add
    options = build_options(
        pool, MINE, players=PLAYERS, season=model, week=None, open_spots=0, droppable=MINE
    )
    assert {o.add for o in options} == {"fa_wr"}
    best = options[0]
    # fa_wr (12 a game) replaces wr_weak (3) at FLEX for two weeks: +18
    assert best.drop == "te_bench"
    assert best.season_gain == pytest.approx(18.0)
    assert [o.option_id for o in options] == list(range(len(options)))


def test_an_open_roster_spot_means_no_drop() -> None:
    model = season_model(ROS, PLAYERS, GAMES, from_week=3, slots=SLOTS)
    [option] = build_options(
        {"fa_wr": ()}, MINE, players=PLAYERS, season=model, week=None, open_spots=1, droppable=MINE
    )
    assert option.drop is None and option.season_gain == pytest.approx(18.0)


def test_streaming_and_win_probability_come_from_this_weeks_model() -> None:
    week_points = {
        "qb": 20.0,
        "rb": 15.0,
        "wr": 14.0,
        "wr_weak": 3.0,
        "te_bench": 2.0,
        "def": 5.0,
        "fa_def": 11.0,
        "their_wr": 60.0,
    }
    model = week_model(
        [*MINE, "fa_def"],
        players=PLAYERS,
        points=week_points,
        residuals={"qb": (-15.0, 0.0, 15.0), "their_wr": (-20.0, 0.0, 20.0)},
        unavailable=set(),
        opponent=["their_wr"],
        slots=SLOTS,
        n=4_000,
        rng=np.random.default_rng(0),
    )
    [stream] = build_options(
        {},
        MINE,
        players=PLAYERS,
        season=None,
        week=model,
        open_spots=0,
        droppable=MINE,
        streamers=["fa_def"],
        week_source="projections: w.csv",
    )
    assert (stream.kind, stream.add, stream.drop) == ("stream", "fa_def", "def")
    assert stream.week_gain == pytest.approx(6.0)
    assert stream.win_before is not None and stream.win_after is not None
    assert stream.win_after > stream.win_before  # same draws: the gap is the lineup, not noise
    assert "the source's own points" in stream.reasons[0].detail
    assert stream.reasons[0].source == "projections: w.csv"


def test_nothing_to_value_means_no_options() -> None:
    assert (
        build_options(
            {"fa_wr": ()},
            MINE,
            players=PLAYERS,
            season=None,
            week=None,
            open_spots=0,
            droppable=MINE,
        )
        == []
    )


def test_run_time_setting_is_per_league_with_a_default() -> None:
    from ffa.config import Settings

    s = Settings(_env_file=None, waiver_run_time="Wed 03:00, L2=Thu 00:00")  # type: ignore[call-arg]
    assert s.waiver_run_time_for("L1") == "Wed 03:00"
    assert s.waiver_run_time_for("L2") == "Thu 00:00"
    assert Settings(_env_file=None).waiver_run_time_for("L1") is None  # type: ignore[call-arg]
