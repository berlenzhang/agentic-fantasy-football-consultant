"""sim.scout: the opponent's predicted lineup, the risk posture, and the ranked candidates."""

import numpy as np
import pytest

from conftest import LineupScenario
from ffa.config import Settings
from ffa.data.projections import ProjectedStatLine, StatLine
from ffa.sim.lineup import is_legal_lineup
from ffa.sim.scout import (
    EvaluatedLineup,
    ScoutConfig,
    ScoutError,
    ScoutReport,
    close_calls,
    projected_points,
    residuals_by_player,
    risk_posture,
    scout_matchup,
    unavailable_players,
)
from ffa.sim.variance import BucketDistribution
from ffa.sleeper.models import League, Matchup, Player, Roster


def scout(s: LineupScenario, **overrides: object) -> ScoutReport:
    kwargs: dict[str, object] = {
        "league": s.league,
        "week": s.week,
        "matchups": s.matchups,
        "my_roster_id": s.my_roster_id,
        "players": s.players,
        "points": s.points,
        "residuals": s.residuals,
        "unavailable": {"o_rb2"},  # the fixture's one "Out" player
        "rng": np.random.default_rng(7),
        "n": 5_000,
    }
    return scout_matchup(**{**kwargs, **overrides})  # type: ignore[arg-type]


# -- posture -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("win_probability", "posture"),
    [
        (0.90, "floor"),
        (0.651, "floor"),
        (0.65, "ev"),
        (0.50, "ev"),
        (0.40, "ev"),
        (0.39, "ceiling"),
    ],
)
def test_posture_follows_the_default_thresholds(win_probability: float, posture: str) -> None:
    assert risk_posture(win_probability, ScoutConfig()) == posture


def test_posture_thresholds_are_configurable() -> None:
    config = ScoutConfig(favorite_threshold=0.55, underdog_threshold=0.45)
    assert risk_posture(0.56, config) == "floor"
    assert risk_posture(0.44, config) == "ceiling"
    assert risk_posture(0.50, config) == "ev"


def test_thresholds_come_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOUT_FAVORITE_THRESHOLD", "0.7")
    monkeypatch.setenv("SCOUT_UNDERDOG_THRESHOLD", "0.3")
    monkeypatch.setenv("LINEUP_CANDIDATES", "3")
    config = ScoutConfig.from_settings(Settings())
    assert (config.favorite_threshold, config.underdog_threshold) == (0.7, 0.3)
    assert config.n_candidates == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"favorite_threshold": 0.4, "underdog_threshold": 0.6},
        {"favorite_threshold": 1.2},
        {"toss_up_gap": 0.1, "close_call_gap": 0.05},
        {"n_candidates": 0},
    ],
)
def test_inconsistent_config_is_refused(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ScoutConfig(**kwargs)  # type: ignore[arg-type]


# -- the opponent --------------------------------------------------------------------------


def test_opponents_holes_are_filled_from_their_bench(lineup_scenario: LineupScenario) -> None:
    report = scout(lineup_scenario)
    assert report.opponent_roster_id == 2
    opponent = {a.player_id for a in report.opponent_lineup}
    # o_rb2 is Out and the FLEX was left empty ("0"): their best bench options step in
    assert "o_rb2" not in opponent
    assert set(report.opponent_substitutions) == {"o_rb3", "o_wr3"}
    # everyone they did set, and can play, is kept as set; the bye-week WR never starts
    assert {"o_qb", "o_rb1", "o_wr1", "o_wr2", "o_te", "DAL"} <= opponent
    assert "o_wr4" not in opponent
    assert report.opponent_expected_points == pytest.approx(20 + 18 + 10 + 15 + 13 + 8 + 11)


def test_an_opponent_starter_with_no_projection_is_predicted_out(
    lineup_scenario: LineupScenario,
) -> None:
    theirs = lineup_scenario.matchups[1]
    starters = ["o_qb", "o_rb1", "o_rb3", "o_wr1", "o_wr4", "o_te", "o_wr2", "DAL"]
    matchups = [
        lineup_scenario.matchups[0],
        theirs.model_copy(update={"starters": starters}),
    ]
    report = scout(lineup_scenario, matchups=matchups)
    assert "o_wr4" not in {a.player_id for a in report.opponent_lineup}
    assert "o_wr4" in report.unprojected
    assert "o_wr3" in report.opponent_substitutions


def test_the_right_pair_is_found_among_several_matchups(lineup_scenario: LineupScenario) -> None:
    report = scout(lineup_scenario, my_roster_id=3)
    assert report.opponent_roster_id == 4


def test_a_bye_week_or_missing_roster_is_an_error(lineup_scenario: LineupScenario) -> None:
    mine = lineup_scenario.matchups[0].model_copy(update={"matchup_id": None})
    with pytest.raises(ScoutError, match="no opponent"):
        scout(lineup_scenario, matchups=[mine, *lineup_scenario.matchups[1:]])
    with pytest.raises(ScoutError, match="no matchup entry"):
        scout(lineup_scenario, my_roster_id=99)


def test_starters_that_dont_line_up_with_the_slots_are_an_error(
    lineup_scenario: LineupScenario,
) -> None:
    mine = lineup_scenario.matchups[0].model_copy(update={"starters": ["m_qb1"]})
    with pytest.raises(ScoutError, match="starting slots"):
        scout(lineup_scenario, matchups=[mine, *lineup_scenario.matchups[1:]])


# -- my candidates -------------------------------------------------------------------------


def test_candidates_are_legal_distinct_and_led_by_the_ev_optimum(
    lineup_scenario: LineupScenario,
) -> None:
    config = ScoutConfig(favorite_threshold=0.99, underdog_threshold=0.01)  # force "ev"
    report = scout(lineup_scenario, config=config)
    assert report.posture == "ev"
    assert [c.candidate_id for c in report.candidates] == list(range(5))
    assert report.top.expected_points == pytest.approx(22 + 17 + 13 + 16 + 14 + 9.5 + 11.5)
    assert len({c.starters for c in report.candidates}) == len(report.candidates)
    slots = lineup_scenario.league.starter_slots
    for candidate in report.candidates:
        positions = {p: report.positions[p] for p in candidate.starters}
        assert is_legal_lineup(positions, slots)
        # the defense has no projection to judge it by: kept exactly where it was set
        assert ("DEF", "SF") in {(a.slot, a.player_id) for a in candidate.assignments}
        assert "m_wr5" not in candidate.starters  # bye week: no projection, never started
    expected = [c.expected_points for c in report.candidates]
    assert expected == sorted(expected, reverse=True)


def test_unprojected_and_unmodeled_players_are_reported(lineup_scenario: LineupScenario) -> None:
    report = scout(lineup_scenario)
    assert "m_wr5" in report.unprojected
    assert set(report.unmodeled) == {"SF", "DAL"}


def test_the_current_lineup_is_matched_to_its_candidate(lineup_scenario: LineupScenario) -> None:
    report = scout(lineup_scenario)
    assert report.current.starters == report.top.starters
    assert report.current_candidate_id == 0
    assert report.current.win_probability == report.top.win_probability  # same draws


def test_an_unavailable_starter_scores_zero_and_is_never_a_candidate(
    lineup_scenario: LineupScenario,
) -> None:
    report = scout(lineup_scenario, unavailable={"m_wr2", "o_rb2"})
    assert all("m_wr2" not in c.starters for c in report.candidates)
    assert "m_wr2" in report.current.starters  # still set in Sleeper...
    assert report.current_candidate_id is None
    assert report.current.expected_points == pytest.approx(103.0 - 14.0)  # ...but counts zero
    assert report.current.win_probability < report.top.win_probability


def test_cover_adds_the_best_lineup_that_acts_on_the_news(lineup_scenario: LineupScenario) -> None:
    config = ScoutConfig(n_candidates=2)
    plain = scout(lineup_scenario, config=config)
    assert all("m_wr2" in c.starters for c in plain.candidates)

    covered = scout(lineup_scenario, config=config, cover={"m_wr2"})
    benching = [c for c in covered.candidates if "m_wr2" not in c.starters]
    assert len(benching) == 1
    assert [c.candidate_id for c in covered.candidates] == [0, 1, 2]  # still in rank order
    assert covered.candidates[:2] == plain.candidates[:2]  # same seed, same draws


def test_the_same_seed_gives_the_same_report(lineup_scenario: LineupScenario) -> None:
    assert scout(lineup_scenario) == scout(lineup_scenario)


def _one_slot_league(my_players: list[str], opponent_mean: float) -> dict[str, object]:
    league = League(
        league_id="1", name="t", season="2026", status="in_season", roster_positions=["FLEX", "BN"]
    )
    players = {
        "safe": Player(player_id="safe", position="WR", team="KC"),
        "risky": Player(player_id="risky", position="WR", team="KC"),
        "opp": Player(player_id="opp", position="WR", team="KC"),
    }
    matchups = [
        Matchup(roster_id=1, matchup_id=1, starters=["safe"], players=my_players),
        Matchup(roster_id=2, matchup_id=1, starters=["opp"], players=["opp"]),
    ]
    return {
        "league": league,
        "week": 1,
        "matchups": matchups,
        "my_roster_id": 1,
        "players": players,
        "points": {"safe": 20.0, "risky": 19.0, "opp": opponent_mean},
        "residuals": {
            "safe": (-1.0, 0.0, 1.0),
            "risky": (-15.0, -8.0, 0.0, 8.0, 25.0),
            "opp": (-10.0, 0.0, 10.0),
        },
        "n": 20_000,
        "rng": np.random.default_rng(3),
    }


@pytest.mark.parametrize(
    ("opponent_mean", "posture", "first"),
    [(5.0, "floor", "safe"), (40.0, "ceiling", "risky"), (20.0, "ev", "safe")],
)
def test_posture_decides_which_lineup_ranks_first(
    opponent_mean: float, posture: str, first: str
) -> None:
    report = scout_matchup(**_one_slot_league(["safe", "risky"], opponent_mean))  # type: ignore[arg-type]
    assert report.posture == posture
    assert report.top.starters == {first}


# -- close calls ---------------------------------------------------------------------------


def _evaluated(candidate_id: int, win_probability: float) -> EvaluatedLineup:
    return EvaluatedLineup(candidate_id, (), 0.0, win_probability, 0.0, 0.0)


def test_close_calls_say_plainly_when_it_is_a_toss_up() -> None:
    candidates = [
        _evaluated(0, 0.55),
        _evaluated(1, 0.54),
        _evaluated(2, 0.52),
        _evaluated(3, 0.40),
    ]
    calls = close_calls(candidates, ScoutConfig())
    assert [(c.candidate_id, c.confidence) for c in calls] == [(1, "toss_up"), (2, "close")]
    assert calls[0].note.startswith("Toss-up:")
    assert "55.0% vs 54.0%" in calls[0].note
    assert calls[0].win_probability_gap == pytest.approx(0.01)


# -- inputs --------------------------------------------------------------------------------


def _projection(player_id: str, **stats: float) -> ProjectedStatLine:
    return ProjectedStatLine(
        player_id=player_id,
        season=2026,
        week=3,
        source="test.csv",
        stats=StatLine(**stats),
        match_confidence=1.0,
        match_method="exact",
    )


def test_projected_points_apply_the_leagues_scoring() -> None:
    players = {"te": Player(player_id="te", position="TE", team="KC")}
    points = projected_points(
        [_projection("te", rec=5, rec_yd=50)],
        {"rec": 1.0, "rec_yd": 0.1, "bonus_rec_te": 0.5},
        players,
    )
    assert points == {"te": pytest.approx(5 + 5 + 2.5)}


def test_two_projections_for_one_player_are_refused() -> None:
    with pytest.raises(ScoutError, match="two projections"):
        projected_points([_projection("a", rec=1), _projection("a", rec=2)], {"rec": 1.0}, {})


def test_residuals_follow_projection_rank_tiers_and_fall_back() -> None:
    def bucket(position: str, tier: str, role: str | None, pool: list[float]) -> BucketDistribution:
        return BucketDistribution(position, tier, role, len(pool), {"residuals": pool})

    buckets = [
        bucket("RB", "RB1", "receiving", [1.0]),
        bucket("RB", "RB1", "early_down", [2.0]),
        bucket("RB", "ALL", None, [9.0]),
    ]
    players = {f"rb{i}": Player(player_id=f"rb{i}", position="RB", team="KC") for i in range(1, 15)}
    points = {f"rb{i}": 30.0 - i for i in range(1, 15)}  # rb1 ranks first, rb14 last
    residuals = residuals_by_player(points, players, buckets)
    assert sorted(residuals["rb1"]) == [1.0, 2.0]  # RB1 tier: role unknown, both roles pooled
    assert residuals["rb13"] == (9.0,)  # RB2 tier has no bucket: the position's pooled one
    assert residuals_by_player(points, players, []) == {p: () for p in points}


def test_unavailable_players_come_from_sleepers_own_statuses() -> None:
    players = {
        "out": Player(player_id="out", position="RB", team="KC", injury_status="Out"),
        "sus": Player(player_id="sus", position="RB", team="KC", injury_status="Sus"),
        "q": Player(player_id="q", position="RB", team="KC", injury_status="Questionable"),
        "cut": Player(player_id="cut", position="RB", team=None),
        "ir": Player(player_id="ir", position="RB", team="KC"),
        "ok": Player(player_id="ok", position="RB", team="KC"),
    }
    roster = Roster(
        roster_id=1, league_id="1", players=list(players), reserve=["ir"], starters=["ok"]
    )
    assert unavailable_players(players, [roster]) == {"out", "sus", "cut", "ir"}


def test_locked_players_stay_exactly_where_they_are(lineup_scenario: LineupScenario) -> None:
    # m_wr2 is starting and his game has kicked off; m_wr4 is on the bench and his has too
    report = scout(lineup_scenario, locked={"m_wr2", "m_wr4"}, cover={"m_wr2", "m_wr4"})
    for candidate in report.candidates:
        assert ("WR", "m_wr2") in {(a.slot, a.player_id) for a in candidate.assignments}
        assert "m_wr4" not in candidate.starters
