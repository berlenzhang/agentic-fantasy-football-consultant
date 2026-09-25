"""sim.trades: untouchables, needs and surplus, partners, and scored proposals."""

from dataclasses import replace
from typing import Any

import numpy as np

from conftest import load_games
from ffa.data.fantasycalc import TradeValue
from ffa.sim.trades import (
    complementarity,
    generate_proposals,
    resolve_untouchables,
    starter_lines,
    team_profiles,
)
from ffa.sim.waivers import season_model, week_model
from ffa.sleeper.models import Player, Roster

WEEK3 = [g for g in load_games() if g.week == 3]
GAMES = [replace(g, week=w, game_id=f"{g.game_id}-{w}") for w in range(3, 9) for g in WEEK3]
SLOTS = ["QB", "RB", "WR"]

# (id, position, team, rate a game, FantasyCalc value)
SPEC = [
    ("my_qb", "QB", "KC", 20, 6000),
    ("my_rb", "RB", "SF", 8, 3000),
    ("my_wr1", "WR", "LAR", 15, 7000),
    ("my_wr2", "WR", "CIN", 13, 5200),
    ("their_qb", "QB", "BUF", 19, 5800),
    ("their_rb1", "RB", "DET", 16, 5000),
    ("their_rb2", "RB", "ATL", 14, 4600),
    ("their_wr", "WR", "MIA", 7, 2500),
    ("other_qb", "QB", "PHI", 18, 5500),
    ("other_rb", "RB", "NYJ", 12, 4000),
    ("other_wr", "WR", "SEA", 12, 4200),
]
PLAYERS = {
    pid: Player(player_id=pid, full_name=f"First {pid}", last_name=pid, position=pos, team=team)
    for pid, pos, team, _r, _v in SPEC
}
ROS = {pid: rate * 6 for pid, _p, _t, rate, _v in SPEC}
VALUES = {pid: TradeValue(pid, pid, pos, v, None, None, None) for pid, pos, _t, _r, v in SPEC}
ROSTERS = [
    Roster(roster_id=1, league_id="L", players=["my_qb", "my_rb", "my_wr1", "my_wr2"]),
    Roster(roster_id=2, league_id="L", players=["their_qb", "their_rb1", "their_rb2", "their_wr"]),
    Roster(roster_id=3, league_id="L", players=["other_qb", "other_rb", "other_wr"]),
]
SEASON = season_model(ROS, PLAYERS, GAMES, from_week=3, slots=SLOTS)


def profiles(**kw: Any):  # type: ignore[no-untyped-def]
    return team_profiles(
        ROSTERS,
        SEASON,
        SLOTS,
        {2: "Rival Two", 3: "Rival Three"},
        {2: {"trades": 4, "activity": "high"}},
    )


def test_untouchables_resolve_ids_and_names_and_report_misses() -> None:
    players = {**PLAYERS, "dup": Player(player_id="dup", full_name="First my_wr1", position="WR")}
    ids, unresolved = resolve_untouchables("my_qb, first MY_WR1, Nobody Here", players)
    assert ids == {"my_qb", "my_wr1", "dup"}  # an ambiguous name protects every match
    assert unresolved == ("Nobody Here",)


def test_needs_and_surplus_come_from_the_leagues_starter_line() -> None:
    lines = starter_lines(ROSTERS, SEASON, SLOTS)
    assert lines == {"QB": 18.0, "RB": 12.0, "WR": 12.0}  # the 3rd best at each (3 teams x 1)
    p = profiles()
    assert (p[1].needs, p[1].surplus) == (("RB",), ("WR",))
    assert (p[2].needs, p[2].surplus) == (("WR",), ("RB",))
    assert complementarity(p[1], p[2]) == 2 and complementarity(p[1], p[3]) == 0


def test_proposals_fill_needs_both_ways_and_score_each_side() -> None:
    p = profiles()
    proposals = generate_proposals(p[1], p, season=SEASON, values=VALUES, untouchable=set())
    assert proposals and all(x.partner == 2 for x in proposals)  # Rival Three can't help
    assert [x.proposal_id for x in proposals] == list(range(len(proposals)))
    swap = next(x for x in proposals if x.kind == "positional_swap")
    assert swap.give == ("my_wr2",) and swap.get in (("their_rb1",), ("their_rb2",))
    assert swap.my_gain > 0 and swap.partner_gain > 0  # it fills a need on both sides
    assert all(x.fairness >= 0.8 and x.my_gain > 0 for x in proposals)
    # my_wr1 (7000) for both their RBs (9600) is only 73% even: not offered at these values
    assert "one_for_two" not in {x.kind for x in proposals}


def test_a_fair_one_for_two_drops_my_least_valuable_player() -> None:
    p = profiles()
    values = {**VALUES, "their_rb2": replace(VALUES["their_rb2"], value=2600)}  # 7000 vs 7600
    proposals = generate_proposals(p[1], p, season=SEASON, values=values, untouchable=set())
    depth = next(x for x in proposals if x.kind == "one_for_two")
    assert depth.give == ("my_wr1",) and set(depth.get) == {"their_rb1", "their_rb2"}
    # after: QB 20, RB 16, WR 13 (my_rb, the least valuable, is dropped for the roster spot)
    assert depth.my_gain == (20 + 16 + 13 - (20 + 8 + 15)) * 6


def test_an_untouchable_player_is_never_offered() -> None:
    p = profiles()
    proposals = generate_proposals(
        p[1], p, season=SEASON, values=VALUES, untouchable={"my_wr2", "my_wr1"}
    )
    assert all(not {"my_wr1", "my_wr2"} & set(x.give) for x in proposals)


def test_this_weeks_win_probability_is_scored_when_projections_exist() -> None:
    p = profiles()
    weekly = {pid: rate for pid, _p, _t, rate, _v in SPEC}
    wm = week_model(
        [pid for r in ROSTERS for pid in r.players],
        players=PLAYERS,
        points=weekly,
        residuals={pid: (-6.0, 0.0, 6.0) for pid in weekly},
        unavailable=set(),
        opponent=["other_qb", "other_rb", "other_wr"],
        slots=SLOTS,
        n=4_000,
        rng=np.random.default_rng(2),
    )
    [best, *_] = generate_proposals(
        p[1], p, season=SEASON, values=VALUES, untouchable=set(), week=wm
    )
    assert best.win_before is not None and best.win_after is not None
    assert best.win_after > best.win_before


def test_a_thinly_rostered_position_counts_everyone_as_starter_caliber() -> None:
    thin = [
        Roster(roster_id=1, league_id="L", players=["my_qb"]),
        Roster(roster_id=2, league_id="L", players=["their_qb"]),
        Roster(roster_id=3, league_id="L", players=[]),
    ]
    assert starter_lines(thin, SEASON, ["QB"]) == {"QB": 19.0}  # 2 QBs rostered, 3 start


# -- the Thursday step, end to end -------------------------------------------------------------


def step_ctx(tmp_path: Any, untouchable: str = "") -> tuple[Any, Any, Any]:
    import re
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from ffa.agents.base import AgentClient
    from ffa.data.projections import ProjectedStatLine, StatLine
    from ffa.jobs.daily import LeagueContext
    from ffa.jobs.steps import TradeInputs
    from ffa.sleeper.models import League
    from ffa.store.state import StateStore
    from ffa.validate.gate import HealthReport

    league = League.model_validate(
        {
            "league_id": "L",
            "name": "Trade League",
            "season": "2026",
            "status": "in_season",
            "roster_positions": [*SLOTS, "BN"],
            "scoring_settings": {"rec_yd": 0.1},
            "settings": {"trade_deadline": 10},
        }
    )
    store = StateStore(tmp_path / "s.sqlite")
    run_id = store.start_run("L", "trade_ideas")
    ctx = LeagueContext(
        "L",
        run_id,
        league,
        ROSTERS,
        ROSTERS[0],
        "Me",
        PLAYERS,
        HealthReport("L", datetime(2026, 9, 24, tzinfo=UTC), (), ()),
        [],
    )

    class PitchFirst:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        def create(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            section = kwargs["messages"][0]["content"].split("Proposal 0 ")[1]
            names = re.findall(r"First (\w+)", section.split("  Their needs")[0])
            answer = {
                "proposal_ids": [0],
                "rationales": ["It fills your RB need."],
                "messages": [f"Would you do {' and '.join(names)}?"],
            }
            usage = SimpleNamespace(
                input_tokens=1,
                output_tokens=1,
                cache_creation_input_tokens=0,
                cache_read_input_tokens=0,
            )
            block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
            return SimpleNamespace(content=[block], usage=usage, stop_reason="tool_use")

    messages = PitchFirst()
    ros = [
        ProjectedStatLine(
            player_id=pid,
            season=2026,
            week=3,
            source="ros.csv",
            stats=StatLine(rec_yd=pts * 10),
            match_confidence=1.0,
            match_method="exact",
        )
        for pid, pts in ROS.items()
    ]
    inputs = TradeInputs(
        week=3,
        games=GAMES,
        ros=ros,
        ros_files=("ros.csv",),
        weekly=[],
        fantasycalc=lambda _fmt: VALUES,
        users=lambda _lid: [],
        matchups=lambda _lid: [],
        buckets=lambda _lid: [],
        untouchable=untouchable,
        agent_client=AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0),
        model="claude-sonnet-5",
        store=store,
    )
    return ctx, inputs, messages


def test_the_step_pitches_code_scored_trades_and_credits_fantasycalc(tmp_path: Any) -> None:
    from ffa.jobs.steps import trade_step

    ctx, inputs, messages = step_ctx(tmp_path, untouchable="First my_wr1")
    extras = trade_step(ctx, inputs)
    [idea] = extras.watch
    assert idea.headline.startswith("Trade idea #1: send First my_wr2 to Team 2 for ")
    assert "Trade values: FantasyCalc (fantasycalc.com): you send 5200" in idea.detail
    assert "Message draft: “Would you do" in idea.detail
    assert idea.sources[0] == "https://fantasycalc.com"
    assert "Protected from trade ideas: First my_wr1." in extras.notes
    assert len(messages.calls) == 1
    [saved] = inputs.store.recommendations_for_run(ctx.run_id)
    assert saved.agent == "trade_analyst" and saved.payload[0]["give"] == ["my_wr2"]


def test_the_step_never_offers_an_untouchable_even_if_nothing_else_fits(tmp_path: Any) -> None:
    from ffa.jobs.steps import trade_step

    ctx, inputs, messages = step_ctx(tmp_path, untouchable="my_wr1, my_wr2, my_qb, my_rb")
    extras = trade_step(ctx, inputs)
    assert extras.watch == () and messages.calls == []
    assert "No fair trade this week would add projected points to your lineup." in extras.notes
