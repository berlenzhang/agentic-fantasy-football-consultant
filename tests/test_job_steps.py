"""jobs.steps: what each Orchestrator job adds to a league's section and to the push."""

import ast
import re
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from conftest import LineupScenario, load_games
from ffa.agents.base import AgentClient
from ffa.agents.news_agent import ClassifiedNews
from ffa.data.news import NewsItem
from ffa.data.projections import ProjectedStatLine, StatLine
from ffa.data.schedule import EASTERN
from ffa.data.weather import GameWeather
from ffa.jobs.daily import LeagueContext
from ffa.jobs.steps import (
    LineupInputs,
    lineup_step,
    lock_list,
    recap,
    waiver_watch,
    weather_items,
)
from ffa.sim.scout import ScoutConfig
from ffa.sleeper.models import LeagueUser, Player, Roster, TrendingPlayer
from ffa.store.state import StateStore
from ffa.validate.gate import HealthReport

GAMES = load_games()
WEDNESDAY = datetime(2026, 9, 23, 7, tzinfo=EASTERN)


def context(s: LineupScenario, *, classified: list[ClassifiedNews] | None = None) -> LeagueContext:
    rosters = [
        Roster(
            roster_id=m.roster_id,
            league_id=s.league.league_id,
            owner_id=f"u{m.roster_id}",
            players=m.players,
            starters=m.starters,
        )
        for m in s.matchups
    ]
    return LeagueContext(
        league_id=s.league.league_id,
        run_id="run-1",
        league=s.league,
        rosters=rosters,
        roster=rosters[0],
        team_name="Mine",
        players=s.players,
        health=HealthReport(s.league.league_id, WEDNESDAY, (), ()),
        classified=classified or [],
    )


# -- lock reminder, waiver watch, recap, weather ---------------------------------------------------


def test_the_lock_list_names_players_in_games_before_sunday(
    lineup_scenario: LineupScenario,
) -> None:
    players = {**lineup_scenario.players}
    players["m_wr1"] = players["m_wr1"].model_copy(update={"team": "GB"})  # plays Thursday
    ctx = context(lineup_scenario)
    ctx = LeagueContext(**{**vars(ctx), "players": players})
    [item] = lock_list(ctx, GAMES, 3, WEDNESDAY).watch
    assert item.headline == "Locks at kickoff: ATL at GB, Thu 8:15 PM ET"
    assert "Starting: Mine WR One" in item.detail
    friday = datetime(2026, 9, 25, 7, tzinfo=EASTERN)
    assert lock_list(ctx, GAMES, 3, friday).watch == ()  # already kicked off


def test_waiver_watch_lists_trending_free_agents_only(lineup_scenario: LineupScenario) -> None:
    players = {
        **lineup_scenario.players,
        "fa1": Player(player_id="fa1", full_name="Free One", position="WR", team="TEN"),
        "cut": Player(player_id="cut", full_name="No Team", position="WR", team=None),
    }
    ctx = LeagueContext(**{**vars(context(lineup_scenario)), "players": players})
    trending = [
        TrendingPlayer(player_id="m_wr1", count=90_000),  # mine: not a free agent
        TrendingPlayer(player_id="cut", count=50_000),  # no NFL team
        TrendingPlayer(player_id="fa1", count=12_345),
    ]
    [item] = waiver_watch(ctx, trending).fyi
    assert item.headline == "Trending add: Free One" and "12,345" in item.detail
    assert item.sources == ("https://api.sleeper.app/v1/players/nfl/trending/add",)


def test_the_recap_scores_the_week_and_counts_who_is_left(lineup_scenario: LineupScenario) -> None:
    ctx = context(lineup_scenario)
    players = dict(ctx.players)
    players["m_rb1"] = players["m_rb1"].model_copy(update={"team": "PHI"})  # plays Monday
    ctx = LeagueContext(**{**vars(ctx), "players": players})
    mine = lineup_scenario.matchups[0].model_copy(
        update={"points": 88.4, "starters_points": [20.0, 0, 11.5, 30.1, 9.0, 7.0, 6.0, 4.8]}
    )
    theirs = lineup_scenario.matchups[1].model_copy(update={"points": 97.25})
    users = [LeagueUser(user_id="u2", display_name="Rival", metadata={"team_name": "Rivals"})]
    monday = datetime(2026, 9, 28, 12, tzinfo=EASTERN)
    [item] = recap(ctx, [mine, theirs], users, GAMES, 3, monday).fyi
    assert item.headline == "Week 3: 88.40 to 97.25 vs Rivals"
    assert "Still to play: 1 of your starters" in item.detail
    assert "Top scorer: Mine WR One (30.10)" in item.detail


def test_weather_items_only_for_my_games_and_push_only_for_starters(
    lineup_scenario: LineupScenario,
) -> None:
    ctx = context(lineup_scenario)
    bills_game = next(g for g in GAMES if g.week == 3 and "BUF" in g.teams)  # m_wr3 plays
    windy = GameWeather(bills_game, "https://example.test/buf", 45.0, 24.0, 35.0, 10.0, 0.0)
    other = next(g for g in GAMES if g.week == 3 and not g.teams & {"BUF", "KC", "SF"})
    calm = GameWeather(other, "https://example.test/x", 60.0, 3.0, 5.0, 0.0, 0.0)
    extras = weather_items(ctx, [windy, calm])
    [item] = extras.watch
    assert "wind 24 mph" in item.headline and "Mine WR Three" in item.detail
    assert extras.push_lines and "wind 24 mph" in extras.push_lines[0]


# -- the lineup step -----------------------------------------------------------------------------


def usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )


class BenchTheScratch:
    """A fake model that reads the real prompt and deviates to the candidate benching
    ``player_id`` — so the test doesn't depend on how the simulation ranked candidates."""

    def __init__(self, player_id: str) -> None:
        self.player_id = player_id
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        ids = re.findall(r"starter_player_ids: (\[.*?\])", prompt)
        chosen = next(i for i, raw in enumerate(ids) if f"'{self.player_id}'" not in raw)
        answer = {
            "candidate_id": chosen,
            "starter_player_ids": ast.literal_eval(ids[chosen]),
            "verdict": "deviates_from_optimizer",
            "evidence_ids": [0],
            "evidence_claims": ["Evidence 0 reports he was scratched."],
            "rationale": "He was scratched after warmups.",
            "confidence": "high",
        }
        block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
        return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


def projections(s: LineupScenario) -> list[ProjectedStatLine]:
    # rec_yd scores 0.1 a yard in the fixture league: 10x the points is the same projection
    return [
        ProjectedStatLine(
            player_id=pid,
            season=2026,
            week=3,
            source="consensus.csv",
            stats=StatLine(rec_yd=pts * 10),
            match_confidence=1.0,
            match_method="exact",
        )
        for pid, pts in s.points.items()
    ]


def inputs(
    s: LineupScenario, store: StateStore, messages: Any, *, projected: bool = True
) -> LineupInputs:
    return LineupInputs(
        week=3,
        games=GAMES,
        projections=projections(s) if projected else [],
        projection_files=("consensus.csv",),
        matchups=lambda _lid: list(s.matchups),
        buckets=lambda _lid: [],
        weather=[],
        agent_client=AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0),
        model="claude-sonnet-5",
        store=store,
        config=ScoutConfig(n_candidates=3),
        now=WEDNESDAY,
        n=2_000,
    )


def scratch() -> ClassifiedNews:
    now = datetime(2026, 9, 23, tzinfo=UTC)
    item = NewsItem(
        player_id="m_wr2",
        source="rss:Test Feed",
        url="https://example.com/scratch",
        published_at=now,
        headline="Mine WR Two scratched",
        summary="",
        fetched_at=now,
        confidence=0.95,
        match="exact",
    )
    return ClassifiedNews(item=item, action="act_now", reason="ruled out")


def store_with_run(tmp_path: Any, league_id: str) -> tuple[StateStore, str]:
    store = StateStore(tmp_path / "ffa.sqlite")
    return store, store.start_run(league_id, "pregame@2026-09-27T17:00Z")


def test_no_projections_means_a_note_not_a_guess(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, _ = store_with_run(tmp_path, lineup_scenario.league.league_id)
    extras = lineup_step(
        context(lineup_scenario),
        inputs(lineup_scenario, store, BenchTheScratch(""), projected=False),
    )
    assert extras.degraded_flags == ("projections_missing",)
    assert "No projections imported for week 3" in extras.notes[0]
    assert not extras.action_needed and not extras.push_lines


def test_nothing_new_means_lineup_set_and_no_urgent_push(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    messages = BenchTheScratch("m_wr2")
    ctx = LeagueContext(**{**vars(context(lineup_scenario)), "run_id": run_id})
    extras = lineup_step(ctx, inputs(lineup_scenario, store, messages))
    assert messages.calls == []  # no news: the Lineup agent isn't even asked
    [item] = extras.fyi
    assert item.headline == "Lineup set: no changes"
    assert "projections: consensus.csv" in item.sources
    assert extras.push_lines[0].startswith("lineup set (win ") and not extras.urgent
    assert any("No spread estimates" in n for n in extras.notes)
    [saved] = store.recommendations_for_run(run_id)
    assert saved.agent == "lineup" and saved.payload["verdict"] == "no_change_from_projections"


def test_a_late_scratch_becomes_an_urgent_start_bench_item(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    messages = BenchTheScratch("m_wr2")
    ctx = LeagueContext(
        **{**vars(context(lineup_scenario, classified=[scratch()])), "run_id": run_id}
    )
    extras = lineup_step(ctx, inputs(lineup_scenario, store, messages))
    assert len(messages.calls) == 1
    [item] = extras.action_needed
    assert item.headline.startswith("Start ") and "bench Mine WR Two" in item.headline
    assert "https://example.com/scratch" in item.sources  # the cited news, by its own URL
    assert extras.urgent and "bench Mine WR Two" in extras.push_lines[0]
    assert "→" in extras.push_lines[0]  # current vs recommended win probability
    assert store.rejections_for_run(run_id) == []
