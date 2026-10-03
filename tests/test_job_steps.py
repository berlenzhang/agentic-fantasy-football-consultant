"""jobs.steps: what each Orchestrator job adds to a league's section and to the push."""

import ast
import re
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from conftest import LineupScenario, load_games
from ffa.agents.base import AgentClient
from ffa.agents.news_agent import ClassifiedNews
from ffa.data.fantasycalc import TradeValue
from ffa.data.news import NewsItem
from ffa.data.projections import ProjectedStatLine, StatLine
from ffa.data.schedule import EASTERN
from ffa.data.weather import GameWeather
from ffa.jobs.daily import LeagueContext, LeagueExtras
from ffa.jobs.steps import (
    AuditInputs,
    ByeInputs,
    LineupInputs,
    TradeInputs,
    WaiverInputs,
    audit_step,
    bye_step,
    lineup_step,
    lock_list,
    recap,
    trade_step,
    waiver_step,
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


# -- the waiver step (Tuesday) -------------------------------------------------------------------


class RankAsGiven:
    """A fake model that ranks the options in the order the prompt lists them: claims at
    ``claim_tier``, streams at ``stream_tier``."""

    def __init__(self, claim_tier: str = "low", stream_tier: str = "minimum") -> None:
        self.claim_tier, self.stream_tier = claim_tier, stream_tier
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        found = re.findall(r"Option (\d+) \[(claim|stream)\]", kwargs["messages"][0]["content"])
        answer = {
            "option_ids": [int(i) for i, _ in found],
            "tiers": [self.claim_tier if k == "claim" else self.stream_tier for _, k in found],
            "rationales": ["Grounded in the option's reasons." for _ in found],
            "evidence_ids": [-1 for _ in found],
        }
        block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
        return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


class Broken:
    def create(self, **kwargs: Any) -> Any:
        block = SimpleNamespace(type="tool_use", id="t", name="respond", input={"nope": 1})
        return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


FREE_AGENTS = {
    "fa_wr": Player(player_id="fa_wr", full_name="Free Receiver", position="WR", team="TEN"),
    "fa_def": Player(player_id="fa_def", full_name="Steel Defense", position="DEF", team="PIT"),
}


def waiver_context(s: LineupScenario, run_id: str) -> LeagueContext:
    ctx = context(s)
    faab = s.league.model_copy(
        update={
            "settings": s.league.settings.model_copy(
                update={"waiver_type": 2, "waiver_budget": 100}
            )
        }
    )
    return LeagueContext(
        **{**vars(ctx), "league": faab, "players": {**s.players, **FREE_AGENTS}, "run_id": run_id}
    )


def waiver_inputs(s: LineupScenario, store: StateStore, messages: Any) -> WaiverInputs:
    weekly = [
        *projections(s),
        ProjectedStatLine(
            player_id="fa_wr",
            season=2026,
            week=3,
            source="w.csv",
            stats=StatLine(rec_yd=130),
            match_confidence=1.0,
            match_method="exact",
        ),
        ProjectedStatLine(
            player_id="fa_def",
            season=2026,
            week=3,
            source="w.csv",
            stats=StatLine(),
            projected_points=10.0,
            match_confidence=1.0,
            match_method="exact",
        ),
        ProjectedStatLine(
            player_id="SF",
            season=2026,
            week=3,
            source="w.csv",
            stats=StatLine(),
            projected_points=6.0,
            match_confidence=1.0,
            match_method="exact",
        ),
    ]
    # the fixture schedule has weeks 3 and 4 left: a rest-of-season total is two games' worth
    ros = [
        p.model_copy(update={"stats": StatLine(rec_yd=p.stats.rec_yd * 2)})
        for p in weekly
        if p.stats.rec_yd
    ]
    return WaiverInputs(
        week=3,
        games=GAMES,
        weekly=weekly,
        weekly_files=("w.csv",),
        ros=ros,
        ros_files=("ros.csv",),
        trending=[TrendingPlayer(player_id="fa_wr", count=4_321)],
        usage=None,
        matchups=lambda _lid: list(s.matchups),
        buckets=lambda _lid: [],
        run_time=lambda _lid: "Wed 03:00",
        agent_client=AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0),
        model="claude-sonnet-5",
        store=store,
        now=WEDNESDAY,
        n=2_000,
    )


def test_tuesday_ranks_claims_with_faab_bids_and_adds_streams(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    messages = RankAsGiven()
    extras = waiver_step(
        waiver_context(lineup_scenario, run_id), waiver_inputs(lineup_scenario, store, messages)
    )
    assert extras.notes[0] == "FAAB: $100 of $100 left. Waivers run: Wed 03:00."
    [claim] = extras.action_needed
    # the fixture roster has an open spot (13 players, 14 roster slots), so nobody is dropped
    assert claim.headline == "#1 Claim Free Receiver (WR, TEN) — low: $1-$5"
    assert "projected lineup points rest of season" in claim.detail
    assert "rest-of-season projections: ros.csv" in claim.sources
    assert "https://api.sleeper.app/v1/players/nfl/trending/add" in claim.sources
    [stream] = extras.watch
    assert stream.headline == "Stream DEF: Steel Defense (DEF, PIT) — minimum: $0-$1"
    assert "Usage changes weren't checked" in " ".join(extras.notes)
    [saved] = store.recommendations_for_run(run_id)
    assert saved.agent == "waiver" and {o["kind"] for o in saved.payload} == {"claim", "stream"}


def test_a_pass_is_not_shown_as_a_claim(lineup_scenario: LineupScenario, tmp_path: Any) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    extras = waiver_step(
        waiver_context(lineup_scenario, run_id),
        waiver_inputs(lineup_scenario, store, RankAsGiven("pass", "pass")),
    )
    assert extras.action_needed == () and extras.watch == ()
    assert any("passed on" in n for n in extras.notes)


def test_a_failed_agent_falls_back_to_codes_ranking(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    extras = waiver_step(
        waiver_context(lineup_scenario, run_id), waiver_inputs(lineup_scenario, store, Broken())
    )
    [claim] = extras.action_needed
    assert "the waiver agent didn't run" in claim.detail
    assert any("couldn't run today" in n for n in extras.notes)


def test_no_projections_at_all_means_nothing_is_valued(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    inputs = replace(waiver_inputs(lineup_scenario, store, RankAsGiven()), weekly=[], ros=[])
    extras = waiver_step(waiver_context(lineup_scenario, run_id), inputs)
    assert extras.degraded_flags == ("projections_missing",)
    assert extras.notes[0].startswith("FAAB: $100 of $100 left")


# -- the bye step (Tuesday) -----------------------------------------------------------------------


def bye_season(byes: dict[int, set[str]]) -> list[Any]:
    week3 = [g for g in GAMES if g.week == 3]
    return [
        replace(g, week=w, game_id=f"{g.game_id}-{w}")
        for w in range(3, 9)
        for g in week3
        if not g.teams & byes.get(w, set())
    ]


class PickFirst:
    """A fake model that takes the first option for every issue the prompt lists."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        issues = [int(i) for i in re.findall(r"^Issue (\d+):", prompt, re.M)]
        firsts = []
        for i in issues:
            section = prompt.split(f"Issue {i}:")[1].split("\nIssue ")[0]
            firsts.append(int(re.findall(r"Option (\d+) \[", section)[0]))
        answer = {
            "issue_ids": issues,
            "choices": firsts,
            "alternatives": [-1 for _ in issues],
            "messages": [f"Plan for issue {i}." for i in issues],
        }
        block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
        return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


def bye_inputs(s: LineupScenario, store: StateStore, messages: Any, games: list[Any]) -> ByeInputs:
    ros = [
        pr.model_copy(update={"stats": StatLine(rec_yd=pr.stats.rec_yd * 6)})
        for pr in projections(s)
    ]
    return ByeInputs(
        week=3,
        games=games,
        ros=ros,
        ros_files=("ros.csv",),
        matchups=lambda _lid, _week: list(s.matchups),
        buckets=lambda _lid: [],
        agent_client=AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0),
        model="claude-sonnet-5",
        store=store,
        n=1_000,
    )


def test_tuesday_sends_a_heads_up_three_weeks_out_and_a_reminder_the_week_before(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    ctx = LeagueContext(**{**vars(context(lineup_scenario)), "run_id": run_id})
    # week 4: my RB2 (DET) and WR2 (CIN) off together; week 6: my RB1 (SF) and WR1 (LAR)
    games = bye_season({4: {"DET", "CIN"}, 6: {"SF", "LAR"}})
    messages = PickFirst()
    pending: list[tuple[str, str]] = []
    extras = bye_step(ctx, bye_inputs(lineup_scenario, store, messages, games), pending)

    [reminder] = extras.action_needed
    assert reminder.headline.startswith("Next week: Week 4 ")
    assert "2 starters on bye (Mine RB Two, Mine WR Two)" in reminder.headline
    [heads_up] = extras.watch
    assert heads_up.headline.startswith("Heads-up: Week 6 ")
    assert "win probability" in heads_up.detail and "Plan for issue" in heads_up.detail
    assert "rest-of-season projections: ros.csv" in heads_up.sources
    assert len(messages.calls) == 1  # one call covers every due week
    assert sorted(k for _, k in pending) == ["bye:4:reminder", "bye:6:heads_up"]
    [saved] = store.recommendations_for_run(run_id)
    assert saved.agent == "roster_planner" and [p["week"] for p in saved.payload] == [4, 6]

    # once the email carrying them is sent, the same alerts aren't sent again
    for lid, key in pending:
        store.mark_sent(lid, key, "bye")
    again = bye_step(ctx, bye_inputs(lineup_scenario, store, PickFirst(), games), [])
    assert again.action_needed == () and again.watch == ()


def test_weeks_that_arent_due_or_arent_problems_say_nothing(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    ctx = LeagueContext(**{**vars(context(lineup_scenario)), "run_id": run_id})
    messages = PickFirst()
    # a problem 5 weeks out is too early; nothing else is wrong
    extras = bye_step(
        ctx, bye_inputs(lineup_scenario, store, messages, bye_season({8: {"SF", "LAR"}})), []
    )
    assert extras == LeagueExtras() and messages.calls == []


# -- the weekly roster audit (Wednesday) -----------------------------------------------------------


class RankFindings:
    """A fake model: findings in the order listed, each with its first fix, or -1 if none."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        ids, fixes = [], []
        for block in re.split(r"^(?=Finding \d+ )", prompt, flags=re.M):
            found = re.match(r"Finding (\d+) ", block)
            if found:
                ids.append(int(found.group(1)))
                first = re.search(r"Fix (\d+) \[", block)
                fixes.append(int(first.group(1)) if first else -1)
        answer = {"finding_ids": ids, "fix_ids": fixes, "notes": [f"Note {i}." for i in ids]}
        block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
        return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


def audit_inputs(
    s: LineupScenario, store: StateStore, messages: Any, games: list[Any], *, ros: bool = True
) -> AuditInputs:
    lines = [
        pr.model_copy(update={"stats": StatLine(rec_yd=pr.stats.rec_yd * 6)})
        for pr in projections(s)
    ]
    return AuditInputs(
        week=3,
        games=games,
        ros=lines if ros else [],
        ros_files=("ros.csv",),
        actuals=[],
        previous=[],
        usage=None,
        users=lambda _lid: [],
        agent_client=AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0),
        model="claude-sonnet-5",
        store=store,
        notes=("nflverse 2026 stats unavailable: test",),
    )


def test_wednesday_audit_reports_prioritized_weaknesses_with_byes_folded_in(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    ctx = LeagueContext(**{**vars(waiver_context(lineup_scenario, run_id))})
    messages = RankFindings()
    games = bye_season({6: {"SF", "LAR"}})
    extras = audit_step(ctx, audit_inputs(lineup_scenario, store, messages, games))
    assert len(messages.calls) == 1
    headlines = [i.headline for i in extras.watch]
    assert headlines[0].startswith("Audit #1: ")
    assert "Audit" in headlines[-1] and any("Week 6 is short-handed" in h for h in headlines)
    assert extras.notes[0] == "nflverse 2026 stats unavailable: test"
    [saved] = store.recommendations_for_run(run_id)
    assert saved.agent == "roster_auditor" and saved.payload[0]["rank"] == 1


def test_no_ros_projections_means_no_audit(lineup_scenario: LineupScenario, tmp_path: Any) -> None:
    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    ctx = LeagueContext(**{**vars(context(lineup_scenario)), "run_id": run_id})
    messages = RankFindings()
    extras = audit_step(ctx, audit_inputs(lineup_scenario, store, messages, GAMES, ros=False))
    assert extras.degraded_flags == ("projections_missing",) and messages.calls == []


# -- trade ideas (Thursday) ------------------------------------------------------------------


class PitchFirst:
    """A fake Trade Analyst: picks proposal 0 and writes a message naming its players."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        section = prompt.split("Proposal 0 ")[1].split("\nProposal ")[0]
        sent = re.search(r"I send: (.*)", section)
        got = re.search(r"I get: (.*)", section)
        assert sent and got
        answer = {
            "proposal_ids": [0],
            "rationales": ["It fills your need."],
            "messages": [f"Would you do {got.group(1)} for {sent.group(1)}?"],
        }
        block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
        return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


def trade_inputs(
    s: LineupScenario,
    store: StateStore,
    messages: Any,
    *,
    untouchable: str = "",
    values: Any = None,
) -> TradeInputs:
    ros = [
        pr.model_copy(update={"stats": StatLine(rec_yd=pr.stats.rec_yd * 6)})
        for pr in projections(s)
    ]

    def fake_values(_fmt: Any) -> dict[str, TradeValue]:
        return {
            pid: TradeValue(pid, pid, "?", int(pts * 300), None, None, None)
            for pid, pts in s.points.items()
        }

    return TradeInputs(
        week=3,
        games=bye_season({}),
        ros=ros,
        ros_files=("ros.csv",),
        weekly=[],
        fantasycalc=values or fake_values,
        users=lambda _lid: [],
        matchups=lambda _lid: list(s.matchups),
        buckets=lambda _lid: [],
        untouchable=untouchable,
        agent_client=AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0),
        model="claude-sonnet-5",
        store=store,
    )


def test_no_trade_ideas_after_the_deadline_or_without_values(
    lineup_scenario: LineupScenario, tmp_path: Any
) -> None:
    from ffa.data.news import SourceError

    store, run_id = store_with_run(tmp_path, lineup_scenario.league.league_id)
    ctx = LeagueContext(**{**vars(context(lineup_scenario)), "run_id": run_id})
    late = ctx.league.model_copy(
        update={"settings": ctx.league.settings.model_copy(update={"trade_deadline": 2})}
    )
    past = trade_step(
        LeagueContext(**{**vars(ctx), "league": late}),
        trade_inputs(lineup_scenario, store, PitchFirst()),
    )
    assert past.notes == ("The trade deadline (week 2) has passed.",)

    def down(_fmt: Any) -> dict[str, TradeValue]:
        raise SourceError("FantasyCalc is down")

    messages = PitchFirst()
    extras = trade_step(ctx, trade_inputs(lineup_scenario, store, messages, values=down))
    assert extras.degraded_flags == ("trade_values_unavailable",) and messages.calls == []
