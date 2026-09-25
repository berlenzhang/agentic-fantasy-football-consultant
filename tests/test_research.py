"""The research fan-out: briefs, the researcher agent, concurrency, the cost cap, and totals."""

import asyncio
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import load_games
from ffa.agents.base import AgentClient
from ffa.agents.researcher import (
    NO_CHANGE,
    Brief,
    Fact,
    ResearchAnswer,
    check_answer,
    research,
)
from ffa.data.news import NewsItem
from ffa.data.nflverse_stats import WeeklyActual
from ffa.data.projections import StatLine
from ffa.jobs.research import (
    LeagueRoster,
    ResearchSources,
    build_briefs,
    run_research,
    usage_fact,
)
from ffa.sim.waivers import UsageChange
from ffa.sleeper.models import League, Player, Roster, TrendingPlayer

NOW = datetime(2026, 9, 25, 12, tzinfo=UTC)
GAMES = load_games()


def item(pid: str, headline: str, url: str) -> NewsItem:
    return NewsItem(
        player_id=pid,
        source="rss:Feed",
        url=url,
        published_at=NOW,
        headline=headline,
        summary="",
        fetched_at=NOW,
        confidence=0.9,
        match="exact",
    )


def brief(news: tuple[NewsItem, ...] = (), *, new: bool = True) -> Brief:
    return Brief(
        player_id="p1",
        name="Test Player",
        position="WR",
        team="CIN",
        roles=("starter (WR) in League A",),
        league_ids=("A",),
        news=news,
        facts=(
            Fact("U", "targets + carries 9.0 a game, 3.0 before (up)", "https://u"),
            Fact("M", "week 3: away vs PIT", "https://m"),
        ),
        new_information=new,
    )


def usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=40, output_tokens=20, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )


def reply(answer: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
    return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


ANSWER = {
    "status": "act_now",
    "summary": "He was ruled out; his role had been growing.",
    "summary_sources": ["N0", "U"],
    "item_ids": [0],
    "item_actions": ["act_now"],
    "item_reasons": ["ruled out"],
}


class Scripted:
    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers = list(answers)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return reply(self.answers.pop(0))


def client(messages: Any, cap: float = 5.0) -> AgentClient:
    return AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=cap)


# -- the researcher -------------------------------------------------------------------------------


def test_nothing_new_means_no_call() -> None:
    messages = Scripted()
    result = asyncio.run(research(client(messages), "claude-haiku-4-5", brief(new=False)))
    assert (result.status, result.summary, result.called) == ("no_change", NO_CHANGE, False)
    assert messages.calls == []


def test_a_researcher_classifies_and_cites_by_url() -> None:
    news = (item("p1", "Test Player ruled out", "https://news/1"),)
    messages = Scripted(ANSWER)
    result = asyncio.run(research(client(messages), "claude-haiku-4-5", brief(news)))
    assert result.status == "act_now" and result.called
    assert result.citations == ("https://news/1", "https://u")  # ids -> the brief's own URLs
    [classified] = result.classified
    assert (classified.item.url, classified.action) == ("https://news/1", "act_now")
    assert result.tokens == 60 and result.cost_usd > 0
    prompt = messages.calls[0]["messages"][0]["content"]
    assert "N0 (rss:Feed" in prompt and "U: targets + carries" in prompt and "M: week 3" in prompt


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"summary_sources": ["N0", "X"]}, "not in the brief"),
        ({"summary_sources": []}, "must cite"),
        ({"status": "monitor"}, "act_now item makes the status act_now"),
        ({"item_ids": [], "item_actions": [], "item_reasons": []}, "exactly once"),
        (
            {"status": "no_change", "item_actions": ["monitor"], "summary_sources": []},
            "every item is ignore",
        ),
    ],
)
def test_malformed_answers_are_rejected(change: dict[str, Any], problem: str) -> None:
    news = (item("p1", "x", "https://news/1"),)
    answer = ResearchAnswer.model_validate({**ANSWER, **change})
    with pytest.raises(ValueError, match=problem):
        check_answer(answer, brief(news))


def test_a_failed_researcher_reports_an_error_not_a_guess() -> None:
    bad = {**ANSWER, "summary_sources": ["Z"]}
    messages = Scripted(bad, bad)
    news = (item("p1", "x", "https://news/1"),)
    result = asyncio.run(research(client(messages), "claude-haiku-4-5", brief(news)))
    assert result.error is not None and result.classified == () and not result.called
    assert result.tokens == 120  # both attempts are still counted


# -- briefs ---------------------------------------------------------------------------------------


PLAYERS = {
    "wr": Player(player_id="wr", full_name="My Receiver", position="WR", team="CIN"),
    "rb": Player(player_id="rb", full_name="My Back", position="RB", team="DET"),
    "fa": Player(player_id="fa", full_name="Free Agent", position="WR", team="TEN"),
    "hot": Player(player_id="hot", full_name="Hot Add", position="RB", team="TB"),
    "theirs": Player(player_id="theirs", full_name="Their Guy", position="WR", team="KC"),
}


def league(lid: str, name: str) -> League:
    return League(
        league_id=lid, name=name, season="2026", status="in_season", roster_positions=["WR", "BN"]
    )


def entry(lid: str, name: str, mine: list[str], starters: dict[str, str]) -> LeagueRoster:
    me = Roster(roster_id=1, league_id=lid, players=mine)
    them = Roster(roster_id=2, league_id=lid, players=["theirs"])
    return LeagueRoster(league(lid, name), [me, them], me, starters)


def test_one_brief_per_player_across_leagues_with_every_role() -> None:
    leagues = [
        entry("A", "League A", ["wr", "rb"], {"wr": "WR"}),
        entry("B", "League B", ["wr"], {}),
    ]
    sources = ResearchSources(
        waiver_advice={"A": ["fa"]},
        trending=[
            TrendingPlayer(player_id="theirs", count=9),  # rostered: never a target
            TrendingPlayer(player_id="hot", count=5),
        ],
        targets_per_league=2,
    )
    briefs = {b.player_id: b for b in build_briefs(leagues, PLAYERS, [], sources)}
    assert briefs["wr"].roles == ("starter (WR) in League A", "bench in League B")
    assert briefs["wr"].league_ids == ("A", "B")
    assert briefs["fa"].roles == ("waiver target (free agent) in League A",)
    assert briefs["hot"].league_ids == ("A", "B")  # a trending free agent in both leagues
    assert "theirs" not in briefs
    assert not any(b.new_information for b in briefs.values())  # no news, no usage data


def test_usage_changes_count_as_news_in_either_direction() -> None:
    fact, changed = usage_fact(UsageChange(recent=9.0, before=3.0))
    assert changed and fact is not None and "(up)" in fact.text
    assert usage_fact(UsageChange(recent=2.0, before=9.0))[1]  # a shrinking role counts too
    assert not usage_fact(UsageChange(recent=10.0, before=9.0))[1]


def test_the_matchup_fact_names_the_game_and_waits_for_enough_data() -> None:
    rows = [
        WeeklyActual(f"x{w}{t}", 2026, w, "WR", StatLine(rec_yd=100.0), team="X", opponent=t)
        for w in (1, 2)
        for t in ("PIT", "NYJ")
    ]
    sources = ResearchSources(week=3, games=GAMES, actuals=rows)
    [b] = [
        b
        for b in build_briefs([entry("A", "League A", ["wr"], {})], PLAYERS, [], sources)
        if b.player_id == "wr"
    ]
    matchup = next(f for f in b.facts if f.fact_id == "M")
    assert matchup.text == "week 3: away vs PIT, Sun 1:00 PM ET"  # 2 weeks: no rank yet


# -- the fan-out ----------------------------------------------------------------------------------


class Concurrent:
    """Answers every researcher after a pause, counting how many are in flight at once."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0
        self.calls = 0

    def create(self, **kwargs: Any) -> Any:
        with self.lock:
            self.in_flight += 1
            self.calls += 1
            self.peak = max(self.peak, self.in_flight)
        time.sleep(0.05)
        with self.lock:
            self.in_flight -= 1
        return reply(ANSWER)


def many_briefs(n: int) -> list[Brief]:
    return [
        Brief(
            f"p{i}",
            f"Player {i}",
            "WR",
            "CIN",
            ("bench in A",),
            ("A",),
            (item(f"p{i}", "x", f"https://news/{i}"),),
            (Fact("U", "u", "https://u"),),
            new_information=True,
        )
        for i in range(n)
    ] + [Brief("quiet", "Quiet", "WR", "CIN", ("bench in A",), ("A",), (), (), False)]


def test_the_fan_out_runs_concurrently_within_the_limit_and_totals_everything() -> None:
    messages = Concurrent()
    started = time.perf_counter()
    results, stats = run_research(many_briefs(8), client(messages), "claude-haiku-4-5", limit=3)
    elapsed = time.perf_counter() - started
    assert messages.calls == 8 and messages.peak == 3  # concurrent, but never more than 3
    assert elapsed < 8 * 0.05  # faster than one at a time
    assert (stats.researchers, stats.calls, stats.skipped, stats.failed) == (9, 8, 1, 0)
    assert stats.tokens == 8 * 60 and stats.slowest_s >= 0.05
    assert results["quiet"].summary == NO_CHANGE
    assert "9 researcher(s), 8 model call(s), 1 with nothing new" in stats.line()


def test_the_cost_cap_holds_across_the_whole_fan_out() -> None:
    messages = Concurrent()
    # haiku, 800 output tokens: about $0.004 worst case each; $0.01 of room fits two at most
    agent = client(messages, cap=0.01)
    results, stats = run_research(many_briefs(8), agent, "claude-haiku-4-5", limit=4)
    assert stats.failed > 0 and stats.calls + stats.failed == 8
    assert agent.spent_usd <= 0.01
    refused = [r for r in results.values() if r.error]
    assert all("daily cost cap reached" in (r.error or "") for r in refused)
