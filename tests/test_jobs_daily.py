"""`run_daily` end to end: ingest, gate, News agent, Editor agent, dedupe, email.

Sleeper goes through the real `SleeperClient` over `FixtureServer` (a small synthetic
league, not the big shared fixtures — this test wants full control over exactly which
players exist and what news is about them). The Anthropic client is faked the same way
as `test_agent_base.py`: a `.messages.create` stand-in, never real network or SDK
transport. News collection and email delivery are faked directly, since both are
already covered by their own test files — this file is about the orchestration.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from conftest import FixtureServer
from ffa.agents.base import AgentClient
from ffa.config import Settings
from ffa.data.news import NewsItem
from ffa.data.news_service import NewsReport
from ffa.email.content import DigestItem
from ffa.email.provider import EmailError, OutboundEmail, SendResult
from ffa.jobs.daily import DailyError, JobOptions, LeagueContext, LeagueExtras, run_daily
from ffa.push.provider import PushError, PushMessage, PushResult
from ffa.sleeper import SleeperClient
from ffa.store.state import StateStore
from ffa.validate.gate import SLEEPER_INJURIES

NOW = datetime(2026, 9, 22, 12, 0, tzinfo=UTC)
LID = "L1"
UID = "U1"

# -- a small, fully controlled league ------------------------------------------------------------

LEAGUE = {
    "league_id": LID,
    "name": "Test League",
    "season": "2026",
    "status": "in_season",
    "total_rosters": 1,
    "roster_positions": ["WR", "BN"],
    "settings": {},
}
ROSTERS = [
    {"roster_id": 1, "league_id": LID, "owner_id": UID, "starters": ["1"], "players": ["1", "2"]}
]
USERS = [{"user_id": UID, "display_name": "Manager One", "metadata": {"team_name": "Team One"}}]
PLAYERS_JSON = {
    "1": {"player_id": "1", "full_name": "Puka Nacua", "position": "WR", "team": "LAR"},
    "2": {"player_id": "2", "full_name": "Bench Guy", "position": "RB", "team": "KC"},
}
NFL_STATE = {"season": "2026", "season_type": "regular", "week": 3}


def install_league(server: FixtureServer) -> None:
    server.overrides["user/manager1"] = {
        "user_id": UID,
        "username": "manager1",
        "display_name": "Manager One",
    }
    server.overrides[f"league/{LID}"] = LEAGUE
    server.overrides[f"league/{LID}/rosters"] = ROSTERS
    server.overrides[f"league/{LID}/users"] = USERS
    server.overrides["players/nfl"] = PLAYERS_JSON
    server.overrides["state/nfl"] = NFL_STATE


@pytest.fixture
def sleeper(
    server: FixtureServer, tmp_path: Path, sleeper_factory: Callable[[Path], SleeperClient]
) -> SleeperClient:
    install_league(server)
    return sleeper_factory(tmp_path / "sleeper-cache")


def news_item(headline: str, *, pid: str = "1", url: str = "https://example.com/a") -> NewsItem:
    return NewsItem(
        player_id=pid,
        source="rss:Test Feed",
        url=url,
        published_at=NOW,
        headline=headline,
        summary="",
        fetched_at=NOW,
        confidence=0.9,
        match="exact",
    )


class FakeNews:
    def __init__(self, report: NewsReport) -> None:
        self.report = report
        self.calls: list[dict[str, Any]] = []

    def collect(self, players: Any, *, season: int, roster_ids: Any, now: datetime) -> NewsReport:
        self.calls.append({"season": season, "roster_ids": set(roster_ids), "now": now})
        return self.report


class FakeEmail:
    name = "fake"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.sent: OutboundEmail | None = None
        self.closed = False

    def send(self, message: OutboundEmail) -> SendResult:
        if self.fail:
            raise EmailError("simulated send failure", provider="fake")
        self.sent = message
        return SendResult("fake", "msg_1")

    def close(self) -> None:
        self.closed = True


def usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=100, output_tokens=50, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )


def tool_reply(input_dict: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t1", name="respond", input=input_dict)
    return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use", model="m")


class FakeMessages:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.replies.pop(0)


def agent(replies: list[Any], *, cap: float = 10.0, already_spent: float = 0.0) -> AgentClient:
    return AgentClient(
        client=SimpleNamespace(messages=FakeMessages(replies)),
        daily_cap_usd=cap,
        already_spent_usd=already_spent,
    )


# Research replies: player "1" has a news item, so his researcher asks the model; player "2" has
# nothing new, so code answers for him without a call.
ACT_NOW_CLASSIFICATION = tool_reply(
    {
        "status": "act_now",
        "summary": "Nacua was ruled out.",
        "summary_sources": ["N0"],
        "item_ids": [0],
        "item_actions": ["act_now"],
        "item_reasons": ["ruled out"],
    }
)
IGNORE_CLASSIFICATION = tool_reply(
    {
        "status": "no_change",
        "summary": "No change from projections.",
        "summary_sources": [],
        "item_ids": [0],
        "item_actions": ["ignore"],
        "item_reasons": ["routine"],
    }
)
EDITOR_REPLY = tool_reply(
    {
        "item_ids": [0],
        "headlines": ["Start Nacua"],
        "details": ["He's the clear play."],
        "ranks": [1],
    }
)


def settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = dict(
        sleeper_username="manager1",
        anthropic_api_key="key_test",
        resend_api_key="key_test",
        email_to="me@example.test",
        email_from="ffa <onboarding@resend.dev>",
    )
    return Settings(_env_file=None, **(base | overrides))  # type: ignore[call-arg]


def run(
    sleeper: SleeperClient,
    *,
    news_items: list[NewsItem] | None = None,
    news_ok: list[str] | None = None,
    news_failed: dict[str, str] | None = None,
    agent_replies: list[Any] | None = None,
    cap: float = 10.0,
    already_spent: float = 0.0,
    email: FakeEmail | None = None,
    store: StateStore | None = None,
    options: JobOptions | None = None,
) -> tuple[Any, StateStore, FakeEmail, AgentClient]:
    items = news_items if news_items is not None else [news_item("Nacua ruled out")]
    report = NewsReport(
        items=items,
        sources_ok=news_ok if news_ok is not None else ["rss:Test Feed"],
        sources_failed=news_failed if news_failed is not None else {},
    )
    the_store = store or StateStore()
    the_email = email or FakeEmail()
    the_agent = agent(agent_replies or [], cap=cap, already_spent=already_spent)
    result = run_daily(
        settings(),
        [LID],
        sleeper=sleeper,
        news=FakeNews(report),  # type: ignore[arg-type]
        store=the_store,
        email=the_email,
        agent_client=the_agent,
        now=NOW,
        options=options,
    )
    return result, the_store, the_email, the_agent


# -- the happy path -----------------------------------------------------------------------------


def test_an_act_now_item_reaches_the_email_and_is_marked_sent(sleeper: SleeperClient) -> None:
    result, store, email, _agent = run(
        sleeper, agent_replies=[ACT_NOW_CLASSIFICATION, EDITOR_REPLY]
    )
    (outcome,) = result.outcomes
    assert (outcome.league_id, outcome.status) == (LID, "success")
    assert email.sent is not None and "Start Nacua" in email.sent.html
    assert result.sent is not None and result.sent.reference == "msg_1"
    assert store.already_sent(LID, "news:1:example.com/a", channel="email")
    run_row = store.get_run(outcome.run_id)
    assert run_row is not None and (run_row.status, run_row.tokens > 0) == ("success", True)


def test_an_ignore_classification_never_reaches_the_editor_and_the_league_is_all_clear(
    sleeper: SleeperClient,
) -> None:
    result, _store, email, _agent = run(sleeper, agent_replies=[IGNORE_CLASSIFICATION])
    (outcome,) = result.outcomes
    assert outcome.status == "success"
    assert email.sent is not None
    assert "No change from projections" in email.sent.html
    assert "No action needed today" in email.sent.html


def test_no_news_at_all_means_no_agent_call_and_an_all_clear(sleeper: SleeperClient) -> None:
    result, _store, email, agent_client = run(sleeper, news_items=[], news_ok=[SLEEPER_INJURIES])
    (outcome,) = result.outcomes
    assert outcome.status == "success"
    assert agent_client.calls == []
    assert email.sent is not None and "No change from projections" in email.sent.html


def test_every_news_source_down_skips_the_agent_and_degrades_the_run(
    sleeper: SleeperClient,
) -> None:
    result, _store, email, agent_client = run(
        sleeper, news_items=[], news_ok=[], news_failed={"rss:Test Feed": "HTTP 503"}
    )
    (outcome,) = result.outcomes
    assert outcome.status == "degraded" and "news_unavailable" in (outcome.reason or "")
    assert agent_client.calls == []
    assert email.sent is not None  # still sends: a deterministic status-only digest


# -- LLM failure: deterministic fallback, never nothing -------------------------------------------


def test_a_broken_agent_response_falls_back_to_a_note_not_a_crash(sleeper: SleeperClient) -> None:
    bad = tool_reply(  # classifies no item: fails coverage, twice
        {
            "status": "no_change",
            "summary": "x",
            "summary_sources": [],
            "item_ids": [],
            "item_actions": [],
            "item_reasons": [],
        }
    )
    result, _store, email, _agent = run(sleeper, agent_replies=[bad, bad])
    (outcome,) = result.outcomes
    assert outcome.status == "degraded" and "research_incomplete" in (outcome.reason or "")
    assert email.sent is not None
    assert "Research didn't run for Puka Nacua" in email.sent.text
    assert result.research is not None and result.research.failed == 1


def test_the_cost_cap_blocks_the_call_and_still_produces_a_deterministic_digest(
    sleeper: SleeperClient,
) -> None:
    result, _store, email, agent_client = run(sleeper, cap=1.0, already_spent=1.0)
    (outcome,) = result.outcomes
    assert outcome.status == "degraded" and "research_incomplete" in (outcome.reason or "")
    assert agent_client.calls == []  # the cap refused the call before any request was sent
    assert email.sent is not None and "daily cost cap reached" in email.sent.text


# -- dedupe -----------------------------------------------------------------------------------


def test_a_second_run_does_not_re_alert_the_same_article(sleeper: SleeperClient) -> None:
    store = StateStore()
    _result1, _store, _email1, _a1 = run(
        sleeper, agent_replies=[ACT_NOW_CLASSIFICATION, EDITOR_REPLY], store=store
    )
    # Research still classifies it act_now again, but nothing survives to the editor.
    result2, _store, email2, agent2 = run(
        sleeper, agent_replies=[ACT_NOW_CLASSIFICATION], store=store
    )
    (outcome,) = result2.outcomes
    assert outcome.status == "success"
    assert len(agent2.calls) == 1  # classify ran; edit_digest did not
    assert email2.sent is not None and "No change from projections" in email2.sent.html


def test_a_failed_send_unmarks_the_alert_so_tomorrow_retries_it(sleeper: SleeperClient) -> None:
    store = StateStore()
    with pytest.raises(EmailError):
        run(
            sleeper,
            agent_replies=[ACT_NOW_CLASSIFICATION, EDITOR_REPLY],
            store=store,
            email=FakeEmail(fail=True),
        )
    assert not store.already_sent(LID, "news:1:example.com/a", channel="email")


# -- errors before/around the pipeline -----------------------------------------------------------


def test_an_unknown_sleeper_user_raises_daily_error(
    server: FixtureServer, tmp_path: Path, sleeper_factory: Callable[[Path], SleeperClient]
) -> None:
    server.overrides["user/manager1"] = None  # Sleeper's own way of saying "no such user"
    sleeper = sleeper_factory(tmp_path / "cache")
    with pytest.raises(DailyError, match="no user"):
        run(sleeper)


def test_a_league_with_no_roster_for_the_user_is_failed_and_excluded_from_the_email(
    server: FixtureServer, tmp_path: Path, sleeper_factory: Callable[[Path], SleeperClient]
) -> None:
    install_league(server)
    server.overrides[f"league/{LID}/rosters"] = []  # no roster owned by manager1
    sleeper = sleeper_factory(tmp_path / "cache")
    result, _store, email, _agent = run(sleeper)
    (outcome,) = result.outcomes
    assert outcome.status == "failed"
    assert result.sent is None and email.sent is None


# -- the Orchestrator's options: run key, extra sections, banner, push -------------------------


class FakePush:
    name = "fake-push"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.sent: list[PushMessage] = []

    def send(self, message: PushMessage) -> PushResult:
        if self.fail:
            raise PushError("simulated push failure", provider=self.name)
        self.sent.append(message)
        return PushResult(self.name, "p1")

    def close(self) -> None:
        pass


LINEUP_ITEM = DigestItem(
    headline="Start Bench Guy; bench Puka Nacua",
    detail="He was ruled out.",
    sources=("https://example.com/a", "projections: consensus.csv"),
)


def pregame(extras: LeagueExtras, push: FakePush | None) -> JobOptions:
    return JobOptions(
        run_key="pregame@2026-09-27T17:00Z",
        extras=lambda _ctx: extras,
        note="Pre-kickoff check: LAC at BUF, Sun 1:00 PM ET",
        push=push,
        push_title="Lineup check before kickoff",
    )


def test_a_job_records_its_own_run_key_and_adds_its_sections(sleeper: SleeperClient) -> None:
    seen: list[LeagueContext] = []

    def extras(ctx: LeagueContext) -> LeagueExtras:
        seen.append(ctx)
        return LeagueExtras(action_needed=(LINEUP_ITEM,), notes=("Weather wasn't checked.",))

    options = JobOptions(run_key="lock_reminder", extras=extras, note="Thursday game tonight")
    _, store, email, _ = run(
        sleeper, agent_replies=[ACT_NOW_CLASSIFICATION, EDITOR_REPLY], options=options
    )
    assert store.latest_run(LID, job_type="lock_reminder") is not None
    assert store.latest_run(LID, job_type="daily") is None
    # the extra step saw the News agent's classification, before any email dedupe
    assert [c.action for c in seen[0].classified] == ["act_now"]
    assert email.sent is not None
    assert "Start Bench Guy; bench Puka Nacua" in email.sent.text
    assert "Note: Weather wasn't checked." in email.sent.text
    assert "Thursday game tonight" in email.sent.text
    # a plain-label source is text, never a link
    assert "projections: consensus.csv" in email.sent.html
    assert 'href="projections: consensus.csv"' not in email.sent.html
    assert email.sent.idempotency_key.startswith("lock_reminder:")


def test_a_pregame_push_goes_out_before_the_email(sleeper: SleeperClient) -> None:
    push = FakePush()
    extras = LeagueExtras(push_lines=("Start Bench Guy; bench Puka Nacua",), urgent=True)
    result, store, email, _ = run(sleeper, news_items=[], options=pregame(extras, push))
    [message] = push.sent
    assert message.priority == "urgent" and message.title == "Lineup check before kickoff"
    assert message.body == "Test League: Start Bench Guy; bench Puka Nacua"
    assert message.key == "pregame-2026-09-27T17-00Z-20260922"
    assert result.pushed is not None and email.sent is not None
    [outcome] = result.outcomes
    run_row = store.get_run(outcome.run_id)
    assert run_row is not None and "push_failed" not in run_row.degraded_flags


def test_nothing_urgent_is_a_default_priority_push(sleeper: SleeperClient) -> None:
    push = FakePush()
    run(sleeper, news_items=[], options=pregame(LeagueExtras(push_lines=("lineup set",)), push))
    assert push.sent[0].priority == "default"


def test_no_push_lines_means_no_push(sleeper: SleeperClient) -> None:
    push = FakePush()
    result, _, _, _ = run(sleeper, news_items=[], options=pregame(LeagueExtras(), push))
    assert push.sent == [] and result.pushed is None


def test_a_failed_push_still_sends_the_email_and_degrades_the_run(sleeper: SleeperClient) -> None:
    extras = LeagueExtras(push_lines=("x",), urgent=True)
    result, store, email, _ = run(
        sleeper, news_items=[], options=pregame(extras, FakePush(fail=True))
    )
    assert email.sent is not None and result.pushed is None
    [outcome] = result.outcomes
    assert outcome.status == "degraded"  # never failed: the email went out
    run_row = store.get_run(outcome.run_id)
    assert run_row is not None and "push_failed" in run_row.degraded_flags


# -- research: summaries the Editor doesn't cover, and cost/latency bookkeeping ------------------


def test_usage_changes_and_waiver_targets_reach_the_email_with_citations(
    sleeper: SleeperClient, server: FixtureServer
) -> None:
    from ffa.data.nflverse_stats import WeeklyActual
    from ffa.data.projections import StatLine
    from ffa.jobs.research import ResearchSources
    from ffa.sleeper.models import TrendingPlayer

    server.overrides["players/nfl"] = {
        **PLAYERS_JSON,
        "3": {"player_id": "3", "full_name": "Free Target", "position": "WR", "team": "TEN"},
    }
    # Bench Guy ("2") has no news, but his targets + carries tripled: new information
    actuals = [
        WeeklyActual("2", 2026, w, "RB", StatLine(rush_att=att))
        for w, att in [(1, 3), (2, 3), (3, 10), (4, 11)]
    ]
    usage_reply = tool_reply(
        {
            "status": "monitor",
            "summary": "His workload jumped over the last two games.",
            "summary_sources": ["U"],
            "item_ids": [],
            "item_actions": [],
            "item_reasons": [],
        }
    )
    store = StateStore()
    agent_client = agent([usage_reply])
    result = run_daily(
        settings(),
        [LID],
        sleeper=sleeper,
        news=FakeNews(NewsReport(items=[], sources_ok=[SLEEPER_INJURIES])),  # type: ignore[arg-type]
        store=store,
        email=FakeEmail(),
        agent_client=agent_client,
        now=NOW,
        research=ResearchSources(
            actuals=actuals, trending=[TrendingPlayer(player_id="3", count=4)]
        ),
    )
    assert result.research is not None
    assert (result.research.researchers, result.research.calls) == (3, 1)  # 1, 2, and target 3
    email = result.sent
    assert email is not None
    [outcome] = result.outcomes
    calls = store.agent_calls_for_run(outcome.run_id)
    assert [(c["agent"], c["label"]) for c in calls] == [("researcher", "researcher:2")]
    assert calls[0]["tokens"] == 150 and calls[0]["latency_ms"] >= 0
    run = store.get_run(outcome.run_id)
    assert run is not None and run.tokens == 150  # research is billed to the league's run


def test_a_research_summary_is_not_emailed_twice(
    sleeper: SleeperClient, server: FixtureServer
) -> None:
    from ffa.data.nflverse_stats import WeeklyActual
    from ffa.data.projections import StatLine
    from ffa.jobs.research import ResearchSources

    actuals = [
        WeeklyActual("2", 2026, w, "RB", StatLine(rush_att=att))
        for w, att in [(1, 3), (2, 3), (3, 10), (4, 11)]
    ]
    usage_reply = {
        "status": "monitor",
        "summary": "His workload jumped over the last two games.",
        "summary_sources": ["U"],
        "item_ids": [],
        "item_actions": [],
        "item_reasons": [],
    }
    store = StateStore()
    emails = []
    for _ in range(2):
        email = FakeEmail()
        run_daily(
            settings(),
            [LID],
            sleeper=sleeper,
            news=FakeNews(NewsReport(items=[], sources_ok=[SLEEPER_INJURIES])),  # type: ignore[arg-type]
            store=store,
            email=email,
            agent_client=agent([tool_reply(usage_reply)]),
            now=NOW,
            research=ResearchSources(actuals=actuals),
        )
        emails.append(email)
    assert emails[0].sent is not None and "Research: Bench Guy — monitor" in emails[0].sent.text
    assert "His workload jumped" in emails[0].sent.text
    assert emails[1].sent is not None and "Research: Bench Guy" not in emails[1].sent.text
