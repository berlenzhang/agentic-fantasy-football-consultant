"""The Roster Planner against a fake Anthropic client: it only picks code's fixes."""

from types import SimpleNamespace
from typing import Any

import pytest

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.bye_agent import ByeIssue, fallback_plans, plan_fixes, summarize
from ffa.sim.byes import Cell, FixOption, WeekRow
from ffa.sleeper.models import Player

PLAYERS = {
    "rb1": Player(player_id="rb1", full_name="Starting Back", position="RB", team="SF"),
    "wr1": Player(player_id="wr1", full_name="Top Receiver", position="WR", team="SF"),
}
ROW = WeekRow(
    week=9,
    cells={"rb1": Cell("bye", "bye"), "wr1": Cell("bye", "bye")},
    viable={"RB": 0, "WR": 1},
    empty_slots=("RB",),
    full_points=110.0,
    actual_points=92.5,
    full_starters=("rb1", "wr1"),
    overlap=("rb1", "wr1"),
    injured_byes=(),
    baseline_points=110.0,
    win_full=0.58,
    win_actual=0.41,
)
OPTIONS = (
    FixOption(0, "stash_now", "add Jordan Mason (RB, MIN) now: plays week 9", "fa"),
    FixOption(1, "trade_before_deadline", "trade for a RB before the week 11 deadline"),
    FixOption(2, "accept", "ride it out: 17.5 projected points short of full strength"),
)
ISSUE = ByeIssue(0, ROW, "heads_up", ("RB",), OPTIONS)


def reply(answer: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
    usage = SimpleNamespace(
        input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )
    return SimpleNamespace(content=[block], usage=usage, stop_reason="tool_use")


class Messages:
    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.replies.pop(0)


def plan(messages: Messages) -> Any:
    client = AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0)
    return plan_fixes(client, "claude-sonnet-5", [ISSUE], PLAYERS)


GOOD = {
    "issue_ids": [0],
    "choices": [0],
    "alternatives": [1],
    "messages": [
        "Week 9 leaves you one RB short; stash Jordan Mason now or trade before the "
        "week 11 deadline."
    ],
}


def test_code_summarizes_the_week() -> None:
    assert summarize(ROW, ("RB",), PLAYERS) == (
        "Week 9 leaves you 1 RB short; 2 starters on bye (Starting Back, Top Receiver); "
        "17.5 projected points short of full strength"
    )


def test_the_agent_picks_a_fix_and_an_alternative() -> None:
    messages = Messages(reply(GOOD))
    [result] = plan(messages)
    assert (result.choice.kind, result.alternative.kind) == ("stash_now", "trade_before_deadline")
    assert result.message.startswith("Week 9 leaves you one RB short") and result.agent_called
    prompt = messages.calls[0]["messages"][0]["content"]
    assert "week 9, heads-up (three weeks out)" in prompt
    assert "Missing starter: Starting Back — on bye" in prompt
    assert "Win probability that week: 41% (full strength 58%)" in prompt
    assert "Option 0 [stash_now]: add Jordan Mason" in prompt


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"choices": [7]}, "choice 7 is not one of"),
        ({"alternatives": [0]}, "must be another option"),
        ({"issue_ids": [3]}, "exactly once"),
        ({"messages": ["  "]}, "message is empty"),
    ],
)
def test_a_fix_that_isnt_offered_is_rejected(change: dict[str, Any], problem: str) -> None:
    bad = {**GOOD, **change}
    with pytest.raises(AgentError, match=problem):
        plan(Messages(reply(bad), reply(bad)))


def test_no_issues_means_no_call() -> None:
    messages = Messages()
    client = AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0)
    assert plan_fixes(client, "claude-sonnet-5", [], PLAYERS) == [] and messages.calls == []


def test_the_fallback_prefers_the_cheapest_real_fix() -> None:
    [result] = fallback_plans([ISSUE], PLAYERS)
    assert result.choice.kind == "stash_now" and not result.agent_called
    assert result.message.endswith("suggested: add Jordan Mason (RB, MIN) now: plays week 9.")
