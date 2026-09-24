"""The Waiver agent against a fake Anthropic client: it only orders code's options and picks
code's tiers; bad picks are rejected and retried; failure falls back to code's ranking."""

from types import SimpleNamespace
from typing import Any

import pytest

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.evidence import Evidence
from ffa.agents.waiver_agent import advise_waivers, fallback_advice
from ffa.sim.waivers import ClaimOption, Reason, WaiverState, bid_tiers
from ffa.sleeper.models import Player

STATE = WaiverState("faab", 100, 63, None, 12, "Wed 03:00", 2)
TIERS = bid_tiers(STATE)
PLAYERS = {
    pid: Player(player_id=pid, full_name=name, position=pos, team=team)
    for pid, name, pos, team in [
        ("a", "Add Alpha", "WR", "CIN"),
        ("b", "Add Bravo", "RB", "HOU"),
        ("s", "Stream Def", "DEF", "PIT"),
        ("d", "Drop Delta", "WR", "NYJ"),
    ]
}
ROS = Reason("ros_value", "#1 free-agent WR by rest-of-season projection", "ros: r.csv")
INJ = Reason("injury_opening", "the starter is listed IR", "https://api.sleeper.app/v1/players/nfl")
OPTIONS = [
    ClaimOption(0, "claim", "a", "d", (ROS,), 18.0, 2.0, 0.5, 0.55),
    ClaimOption(1, "claim", "b", "d", (INJ,), 9.0, 1.0, 0.5, 0.52),
    ClaimOption(2, "stream", "s", None, (), None, 3.0, 0.5, 0.53),
]
NEWS = Evidence(
    kind="news",
    text="Bravo named starter",
    source="rss:Feed",
    url="https://example.com/bravo",
    player_id="b",
)


def reply(answer: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
    usage = SimpleNamespace(
        input_tokens=1, output_tokens=1, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )
    return SimpleNamespace(content=[block], usage=usage, stop_reason="tool_use")


class Messages:
    def __init__(self, *replies: Any) -> None:
        self.replies, self.calls = list(replies), []  # type: ignore[var-annotated]

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.replies.pop(0)


def advise(messages: Messages, evidence: list[Evidence] | None = None) -> Any:
    client = AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0)
    return advise_waivers(client, "claude-sonnet-5", OPTIONS, STATE, TIERS, PLAYERS, evidence or [])


GOOD = {
    "option_ids": [1, 0, 2],
    "tiers": ["medium", "low", "minimum"],
    "rationales": ["The starter is on IR.", "Top WR by ROS projection.", "One-week stream."],
    "evidence_ids": [0, -1, -1],
}


def test_no_options_means_no_call() -> None:
    messages = Messages()
    client = AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0)
    advice = advise_waivers(client, "claude-sonnet-5", [], STATE, TIERS, PLAYERS)
    assert advice.ranked == [] and messages.calls == []


def test_the_agent_orders_options_and_picks_offered_tiers() -> None:
    messages = Messages(reply(GOOD))
    advice = advise(messages, [NEWS])
    assert [(r.rank, r.option.add, r.tier.label) for r in advice.ranked] == [
        (1, "b", "medium: $5-$12"),
        (2, "a", "low: $1-$5"),
        (3, "s", "minimum: $0-$1"),
    ]
    # sources are code's: the option's reasons, plus the cited item's own URL
    assert advice.ranked[0].sources == (INJ.source, "https://example.com/bravo")
    prompt = messages.calls[0]["messages"][0]["content"]
    assert "FAAB: $63 of $100 left" in prompt and "- medium: medium: $5-$12" in prompt
    assert "rest of season +18.0 projected lineup points" in prompt
    assert "win probability this week 50% -> 55%" in prompt


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"tiers": ["medium", "low", "all-in"]}, "tier 'all-in' is not offered"),
        ({"option_ids": [1, 0, 0]}, "exactly once"),
        ({"evidence_ids": [-1, 0, -1]}, "evidence 0 is not about its add or drop"),
        ({"evidence_ids": [5, -1, -1]}, "evidence 5 does not exist"),
        ({"rationales": ["", "x", "y"]}, "rationale is empty"),
    ],
)
def test_invalid_picks_are_rejected_after_one_retry(change: dict[str, Any], problem: str) -> None:
    bad = {**GOOD, **change}
    messages = Messages(reply(bad), reply(bad))
    with pytest.raises(AgentError, match=problem):
        advise(messages, [NEWS])
    assert len(messages.calls) == 2


def test_the_fallback_ranks_by_season_gain_at_default_tiers() -> None:
    advice = fallback_advice(OPTIONS, TIERS, "The waiver agent failed: timeout")
    assert [(r.option.add, r.tier.name) for r in advice.ranked] == [
        ("a", "low"),
        ("b", "low"),
        ("s", "minimum"),
    ]
    assert not advice.agent_called and advice.note == "The waiver agent failed: timeout"
    priority = bid_tiers(WaiverState("priority", None, None, 3, 12, None, None))
    assert [r.tier.name for r in fallback_advice(OPTIONS, priority, "x").ranked] == [
        "claim",
        "claim",
        "wait",
    ]
