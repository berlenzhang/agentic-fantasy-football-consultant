"""The Trade Analyst against a fake Anthropic client: picks code's proposals, drafts messages
that name every player and quote no values."""

from types import SimpleNamespace
from typing import Any

import pytest

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.trade_agent import fallback_picks, pick_trades
from ffa.sim.trades import Proposal, TeamProfile
from ffa.sleeper.models import Player

PLAYERS = {
    "a": Player(
        player_id="a", full_name="Amon Receiver", last_name="Receiver", position="WR", team="DET"
    ),
    "b": Player(
        player_id="b", full_name="Bo Runner", last_name="Runner", position="RB", team="ATL"
    ),
}
ME = TeamProfile(1, "Me", ("a",), ("RB",), ("WR",), {})
THEM = TeamProfile(2, "Rival Two", ("b",), ("WR",), ("RB",), {"trades": 4, "activity": "high"})
PROPOSAL = Proposal(
    0, "positional_swap", 2, "Rival Two", ("a",), ("b",), 5200, 5000, 18.0, 6.0, 2, 0.48, 0.53
)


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


def pick(messages: Messages) -> Any:
    client = AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0)
    return pick_trades(client, "claude-sonnet-5", [PROPOSAL], ME, {1: ME, 2: THEM}, PLAYERS)


GOOD = {
    "proposal_ids": [0],
    "rationales": ["Fills your RB hole and helps them at WR."],
    "messages": ["Hey! You're deep at RB and light at WR — would Receiver for Runner work?"],
}


def test_the_agent_picks_and_pitches() -> None:
    messages = Messages(reply(GOOD))
    [chosen] = pick(messages).picks
    assert chosen.proposal is PROPOSAL and "Receiver for Runner" in chosen.message
    prompt = messages.calls[0]["messages"][0]["content"]
    assert "Rival Two (4 trades this season, high activity)" in prompt
    assert "fairness 96%" in prompt and "FantasyCalc" in prompt
    assert "My win probability this week: 48% -> 53%" in prompt


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"messages": ["Want to swap your RB for my WR?"]}, "must name Receiver, Runner"),
        ({"messages": ["Receiver (5200) for Runner (5000)?"]}, "must not quote a trade value"),
        ({"proposal_ids": [4]}, "does not exist"),
        ({"proposal_ids": [], "rationales": [], "messages": []}, "choose 1 to 3"),
    ],
)
def test_a_draft_that_drifts_from_the_proposal_is_rejected(
    change: dict[str, Any], problem: str
) -> None:
    bad = {**GOOD, **change}
    with pytest.raises(AgentError, match=problem):
        pick(Messages(reply(bad), reply(bad)))


def test_the_fallback_uses_a_plain_template() -> None:
    [chosen] = fallback_picks([PROPOSAL], PLAYERS).picks
    assert chosen.message == (
        "Hi Rival Two, would you be open to Amon Receiver for Bo Runner? Happy to talk it through."
    )
