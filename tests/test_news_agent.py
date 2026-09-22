"""The News & Injury agent against a fake Anthropic client."""

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.news_agent import classify_news
from ffa.data.news import NewsItem
from ffa.sleeper.models import Player
from ffa.sleeper.roster_view import RosterEntry

NOW = datetime(2026, 9, 22, 12, 0, tzinfo=UTC)


def usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )


def tool_response(input_dict: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t1", name="respond", input=input_dict)
    return SimpleNamespace(
        content=[block], usage=usage(), stop_reason="tool_use", model="claude-haiku-4-5"
    )


class FakeMessages:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.replies.pop(0)


def client_with(replies: list[Any]) -> tuple[AgentClient, FakeMessages]:
    messages = FakeMessages(replies)
    return AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=10.0), messages


def item(pid: str, headline: str, *, url: str = "https://example.com/a") -> NewsItem:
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


PLAYERS = {
    "1": Player(player_id="1", full_name="Puka Nacua", position="WR", team="LAR"),
    "2": Player(player_id="2", full_name="Bench Guy", position="RB", team="KC"),
}
ROSTER = {
    "1": RosterEntry("starter", "WR", "1", "Puka Nacua", "WR", "LAR", "-"),
    "2": RosterEntry("bench", "BN", "2", "Bench Guy", "RB", "KC", "-"),
}


def test_no_items_means_no_call_at_all() -> None:
    client, messages = client_with([])
    result = classify_news(client, "claude-haiku-4-5", [], PLAYERS, ROSTER)
    assert result == [] and messages.calls == []


def test_a_valid_classification_round_trips_with_the_original_item() -> None:
    items = [item("1", "Nacua ruled out"), item("2", "Bench Guy limited")]
    client, _messages = client_with(
        [
            tool_response(
                {
                    "item_ids": [0, 1],
                    "actions": ["act_now", "ignore"],
                    "reasons": ["out", "routine"],
                }
            )
        ]
    )
    result = classify_news(client, "claude-haiku-4-5", items, PLAYERS, ROSTER)
    assert [(c.item.player_id, c.action, c.reason) for c in result] == [
        ("1", "act_now", "out"),
        ("2", "ignore", "routine"),
    ]
    # the source url on the result is the NewsItem's own, never something the model invented
    assert result[0].item.url == items[0].url == "https://example.com/a"


def test_results_are_returned_in_item_id_order_regardless_of_model_order() -> None:
    items = [item("1", "a"), item("2", "b")]
    client, _ = client_with(
        [
            tool_response(
                {"item_ids": [1, 0], "actions": ["monitor", "act_now"], "reasons": ["r1", "r0"]}
            )
        ]
    )
    result = classify_news(client, "claude-haiku-4-5", items, PLAYERS, ROSTER)
    assert [c.item.player_id for c in result] == ["1", "2"]


def test_a_missing_item_id_fails_coverage_and_is_retried_then_raises() -> None:
    items = [item("1", "a"), item("2", "b")]
    client, messages = client_with(
        [
            tool_response({"item_ids": [0], "actions": ["ignore"], "reasons": ["only one"]}),
            tool_response({"item_ids": [0], "actions": ["ignore"], "reasons": ["still one"]}),
        ]
    )
    with pytest.raises(AgentError, match="must cover exactly"):
        classify_news(client, "claude-haiku-4-5", items, PLAYERS, ROSTER)
    assert len(messages.calls) == 2


def test_a_repeated_item_id_fails_coverage() -> None:
    items = [item("1", "a")]
    client, _ = client_with(
        [
            tool_response(
                {"item_ids": [0, 0], "actions": ["ignore", "act_now"], "reasons": ["x", "y"]}
            ),
            tool_response(
                {"item_ids": [0, 0], "actions": ["ignore", "act_now"], "reasons": ["x", "y"]}
            ),
        ]
    )
    with pytest.raises(AgentError, match="repeated"):
        classify_news(client, "claude-haiku-4-5", items, PLAYERS, ROSTER)


def test_an_unknown_action_value_is_rejected_by_the_schema() -> None:
    items = [item("1", "a")]
    client, _ = client_with(
        [
            tool_response({"item_ids": [0], "actions": ["panic"], "reasons": ["x"]}),
            tool_response({"item_ids": [0], "actions": ["panic"], "reasons": ["x"]}),
        ]
    )
    with pytest.raises(AgentError):
        classify_news(client, "claude-haiku-4-5", items, PLAYERS, ROSTER)


def test_the_prompt_includes_roster_status_and_the_players_own_team() -> None:
    items = [item("1", "Nacua ruled out"), item("2", "Bench Guy limited")]
    client, messages = client_with(
        [
            tool_response(
                {"item_ids": [0, 1], "actions": ["act_now", "ignore"], "reasons": ["a", "b"]}
            )
        ]
    )
    classify_news(client, "claude-haiku-4-5", items, PLAYERS, ROSTER)
    user_text = messages.calls[0]["messages"][0]["content"]
    assert "Puka Nacua" in user_text and "starter (slot WR)" in user_text and "LAR" in user_text
    assert "Bench Guy" in user_text and "bench (slot BN)" in user_text
    assert "Nacua ruled out" in user_text


def test_a_player_missing_from_the_index_still_gets_a_line() -> None:
    items = [item("999", "Someone we don't have")]
    client, messages = client_with(
        [tool_response({"item_ids": [0], "actions": ["ignore"], "reasons": ["unknown"]})]
    )
    classify_news(client, "claude-haiku-4-5", items, PLAYERS, ROSTER)
    user_text = messages.calls[0]["messages"][0]["content"]
    assert "999" in user_text and "not currently rostered" in user_text
