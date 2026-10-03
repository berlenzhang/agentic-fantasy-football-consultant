"""The Editor agent against a fake Anthropic client."""

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.editor import HEADLINE_MAX_CHARS, edit_digest
from ffa.agents.news_agent import ClassifiedNews
from ffa.data.news import NewsItem
from ffa.sleeper.models import Player

NOW = datetime(2026, 9, 22, 12, 0, tzinfo=UTC)


def usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )


def tool_response(input_dict: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t1", name="respond", input=input_dict)
    return SimpleNamespace(
        content=[block], usage=usage(), stop_reason="tool_use", model="claude-opus-5"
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


def classified(pid: str, action: str, *, url: str = "https://example.com/a") -> ClassifiedNews:
    item = NewsItem(
        player_id=pid,
        source="rss:Test Feed",
        url=url,
        published_at=NOW,
        headline=f"headline about {pid}",
        summary="",
        fetched_at=NOW,
        confidence=0.9,
        match="exact",
    )
    return ClassifiedNews(item=item, action=action, reason=f"reason for {pid}")  # type: ignore[arg-type]


PLAYERS = {
    "1": Player(player_id="1", full_name="Puka Nacua", position="WR", team="LAR"),
    "2": Player(player_id="2", full_name="Christian McCaffrey", position="RB", team="SF"),
}


def test_no_items_means_no_call_at_all() -> None:
    client, messages = client_with([])
    action_needed, watch = edit_digest(client, "claude-opus-5", [], PLAYERS)
    assert (action_needed, watch, messages.calls) == ([], [], [])


def test_an_ignore_item_is_refused_before_any_call() -> None:
    client, messages = client_with([])
    with pytest.raises(ValueError, match="act_now/monitor"):
        edit_digest(client, "claude-opus-5", [classified("1", "ignore")], PLAYERS)
    assert messages.calls == []


def test_items_are_split_by_action_into_action_needed_and_watch() -> None:
    items = [classified("1", "act_now"), classified("2", "monitor")]
    client, _ = client_with(
        [
            tool_response(
                {
                    "item_ids": [0, 1],
                    "headlines": ["Start Nacua", "Watch McCaffrey"],
                    "details": ["He's healthy", "Limited in practice"],
                    "ranks": [1, 2],
                }
            )
        ]
    )
    action_needed, watch = edit_digest(client, "claude-opus-5", items, PLAYERS)
    assert [i.headline for i in action_needed] == ["Start Nacua"]
    assert [i.headline for i in watch] == ["Watch McCaffrey"]
    assert action_needed[0].player == "Puka Nacua" and action_needed[0].team == "LAR"
    assert action_needed[0].sources == ("https://example.com/a",)


def test_items_are_ordered_by_rank_most_urgent_first_regardless_of_input_order() -> None:
    items = [classified("1", "act_now"), classified("2", "act_now", url="https://example.com/b")]
    client, _ = client_with(
        [
            tool_response(
                {
                    "item_ids": [0, 1],
                    "headlines": ["Second: Nacua", "Most urgent: McCaffrey"],
                    "details": ["d1", "d2"],
                    "ranks": [2, 1],  # item 1 (index 1) is most urgent
                }
            )
        ]
    )
    action_needed, _watch = edit_digest(client, "claude-opus-5", items, PLAYERS)
    assert [i.headline for i in action_needed] == ["Most urgent: McCaffrey", "Second: Nacua"]


def test_a_headline_over_the_limit_is_truncated() -> None:
    items = [classified("1", "act_now")]
    long_headline = "Nacua " + "x" * HEADLINE_MAX_CHARS
    client, _ = client_with(
        [
            tool_response(
                {"item_ids": [0], "headlines": [long_headline], "details": ["d"], "ranks": [1]}
            )
        ]
    )
    action_needed, _watch = edit_digest(client, "claude-opus-5", items, PLAYERS)
    assert len(action_needed[0].headline) == HEADLINE_MAX_CHARS


def test_missing_coverage_is_retried_then_raises() -> None:
    items = [classified("1", "act_now"), classified("2", "monitor")]
    bad = tool_response(
        {"item_ids": [0], "headlines": ["only one"], "details": ["d"], "ranks": [1]}
    )
    client, messages = client_with([bad, bad])
    with pytest.raises(AgentError, match="must cover exactly"):
        edit_digest(client, "claude-opus-5", items, PLAYERS)
    assert len(messages.calls) == 2


def test_a_write_up_swapped_onto_another_items_player_is_retried() -> None:
    # Live, the Editor once wrote item 1's text under id 0 and vice versa: a valid permutation
    # that labeled each headline with the other player and source.
    items = [classified("1", "monitor"), classified("2", "monitor", url="https://example.com/b")]
    swapped = tool_response(
        {
            "item_ids": [0, 1],
            "headlines": ["Watch McCaffrey", "Watch Nacua"],
            "details": ["d", "d"],
            "ranks": [1, 2],
        }
    )
    fixed = tool_response(
        {
            "item_ids": [0, 1],
            "headlines": ["Watch Nacua", "Watch McCaffrey"],
            "details": ["d", "d"],
            "ranks": [1, 2],
        }
    )
    client, messages = client_with([swapped, fixed])
    _action_needed, watch = edit_digest(client, "claude-opus-5", items, PLAYERS)
    assert len(messages.calls) == 2
    assert [(i.headline, i.player, i.sources) for i in watch] == [
        ("Watch Nacua", "Puka Nacua", ("https://example.com/a",)),
        ("Watch McCaffrey", "Christian McCaffrey", ("https://example.com/b",)),
    ]


def test_a_write_up_that_never_names_its_player_raises_after_the_retry() -> None:
    items = [classified("1", "act_now")]
    bad = tool_response(
        {"item_ids": [0], "headlines": ["Start him"], "details": ["d"], "ranks": [1]}
    )
    client, messages = client_with([bad, bad])
    with pytest.raises(AgentError, match="does not name Nacua"):
        edit_digest(client, "claude-opus-5", items, PLAYERS)
    assert len(messages.calls) == 2


def test_a_defense_or_unknown_player_is_not_name_checked() -> None:
    players = {"CLE": Player(player_id="CLE", position="DEF", team="CLE")}
    items = [classified("CLE", "monitor"), classified("999", "monitor")]
    client, _ = client_with(
        [
            tool_response(
                {
                    "item_ids": [0, 1],
                    "headlines": ["Browns D faces a backup", "Unknown"],
                    "details": ["d", "d"],
                    "ranks": [1, 2],
                }
            )
        ]
    )
    _action_needed, watch = edit_digest(client, "claude-opus-5", items, players)
    assert len(watch) == 2
