"""AgentClient against a fake Anthropic client — no network, no real SDK objects.

The seam is ``client``: anything with ``.messages.create(**kwargs) -> response``, where
``response`` has ``.content``, ``.usage``, ``.stop_reason``. Faking that (rather than
going through the real SDK's own HTTP layer) keeps these tests fast and independent of
the SDK's own transport, which isn't code this project owns or needs to re-test.
"""

import asyncio
import threading
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import BaseModel

from ffa.agents.base import AgentClient, AgentError, CostCapExceeded, ModelPricing, Usage

MODEL = "claude-haiku-4-5"


class Result(BaseModel):
    ok: bool
    note: str


def usage(input_tokens=10, output_tokens=5, cache_write=0, cache_read=0) -> SimpleNamespace:  # type: ignore[no-untyped-def]
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_input_tokens=cache_write,
        cache_read_input_tokens=cache_read,
    )


def tool_use(input_dict: dict[str, Any], *, tool_id: str = "toolu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=tool_id, name="respond", input=input_dict)


def response(
    content: list[Any], *, stop_reason: str = "tool_use", u: Any = None
) -> SimpleNamespace:
    return SimpleNamespace(
        content=content, usage=u or usage(), stop_reason=stop_reason, model=MODEL
    )


class FakeMessages:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.replies.pop(0)


def fake_client(replies: list[Any]) -> SimpleNamespace:
    return SimpleNamespace(messages=FakeMessages(replies))


# -- ModelPricing / Usage ------------------------------------------------------------------------


def test_cost_prices_input_output_and_cache_tokens_separately() -> None:
    pricing = ModelPricing(input_per_mtok=2.0, output_per_mtok=10.0)
    u = Usage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
    )
    assert pricing.cost(u) == pytest.approx(12.0)


def test_cache_writes_cost_more_and_cache_reads_cost_less_than_input() -> None:
    pricing = ModelPricing(input_per_mtok=2.0, output_per_mtok=10.0)
    write = Usage(0, 0, cache_creation_input_tokens=1_000_000)
    read = Usage(0, 0, cache_read_input_tokens=1_000_000)
    assert pricing.cost(write) == pytest.approx(2.0 * 1.25)
    assert pricing.cost(read) == pytest.approx(2.0 * 0.10)


def test_usage_total_tokens_sums_every_kind() -> None:
    u = Usage(
        input_tokens=10, output_tokens=5, cache_creation_input_tokens=2, cache_read_input_tokens=3
    )
    assert u.total_tokens == 20


def test_usage_from_response_treats_missing_cache_fields_as_zero() -> None:
    u = Usage.from_response(
        SimpleNamespace(
            input_tokens=1,
            output_tokens=2,
            cache_creation_input_tokens=None,
            cache_read_input_tokens=None,
        )
    )
    assert (u.cache_creation_input_tokens, u.cache_read_input_tokens) == (0, 0)


# -- structured(): the happy path ------------------------------------------------------------


def test_a_valid_tool_call_is_validated_and_returned() -> None:
    client = AgentClient(
        client=fake_client([response([tool_use({"ok": True, "note": "hi"})])]), daily_cap_usd=1.0
    )
    result = client.structured(model=MODEL, system="s", user="u", output_model=Result)
    assert (result.ok, result.note) == (True, "hi")


def test_the_call_forces_the_respond_tool_and_declares_it_strict() -> None:
    fake = fake_client([response([tool_use({"ok": True, "note": "hi"})])])
    client = AgentClient(client=fake, daily_cap_usd=1.0)
    client.structured(model=MODEL, system="sys prompt", user="user msg", output_model=Result)
    kwargs = fake.messages.calls[0]
    assert kwargs["tool_choice"] == {"type": "tool", "name": "respond"}
    (tool,) = kwargs["tools"]
    assert tool["strict"] is True and tool["name"] == "respond"
    assert tool["input_schema"]["additionalProperties"] is False
    assert set(tool["input_schema"]["required"]) == {"ok", "note"}
    assert kwargs["system"] == [
        {"type": "text", "text": "sys prompt", "cache_control": {"type": "ephemeral"}}
    ]
    assert kwargs["messages"][0] == {"role": "user", "content": "user msg"}


def test_usage_and_cost_are_recorded_after_a_successful_call() -> None:
    fake = fake_client(
        [response([tool_use({"ok": True, "note": "hi"})], u=usage(1_000_000, 1_000_000))]
    )
    client = AgentClient(client=fake, daily_cap_usd=100.0)
    client.structured(model=MODEL, system="s", user="u", output_model=Result)
    # claude-haiku-4-5: $1.00/$5.00 per MTok
    assert client.run_cost_usd == pytest.approx(6.0)
    assert client.spent_usd == pytest.approx(6.0)
    assert client.run_tokens == 2_000_000
    assert len(client.calls) == 1 and client.calls[0].model == MODEL


# -- retry on an invalid result ---------------------------------------------------------------


def test_an_invalid_result_is_retried_once_then_returned_if_it_fixes_itself() -> None:
    fake = fake_client(
        [
            response([tool_use({"ok": "not-a-bool", "note": "bad"}, tool_id="t1")]),
            response([tool_use({"ok": True, "note": "fixed"}, tool_id="t2")]),
        ]
    )
    client = AgentClient(client=fake, daily_cap_usd=1.0)
    result = client.structured(model=MODEL, system="s", user="u", output_model=Result)
    assert result.note == "fixed"
    assert len(fake.messages.calls) == 2
    # the repair turn carries the bad assistant turn and an is_error tool_result tied to it
    second_messages = fake.messages.calls[1]["messages"]
    assert second_messages[1]["role"] == "assistant"
    repair = second_messages[2]["content"][0]
    assert (
        repair["type"] == "tool_result"
        and repair["tool_use_id"] == "t1"
        and repair["is_error"] is True
    )


def test_a_result_still_invalid_after_one_retry_raises_agent_error() -> None:
    fake = fake_client(
        [
            response([tool_use({"note": "missing ok"})]),
            response([tool_use({"note": "still missing"})]),
        ]
    )
    client = AgentClient(client=fake, daily_cap_usd=1.0)
    with pytest.raises(AgentError, match="could not produce a valid Result"):
        client.structured(model=MODEL, system="s", user="u", output_model=Result)
    assert len(fake.messages.calls) == 2
    # both attempts are still billed, even though the call ultimately failed
    assert len(client.calls) == 2


def test_an_extra_check_can_fail_a_structurally_valid_result() -> None:
    fake = fake_client(
        [
            response([tool_use({"ok": True, "note": "bad"})]),
            response([tool_use({"ok": True, "note": "still bad"})]),
        ]
    )
    client = AgentClient(client=fake, daily_cap_usd=1.0)

    def reject_bad(result: Result) -> None:
        if result.note == "bad" or result.note == "still bad":
            raise ValueError("note must not be 'bad'")

    with pytest.raises(AgentError, match="note must not be"):
        client.structured(
            model=MODEL, system="s", user="u", output_model=Result, extra_check=reject_bad
        )


def test_no_tool_call_at_all_is_treated_as_an_invalid_result() -> None:
    text_only = SimpleNamespace(type="text", text="I don't want to use a tool")
    fake = fake_client([response([text_only]), response([text_only])])
    client = AgentClient(client=fake, daily_cap_usd=1.0)
    with pytest.raises(AgentError, match="did not call"):
        client.structured(model=MODEL, system="s", user="u", output_model=Result)


def test_a_refusal_raises_immediately_without_retrying() -> None:
    fake = fake_client([response([], stop_reason="refusal")])
    client = AgentClient(client=fake, daily_cap_usd=1.0)
    with pytest.raises(AgentError, match="refused"):
        client.structured(model=MODEL, system="s", user="u", output_model=Result)
    assert len(fake.messages.calls) == 1


# -- errors and the cost cap -------------------------------------------------------------------


def test_an_unknown_model_is_refused_before_any_call_is_made() -> None:
    fake = fake_client([])
    client = AgentClient(client=fake, daily_cap_usd=1.0)
    with pytest.raises(AgentError, match="no pricing configured"):
        client.structured(model="gpt-5", system="s", user="u", output_model=Result)
    assert fake.messages.calls == []


def test_the_sdk_raising_an_api_error_becomes_an_agent_error() -> None:
    class Boom(FakeMessages):
        def create(self, **kwargs: Any) -> Any:
            raise anthropic.APIConnectionError(
                request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
            )

    client = AgentClient(client=SimpleNamespace(messages=Boom([])), daily_cap_usd=1.0)
    with pytest.raises(AgentError, match="request failed"):
        client.structured(model=MODEL, system="s", user="u", output_model=Result)


def test_a_client_already_over_the_cap_refuses_before_calling() -> None:
    fake = fake_client([])
    client = AgentClient(client=fake, daily_cap_usd=1.0, already_spent_usd=1.0)
    with pytest.raises(CostCapExceeded) as excinfo:
        client.structured(model=MODEL, system="s", user="u", output_model=Result)
    assert (excinfo.value.spent_usd, excinfo.value.cap_usd) == (1.0, 1.0)
    assert fake.messages.calls == []


def test_a_call_that_crosses_the_cap_blocks_the_next_one() -> None:
    fake = fake_client(
        [
            response([tool_use({"ok": True, "note": "a"})], u=usage(1_000_000, 1_000_000)),
            response([tool_use({"ok": True, "note": "b"})]),
        ]
    )
    client = AgentClient(client=fake, daily_cap_usd=5.0)  # first call alone costs $6
    client.structured(model=MODEL, system="s", user="u", output_model=Result)
    with pytest.raises(CostCapExceeded):
        client.structured(model=MODEL, system="s", user="u", output_model=Result)
    assert len(fake.messages.calls) == 1  # the second request was never sent


def test_daily_cap_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        AgentClient(client=fake_client([]), daily_cap_usd=0.0)


# -- from_settings ------------------------------------------------------------------------------


def test_from_settings_requires_an_api_key() -> None:
    from ffa.config import Settings

    settings = Settings(_env_file=None, anthropic_api_key="")  # type: ignore[call-arg]
    with pytest.raises(AgentError, match="ANTHROPIC_API_KEY"):
        AgentClient.from_settings(settings)


# -- concurrency: the cap holds across requests in flight ---------------------------------------


class SlowMessages:
    """Holds each request until released, so tests control what is in flight at once."""

    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.release = threading.Event()
        self.started = threading.Semaphore(0)
        self.calls = 0

    def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        self.started.release()
        self.release.wait(timeout=5)
        return self.reply


def test_concurrent_requests_cannot_overshoot_the_cap_together() -> None:
    # each request's worst case is about $0.06 on sonnet (6,000 output tokens at $10/M, plus the
    # prompt); with a $0.10 cap one fits, and a second in flight at once would overshoot
    reply = response([tool_use({"ok": True, "note": "fine"})], u=usage(100, 50))
    messages = SlowMessages(reply)
    client = AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=0.10)

    def request(label: str) -> Any:
        return client.astructured(
            model="claude-sonnet-5",
            system="s",
            user="u",
            output_model=Result,
            max_tokens=6_000,
            label=label,
        )

    async def both() -> list[Result | BaseException]:
        first = asyncio.create_task(request("a"))
        await asyncio.to_thread(messages.started.acquire)  # the first is now in flight
        second = asyncio.create_task(request("b"))
        await asyncio.sleep(0.05)
        messages.release.set()
        return list(await asyncio.gather(first, second, return_exceptions=True))

    first, second = asyncio.run(both())
    assert isinstance(first, Result)
    assert isinstance(second, CostCapExceeded)
    assert messages.calls == 1 and client.spent_usd < 0.10


def test_alone_a_request_starts_whenever_spend_is_under_the_cap() -> None:
    # the original rule, unchanged for sequential callers: no in-flight reservations to add up
    client = AgentClient(
        client=fake_client([response([tool_use({"ok": True, "note": "x"})])]),
        daily_cap_usd=0.10,
        already_spent_usd=0.099,
    )
    result = client.structured(
        model=MODEL, system="s", user="u", output_model=Result, max_tokens=100_000
    )
    assert result.ok


def test_every_call_records_its_label_and_latency() -> None:
    client = AgentClient(
        client=fake_client([response([tool_use({"ok": True, "note": "x"})])]), daily_cap_usd=1.0
    )
    asyncio.run(
        client.astructured(
            model=MODEL, system="s", user="u", output_model=Result, label="researcher:42"
        )
    )
    [record] = client.calls_for("researcher:42")
    assert record.latency_s >= 0 and record.usage.total_tokens == 15
    assert client.calls_for("someone-else") == []
