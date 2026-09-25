"""The Roster Auditor against a fake Anthropic client: it orders code's findings and picks
code's fixes, or none."""

from types import SimpleNamespace
from typing import Any

import pytest

from ffa.agents.auditor_agent import fallback_report, write_report
from ffa.agents.base import AgentClient, AgentError
from ffa.sim.audit import Finding, Fix

MONITOR = Fix(2, "monitor", "no move now: keep an eye on it")
FINDINGS = [
    Finding(
        0,
        "thin",
        "RB",
        "Thin at RB",
        ("1 above replacement",),
        ("rb2",),
        (
            Fix(0, "waiver_add", "add Free Back (+12.0)", "fa", "wr9", None, 12.0),
            Fix(
                1,
                "trade_target",
                "trade for Star Back from Rival Two (+30.0 ...)",
                "sb",
                None,
                "Rival Two",
                30.0,
            ),
            MONITOR,
        ),
        ("ros",),
        30.0,
    ),
    Finding(
        1,
        "tough_schedule",
        "WR",
        "WR1 faces a tough schedule",
        ("rank 27 of 32",),
        ("wr1",),
        (Fix(0, "monitor", "no move now: keep an eye on it"),),
        ("stats",),
        0.0,
    ),
]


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


def report(messages: Messages) -> Any:
    client = AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0)
    return write_report(client, "claude-sonnet-5", FINDINGS)


GOOD = {
    "finding_ids": [0, 1],
    "fix_ids": [0, -1],
    "notes": ["Add Free Back before your RBs run out.", "Too early to act on the schedule."],
}


def test_the_agent_orders_findings_and_picks_a_fix_or_none() -> None:
    messages = Messages(reply(GOOD))
    result = report(messages)
    first, second = result.items
    assert (first.rank, first.finding.kind, first.fix.kind) == (1, "thin", "waiver_add")
    assert second.fix is None and result.agent_called
    prompt = messages.calls[0]["messages"][0]["content"]
    assert "Finding 0 [thin, RB]: Thin at RB" in prompt and "Fix 1 [trade_target]" in prompt
    assert "Fix 2 [monitor]" not in prompt  # "no move" is -1, not an option to pick


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"fix_ids": [2, -1]}, "fix 2 is not one of"),
        ({"finding_ids": [0, 0]}, "exactly once"),
        ({"notes": ["x", ""]}, "note is empty"),
    ],
)
def test_a_fix_or_finding_that_doesnt_exist_is_rejected(
    change: dict[str, Any], problem: str
) -> None:
    bad = {**GOOD, **change}
    with pytest.raises(AgentError, match=problem):
        report(Messages(reply(bad), reply(bad)))


def test_the_fallback_takes_codes_order_and_first_real_fix() -> None:
    result = fallback_report(FINDINGS)
    assert [(i.rank, i.fix.kind if i.fix else None) for i in result.items] == [
        (1, "waiver_add"),
        (2, None),
    ]
    assert result.items[1].note.endswith("No move stands out yet.")
