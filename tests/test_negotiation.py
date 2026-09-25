"""The trade negotiation simulator: personas, offers from the partner's side, counters, the
two-round negotiation, tallies, and the trade step with it on."""

import re
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from ffa.agents.base import AgentClient
from ffa.agents.manager_agent import Alternative, ManagerAnswer, check_answer
from ffa.jobs.negotiation import NegotiationConfig, negotiate_once, simulate_acceptance
from ffa.sim.negotiation import SimTally, counters, history_facts, offer_text, persona
from ffa.sim.standings import Standing
from ffa.sim.trades import Proposal
from ffa.store.state import StateStore
from test_trades import PLAYERS, profiles, step_ctx


def usage() -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=30, output_tokens=10, cache_creation_input_tokens=0, cache_read_input_tokens=0
    )


def reply(answer: dict[str, Any]) -> SimpleNamespace:
    block = SimpleNamespace(type="tool_use", id="t", name="respond", input=answer)
    return SimpleNamespace(content=[block], usage=usage(), stop_reason="tool_use")


def proposal(pid: int, partner: int, partner_gain: float, give_value: int = 5000) -> Proposal:
    return Proposal(
        pid,
        "one_for_one",
        partner,
        f"Team {partner}",
        ("my_wr2",),
        ("their_rb1",),
        give_value,
        5000,
        12.3,  # my gain: never shown to the partner
        partner_gain,
        2,
    )


class Manager:
    """A scripted manager: round one answers ``first`` (counter: the first listed alternative),
    round two (a sweetened offer, with history) answers ``second``."""

    def __init__(self, first: str, second: str = "reject", pause: float = 0.0) -> None:
        self.first, self.second, self.pause = first, second, pause
        self.calls: list[dict[str, Any]] = []
        self.lock = threading.Lock()
        self.in_flight = self.peak = 0

    def create(self, **kwargs: Any) -> Any:
        with self.lock:
            self.calls.append(kwargs)
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        time.sleep(self.pause)
        with self.lock:
            self.in_flight -= 1
        prompt = kwargs["messages"][0]["content"]
        listed = [int(i) for i in re.findall(r"^(\d+): ", prompt, re.M)]
        decision = self.second if "So far:" in prompt else self.first
        return reply(
            {
                "decision": decision,
                "counter_id": listed[0] if decision == "counter" else -1,
                "reason": f"I {decision}.",
            }
        )


def client(messages: Any) -> AgentClient:
    return AgentClient(client=SimpleNamespace(messages=messages), daily_cap_usd=5.0)


# -- what a simulated manager is told -------------------------------------------------------------


def test_the_persona_comes_from_needs_standing_and_history() -> None:
    rival = profiles()[2]
    standing = Standing(1, 2, "Rival Two", 3, 1, 0, 400.0)
    p = persona(rival, standing, 3, PLAYERS, {"their_qb": 5800, "their_rb1": 5000})
    text = p.text()
    assert text.startswith("You manage Rival Two.")
    assert "Record 3-1, 1 of 3 in the standings." in text
    assert "short of starters: WR." in text and "on the bench: RB." in text
    assert "Your most valuable players: First their_qb (QB, BUF), First their_rb1" in text
    assert "Trades this season: 4" in text and "Waiver-wire activity: high" in text
    assert history_facts({}) == ["No transaction history recorded for this manager yet."]


def test_the_offer_is_told_from_their_side_without_my_gain() -> None:
    text = offer_text(proposal(0, 2, 4.5), PLAYERS, "Me")
    assert text.startswith("Me offers you First my_wr2 (WR, CIN) for your First their_rb1")
    assert "you would receive 5000, you would send 5000" in text
    assert "change by +4.5" in text and "12.3" not in text


def test_counters_are_my_other_offers_to_them_that_do_more_for_them() -> None:
    offer = proposal(0, 2, 1.0)
    pool = [
        offer,
        proposal(1, 2, 3.0),
        proposal(2, 2, 0.5),  # worse for them
        proposal(3, 3, 9.0),  # another manager
        proposal(4, 2, 1.0, give_value=5600),  # same gain, more value to them
        proposal(5, 2, 2.0),
        proposal(6, 2, 4.0),
    ]
    assert [p.proposal_id for p in counters(offer, pool)] == [6, 1, 5]  # best for them, max 3


@pytest.mark.parametrize(
    ("answer", "alternatives", "problem"),
    [
        ({"decision": "counter", "counter_id": 9, "reason": "x"}, [1], "must be one of"),
        ({"decision": "counter", "counter_id": 1, "reason": "x"}, [], "no alternatives"),
        ({"decision": "accept", "counter_id": 1, "reason": "x"}, [1], "-1 unless"),
        ({"decision": "reject", "counter_id": -1, "reason": " "}, [], "one sentence"),
    ],
)
def test_a_manager_can_only_counter_with_a_listed_alternative(
    answer: dict[str, Any], alternatives: list[int], problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        check_answer(
            ManagerAnswer.model_validate(answer), [Alternative(i, "t") for i in alternatives]
        )


# -- one negotiation ------------------------------------------------------------------------------


PERSONA = persona(profiles()[2], None, 3, PLAYERS, {})
OFFER = proposal(0, 2, 1.0)
POOL = [OFFER, proposal(1, 2, 3.0), proposal(2, 2, 2.0)]


def once(messages: Any, pool: list[Proposal] = POOL) -> Any:
    import asyncio

    return asyncio.run(
        negotiate_once(client(messages), "claude-haiku-4-5", PERSONA, OFFER, pool, PLAYERS, "Me")
    )


@pytest.mark.parametrize(
    ("first", "second", "outcome", "counter_id", "calls"),
    [
        ("accept", "-", "accepted", None, 1),
        ("counter", "-", "countered", 1, 1),
        ("reject", "accept", "sweetened", 1, 2),  # sweetener: the alternative best for them
        ("reject", "reject", "rejected", None, 2),
    ],
)
def test_a_negotiation_runs_at_most_two_rounds(
    first: str, second: str, outcome: str, counter_id: int | None, calls: int
) -> None:
    messages = Manager(first, second)
    result = once(messages)
    assert (result.outcome, result.counter_id, len(messages.calls)) == (outcome, counter_id, calls)
    if calls == 2:
        sweetened = messages.calls[1]["messages"][0]["content"]
        assert "You turned down this offer: Me offers you" in sweetened
        assert "Alternatives you could counter with" not in sweetened


def test_no_alternatives_means_a_rejection_ends_it() -> None:
    messages = Manager("reject", "accept")
    assert once(messages, [OFFER]).outcome == "rejected" and len(messages.calls) == 1


def test_a_failed_run_is_failed_not_a_guess() -> None:
    class Broken:
        def create(self, **kwargs: Any) -> Any:
            return reply({"decision": "counter", "counter_id": 99, "reason": "x"})

    result = once(Broken())
    assert result.outcome == "failed" and result.error


# -- tallies --------------------------------------------------------------------------------------


def test_runs_are_concurrent_counted_by_code_and_saved(tmp_path: Any) -> None:
    store = StateStore(tmp_path / "s.sqlite")
    run_id = store.start_run("L", "trade_ideas")
    messages = Manager("reject", "accept", pause=0.03)
    config = NegotiationConfig(client(messages), "claude-haiku-4-5", store, runs=4, concurrency=4)
    tallies = simulate_acceptance(
        config, [OFFER], POOL, {2: PERSONA}, PLAYERS, "Me", league_id="L", run_id=run_id
    )
    assert messages.peak == 4
    tally = tallies[0]
    assert tally.outcomes == ("sweetened",) * 4 and tally.counter_ids == (1,) * 4
    text = tally.phrase({p.proposal_id: p for p in POOL}, PLAYERS)
    assert (
        "accepts as proposed in 0 of 4 runs; a deal in 4 of 4 (0 by their counter, 4 after" in text
    )
    assert "Most common alternative (4x): you send First my_wr2" in text
    [saved] = store.recommendations_for_run(run_id)
    assert saved.agent == "trade_sim" and saved.payload[0]["outcomes"] == ["sweetened"] * 4


def test_failed_runs_are_left_out_of_the_odds() -> None:
    tally = SimTally(0, "Team 2", 3, ("accepted", "failed", "rejected"), ())
    text = tally.phrase({}, PLAYERS)
    assert "accepts as proposed in 1 of 2 runs; a deal in 1 of 2." in text
    assert "1 run(s) failed and aren't counted." in text
    assert SimTally(0, "T", 1, ("failed",), ()).phrase({}, PLAYERS).endswith("couldn't run.")


# -- the trade step -------------------------------------------------------------------------------


def test_trade_ideas_carry_simulated_acceptance_odds(tmp_path: Any) -> None:
    from ffa.jobs.steps import TRADE_SIM_SOURCE, trade_step

    ctx, inputs, _ = step_ctx(tmp_path)
    managers = Manager("accept")
    sim = NegotiationConfig(client(managers), "claude-haiku-4-5", inputs.store, runs=3)
    extras = trade_step(ctx, replace(inputs, negotiation=sim))
    [idea] = extras.watch
    assert (
        "Simulated negotiation (prototype, AI stand-in for Team 2): accepts as proposed in "
        "3 of 3 runs; a deal in 3 of 3." in idea.detail
    )
    assert TRADE_SIM_SOURCE in idea.sources
    prompt = managers.calls[0]["messages"][0]["content"]
    assert prompt.startswith("Your team:\nYou manage Team 2.")
    assert "It fills your RB need." not in prompt  # never the Trade Analyst's reasoning
    agents = [r.agent for r in inputs.store.recommendations_for_run(ctx.run_id)]
    assert agents == ["trade_analyst", "trade_sim"]


def test_off_means_no_simulation(tmp_path: Any) -> None:
    from ffa.jobs.steps import trade_step

    ctx, inputs, _ = step_ctx(tmp_path)
    [idea] = trade_step(ctx, inputs).watch
    assert "Simulated negotiation" not in idea.detail
