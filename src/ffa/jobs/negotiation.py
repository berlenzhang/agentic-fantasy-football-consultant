"""The trade negotiation simulator (prototype): acceptance odds for the Trade Analyst's picks.

For each picked proposal, ``TRADE_SIM_RUNS`` independent negotiations run concurrently against an
AI stand-in for the partner (``agents/manager_agent.py``), each at most two rounds:

1. The offer, with up to three code-generated alternatives the manager may counter with. Accept
   ends it (``accepted``); a counter ends it as a deal (``countered``) — every listed alternative
   helps me too, so my side's answer is code's, and it's yes.
2. After a rejection, if an alternative exists, I sweeten: the offer becomes the alternative that
   does the most for them, with the first round in the history. Accept is ``sweetened``; anything
   else is ``rejected``.

Runs differ only by the model's own sampling; no run sees another. A run whose model call fails
is ``failed`` and left out of the counts. The daily cost cap holds across all of them
(``AgentClient`` reserves each call). Tallies are saved as a ``trade_sim`` recommendation.
"""

import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.manager_agent import AGENT_NAME, Alternative, respond
from ffa.sim.negotiation import Outcome, Persona, SimTally, counters, offer_text
from ffa.sim.trades import Proposal
from ffa.sleeper.models import Player
from ffa.store.state import StateStore

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class NegotiationConfig:
    client: AgentClient
    model: str
    store: StateStore
    runs: int = 5
    concurrency: int = 4


@dataclass(frozen=True)
class RunResult:
    outcome: Outcome
    counter_id: int | None = None
    reasons: tuple[str, ...] = ()
    error: str | None = None


async def negotiate_once(
    client: AgentClient,
    model: str,
    persona: Persona,
    proposal: Proposal,
    pool: Sequence[Proposal],
    players: Mapping[str, Player],
    my_team: str,
) -> RunResult:
    alternatives = counters(proposal, pool)
    offer = offer_text(proposal, players, my_team)
    label = f"{AGENT_NAME}:{proposal.partner}"
    try:
        first = await respond(
            client,
            model,
            persona=persona.text(),
            offer=offer,
            alternatives=[
                Alternative(p.proposal_id, offer_text(p, players, my_team)) for p in alternatives
            ],
            label=label,
        )
        if first.decision == "accept":
            return RunResult("accepted", reasons=(first.reason,))
        if first.decision == "counter":
            return RunResult("countered", first.counter_id, (first.reason,))
        if not alternatives:
            return RunResult("rejected", reasons=(first.reason,))
        sweetener = alternatives[0]
        second = await respond(
            client,
            model,
            persona=persona.text(),
            offer=offer_text(sweetener, players, my_team),
            history=[f"You turned down this offer: {offer}", f"You said: {first.reason}"],
            label=label,
        )
    except AgentError as exc:
        return RunResult("failed", error=str(exc))
    reasons = (first.reason, second.reason)
    if second.decision == "accept":
        return RunResult("sweetened", sweetener.proposal_id, reasons)
    return RunResult("rejected", reasons=reasons)


async def _simulate(
    config: NegotiationConfig,
    targets: Sequence[Proposal],
    pool: Sequence[Proposal],
    personas: Mapping[int, Persona],
    players: Mapping[str, Player],
    my_team: str,
) -> list[list[RunResult]]:
    semaphore = asyncio.Semaphore(max(1, config.concurrency))

    async def one(p: Proposal) -> RunResult:
        async with semaphore:
            return await negotiate_once(
                config.client, config.model, personas[p.partner], p, pool, players, my_team
            )

    groups = [asyncio.gather(*(one(p) for _ in range(config.runs))) for p in targets]
    return [list(g) for g in await asyncio.gather(*groups)]


def simulate_acceptance(
    config: NegotiationConfig,
    targets: Sequence[Proposal],
    pool: Sequence[Proposal],
    personas: Mapping[int, Persona],
    players: Mapping[str, Player],
    my_team: str,
    *,
    league_id: str,
    run_id: str,
) -> dict[int, SimTally]:
    """Tallies by proposal id for every target; saved to the store as ``trade_sim``."""
    targets = [p for p in targets if p.partner in personas]
    if not targets or config.runs < 1:
        return {}
    results = asyncio.run(_simulate(config, targets, pool, personas, players, my_team))
    tallies = {}
    for proposal, runs in zip(targets, results, strict=True):
        tallies[proposal.proposal_id] = SimTally(
            proposal.proposal_id,
            proposal.partner_name,
            len(runs),
            tuple(r.outcome for r in runs),
            tuple(r.counter_id for r in runs if r.counter_id is not None),
        )
        for r in runs:
            if r.error:
                log.warning("%s: trade sim run failed: %s", league_id, r.error)
    config.store.save_recommendation(
        league_id=league_id,
        run_id=run_id,
        agent=AGENT_NAME,
        payload=[
            {
                "partner": p.partner,
                "give": list(p.give),
                "get": list(p.get),
                "model": config.model,
                "outcomes": [r.outcome for r in runs],
                "counter_ids": [r.counter_id for r in runs],
                "reasons": [list(r.reasons) for r in runs],
            }
            for p, runs in zip(targets, results, strict=True)
        ],
        sources=["simulation: trade negotiation (AI stand-ins; prototype)"],
    )
    return tallies
