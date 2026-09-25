"""A simulated league manager answering a trade offer (the trade negotiation simulator; prototype).

It plays one rival manager, from a persona code built (``sim/negotiation.py``: record, roster
needs and surplus, most valuable players, transaction history) and sees only what that manager
would: the offer from their side and, in the first round, a short list of alternatives they may
counter with — all code-generated proposals (rule 1). It answers ``accept``, ``reject``, or
``counter`` (naming one listed alternative), with one sentence in the manager's voice. It never
sees my side's gain, the Trade Analyst's reasoning, or another run's answer.

Checked in code: a counter names a listed alternative; accept and reject name none; the second
round (a sweetened offer) has no counters.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ffa.agents.base import AgentClient

AGENT_NAME = "trade_sim"

Decision = Literal["accept", "reject", "counter"]

SYSTEM_PROMPT = (
    "You are role-playing one fantasy football manager in a league, deciding on a trade offer "
    "from a league-mate. Decide as this particular manager plausibly would, given the facts "
    "about their team and how they have behaved in this league: a manager who rarely trades "
    "turns most offers down; one short at a position values help there; everyone is wary of "
    "giving up more value than they get. Answer one decision:\n"
    "- accept: take the offer as it stands;\n"
    "- reject: turn it down;\n"
    "- counter: propose one of the listed alternatives instead (give its id). Only when "
    "alternatives are listed.\n"
    "Give one sentence of reason in the manager's voice. Use only the facts given; never "
    "calculate anything or invent players or numbers."
)


@dataclass(frozen=True)
class Alternative:
    alt_id: int  # the proposal's id
    text: str  # from the manager's side, code-written


@dataclass(frozen=True)
class Response:
    decision: Decision
    counter_id: int | None
    reason: str


class ManagerAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Decision
    counter_id: int  # -1 unless countering
    reason: str


def check_answer(answer: ManagerAnswer, alternatives: Sequence[Alternative]) -> None:
    ids = {a.alt_id for a in alternatives}
    if answer.decision == "counter":
        if not ids:
            raise ValueError("there are no alternatives to counter with: accept or reject")
        if answer.counter_id not in ids:
            raise ValueError(f"counter_id must be one of {sorted(ids)}")
    elif answer.counter_id != -1:
        raise ValueError("counter_id is -1 unless the decision is counter")
    if not answer.reason.strip():
        raise ValueError("give one sentence of reason")


def _prompt(
    persona: str, offer: str, alternatives: Sequence[Alternative], history: Sequence[str]
) -> str:
    lines = ["Your team:", persona, ""]
    if history:
        lines += ["So far:", *(f"- {h}" for h in history), ""]
    lines += ["The offer now in front of you:", offer]
    if alternatives:
        lines += ["", "Alternatives you could counter with:"]
        lines += [f"{a.alt_id}: {a.text}" for a in alternatives]
    return "\n".join(lines)


async def respond(
    client: AgentClient,
    model: str,
    *,
    persona: str,
    offer: str,
    alternatives: Sequence[Alternative] = (),
    history: Sequence[str] = (),
    label: str = AGENT_NAME,
) -> Response:
    """One manager's answer to one offer. Raises ``AgentError`` (the run counts as failed)."""
    answer = await client.astructured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(persona, offer, alternatives, history),
        output_model=ManagerAnswer,
        max_tokens=300,
        extra_check=lambda a: check_answer(a, alternatives),
        label=label,
    )
    return Response(
        answer.decision,
        answer.counter_id if answer.decision == "counter" else None,
        answer.reason.strip(),
    )
