"""The Trade Analyst agent: picks the best of code's trade proposals and drafts the message.

Code (``sim/trades.py``) builds every proposal — who goes each way, from which partner — and
scores it: FantasyCalc value fairness, rest-of-season projected lineup points for both teams,
this week's win probability. Code also states each side's needs and surplus and the partner's
trading history. This agent only picks up to :data:`MAX_PICKS` of them, best first, writes why
each is good for me, and drafts a short, friendly message to the partner that pitches it on
their needs. It never changes a proposal or states a number (rule 1).

Checked in code before a draft is accepted: every player in the trade is named in it, and it
quotes no trade value (FantasyCalc's figures would need attribution in a message a league-mate
reads, and a pitch doesn't need them). If the model can't produce a valid answer,
:func:`fallback_picks` takes code's top proposals with a plain template message.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, model_validator

from ffa.agents.base import AgentClient
from ffa.data.fantasycalc import ATTRIBUTION
from ffa.sim.trades import Proposal, TeamProfile
from ffa.sleeper.models import Player

AGENT_NAME = "trade_analyst"
MAX_PICKS = 3
_VALUE_NUMBER = re.compile(r"\b\d{4,}\b")  # FantasyCalc values run in the thousands

SYSTEM_PROMPT = (
    "You are one fantasy football manager's trade analyst. Code built every numbered trade "
    "proposal and computed every number: FantasyCalc trade values for each side and how even "
    "they are, the rest-of-season projected lineup points each team gains or loses, and my win "
    "probability this week before and after. Choose up to three proposals, best first, weighing "
    "how much each helps me, how fair it is, whether it also helps the partner (fills their "
    "need), and whether that manager actually makes trades. For each, write:\n"
    "- a rationale for me: one or two sentences, using only the facts given;\n"
    "- a message draft to the partner, ready to send in the league chat: short, friendly, "
    "naming every player in the deal, and pitching it on what their roster needs.\n"
    "Rules: never change a proposal, never calculate anything, never state a fact that isn't "
    "given, and never quote a trade value or projection number in the message. If no proposal "
    "is worth sending, choose the single best one and say plainly in the rationale that it's "
    "marginal."
)


@dataclass(frozen=True)
class TradePick:
    rank: int
    proposal: Proposal
    rationale: str
    message: str


@dataclass(frozen=True)
class TradeAdvice:
    picks: list[TradePick]
    agent_called: bool


class TradeAnswer(BaseModel):
    """Flat, equal-length parallel arrays — see agents/base.py's module docstring."""

    model_config = ConfigDict(extra="forbid")

    proposal_ids: list[int]
    rationales: list[str]
    messages: list[str]

    @model_validator(mode="after")
    def _same_length(self) -> "TradeAnswer":
        if not len(self.proposal_ids) == len(self.rationales) == len(self.messages):
            raise ValueError("proposal_ids, rationales, and messages must be the same length")
        return self


def _surname(pid: str, players: Mapping[str, Player]) -> str:
    player = players.get(pid)
    if player is None:
        return pid
    return (player.last_name or player.display_name.split()[-1]).strip()


def pick_trades(
    client: AgentClient,
    model: str,
    proposals: Sequence[Proposal],
    me: TeamProfile,
    profiles: Mapping[int, TeamProfile],
    players: Mapping[str, Player],
) -> TradeAdvice:
    """Choose and pitch. No proposals, no call (rule 3). Raises ``AgentError``."""
    if not proposals:
        return TradeAdvice([], agent_called=False)
    by_id = {p.proposal_id: p for p in proposals}

    def check(answer: TradeAnswer) -> None:
        problems = []
        ids = answer.proposal_ids
        if not 1 <= len(ids) <= MAX_PICKS or len(set(ids)) != len(ids):
            problems.append(f"choose 1 to {MAX_PICKS} different proposals")
        for pid, rationale, message in zip(ids, answer.rationales, answer.messages, strict=True):
            proposal = by_id.get(pid)
            if proposal is None:
                problems.append(f"proposal {pid} does not exist")
                continue
            if not rationale.strip() or not message.strip():
                problems.append(f"proposal {pid}: rationale and message are both required")
            missing = [
                _surname(p, players)
                for p in (*proposal.give, *proposal.get)
                if _surname(p, players).casefold() not in message.casefold()
            ]
            if missing:
                problems.append(f"proposal {pid}: the message must name {', '.join(missing)}")
            if _VALUE_NUMBER.search(message):
                problems.append(f"proposal {pid}: the message must not quote a trade value")
        if problems:
            raise ValueError("; ".join(problems))

    answer = client.structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(proposals, me, profiles, players),
        output_model=TradeAnswer,
        max_tokens=2500,
        extra_check=check,
    )
    picks = [
        TradePick(rank, by_id[pid], rationale.strip(), message.strip())
        for rank, (pid, rationale, message) in enumerate(
            zip(answer.proposal_ids, answer.rationales, answer.messages, strict=True), start=1
        )
    ]
    return TradeAdvice(picks, agent_called=True)


def fallback_picks(proposals: Sequence[Proposal], players: Mapping[str, Player]) -> TradeAdvice:
    """Code's top proposals with a plain template message."""
    picks = []
    for rank, p in enumerate(proposals[:MAX_PICKS], start=1):
        give = " and ".join(_display(x, players) for x in p.give)
        get = " and ".join(_display(x, players) for x in p.get)
        picks.append(
            TradePick(
                rank,
                p,
                f"Ranked by projected points gained (the trade analyst didn't run): "
                f"{p.my_gain:+.1f} for you, {p.partner_gain:+.1f} for {p.partner_name}.",
                f"Hi {p.partner_name}, would you be open to {give} for {get}? "
                "Happy to talk it through.",
            )
        )
    return TradeAdvice(picks, agent_called=False)


def _display(pid: str, players: Mapping[str, Player]) -> str:
    player = players.get(pid)
    return player.display_name if player else pid


def _who(pid: str, players: Mapping[str, Player]) -> str:
    player = players.get(pid)
    if player is None:
        return pid
    return f"{player.display_name} ({player.position or '?'}, {player.team or 'FA'})"


def _prompt(
    proposals: Sequence[Proposal],
    me: TeamProfile,
    profiles: Mapping[int, TeamProfile],
    players: Mapping[str, Player],
) -> str:
    lines = [
        f"My needs: {', '.join(me.needs) or 'none'}; my surplus: {', '.join(me.surplus) or 'none'}",
        f"({ATTRIBUTION})",
        "",
    ]
    for p in proposals:
        them = profiles[p.partner]
        trades = them.tendencies.get("trades")
        habits = (
            f"{trades} trades this season, {them.tendencies.get('activity', '?')} activity"
            if trades is not None
            else "no trading history recorded"
        )
        lines.append(f"Proposal {p.proposal_id} [{p.kind}] with {p.partner_name} ({habits})")
        lines.append(f"  I send: {', '.join(_who(x, players) for x in p.give)}")
        lines.append(f"  I get: {', '.join(_who(x, players) for x in p.get)}")
        lines.append(
            f"  Their needs: {', '.join(them.needs) or 'none'}; "
            f"their surplus: {', '.join(them.surplus) or 'none'}"
        )
        lines.append(
            f"  Values: I send {p.give_value}, I get {p.get_value} "
            f"(fairness {p.fairness:.0%}; 100% is even)"
        )
        lines.append(
            f"  Rest of season: {p.my_gain:+.1f} projected lineup points for me, "
            f"{p.partner_gain:+.1f} for them"
        )
        if p.win_before is not None and p.win_after is not None:
            lines.append(f"  My win probability this week: {p.win_before:.0%} -> {p.win_after:.0%}")
    return "\n".join(lines)
