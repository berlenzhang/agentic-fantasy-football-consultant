"""The Waiver agent: ranks code-built waiver options, picks a bid tier for each, and says why.

Everything it chooses among is code's (CLAUDE.md rule 1): the options (``sim/waivers.py``: who
to add, who to drop, projected season points gained, this week's win probability before and
after), and the bid tiers (dollar ranges computed from the league's FAAB budget and what I have
left, or claim/wait for a waiver-priority league). It orders the options, picks one offered
tier per option — "pass" included — and writes a one-to-two sentence rationale grounded in the
option's own reasons and numbers, optionally citing one numbered evidence item (news about the
player) by number. It never proposes a player, a drop, or a dollar figure of its own.

Sources on the result (rule 4) are code's: the option's reasons' sources, plus the cited
evidence item's own URL. If the model can't produce a valid answer, :func:`fallback_advice`
ranks by projected season points with a default tier, and says the agent didn't run.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from ffa.agents.base import AgentClient
from ffa.agents.evidence import Evidence
from ffa.sim.waivers import BidTier, ClaimOption, WaiverState
from ffa.sleeper.models import Player

AGENT_NAME = "waiver"

SYSTEM_PROMPT = (
    "You rank fantasy football waiver options for one manager. Code built every option (a "
    "free agent to add and, if needed, a player to drop), computed every number you see, and "
    "listed the bid tiers this league allows. For every option:\n"
    "- give it a rank (list option ids best first; include every option exactly once),\n"
    "- pick exactly one of the offered tiers by name ('pass' means don't claim him),\n"
    "- write one or two sentences saying why, using only the option's own reasons, its "
    "numbers, and at most one numbered evidence item about that option's add or drop "
    "(give its number in evidence_ids, or -1 for none).\n"
    "Rules: never calculate anything, never state a number or fact that isn't in the input, "
    "never suggest a player or a dollar amount that isn't offered. Bigger tiers are for "
    "options whose season gain is large compared with the others; a one-week streaming option "
    "rarely deserves more than the smallest tier. If an option isn't worth a roster spot, "
    "choose 'pass' and say so plainly rather than inventing a reason to claim him."
)


class WaiverAgentAnswer(BaseModel):
    """Flat, equal-length parallel arrays — see agents/base.py's module docstring."""

    model_config = ConfigDict(extra="forbid")

    option_ids: list[int]
    tiers: list[str]
    rationales: list[str]
    evidence_ids: list[int]  # -1: no evidence cited for that option

    @model_validator(mode="after")
    def _same_length(self) -> "WaiverAgentAnswer":
        sizes = {
            len(self.option_ids),
            len(self.tiers),
            len(self.rationales),
            len(self.evidence_ids),
        }
        if len(sizes) != 1:
            raise ValueError("option_ids, tiers, rationales, evidence_ids must be the same length")
        return self


@dataclass(frozen=True)
class RankedOption:
    rank: int  # 1 is the best
    option: ClaimOption
    tier: BidTier
    rationale: str
    sources: tuple[str, ...]
    # The waiver agent doesn't rate its own confidence; options start neutral, and the Skeptic
    # can lower it (agents/skeptic.py).
    confidence: Literal["low", "medium", "high"] = "medium"


@dataclass(frozen=True)
class WaiverAdvice:
    ranked: list[RankedOption]
    agent_called: bool
    note: str | None = None  # set when the fallback ranked instead of the agent


def advise_waivers(
    client: AgentClient,
    model: str,
    options: Sequence[ClaimOption],
    state: WaiverState,
    tiers: Sequence[BidTier],
    players: Mapping[str, Player],
    evidence: Sequence[Evidence] = (),
) -> WaiverAdvice:
    """Rank ``options``. No options, no call (rule 3). Raises ``AgentError`` like every agent;
    callers fall back to :func:`fallback_advice`."""
    if not options:
        return WaiverAdvice([], agent_called=False)
    by_name: dict[str, BidTier] = {t.name: t for t in tiers}
    teams = {p: players[p].team if p in players else None for o in options for p in _ids(o)}

    def check(answer: WaiverAgentAnswer) -> None:
        problems = []
        want = set(range(len(options)))
        if set(answer.option_ids) != want or len(answer.option_ids) != len(want):
            problems.append(f"option_ids must list each of 0..{len(options) - 1} exactly once")
        for oid, tier, rationale, eid in zip(
            answer.option_ids, answer.tiers, answer.rationales, answer.evidence_ids, strict=True
        ):
            if tier not in by_name:
                problems.append(f"option {oid}: tier {tier!r} is not offered ({sorted(by_name)})")
            if not rationale.strip():
                problems.append(f"option {oid}: rationale is empty")
            if eid != -1:
                if not 0 <= eid < len(evidence):
                    problems.append(f"option {oid}: evidence {eid} does not exist")
                elif oid in want and not evidence[eid].concerns(_ids(options[oid]), teams):
                    problems.append(f"option {oid}: evidence {eid} is not about its add or drop")
        if problems:
            raise ValueError("; ".join(problems))

    answer = client.structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(options, state, tiers, players, evidence),
        output_model=WaiverAgentAnswer,
        max_tokens=4096,
        extra_check=check,
    )
    ranked = []
    for rank, (oid, tier, rationale, eid) in enumerate(
        zip(answer.option_ids, answer.tiers, answer.rationales, answer.evidence_ids, strict=True),
        start=1,
    ):
        option = options[oid]
        sources = [r.source for r in option.reasons]
        if eid != -1:
            sources.append(evidence[eid].url)
        ranked.append(
            RankedOption(
                rank, option, by_name[tier], rationale.strip(), tuple(dict.fromkeys(sources))
            )
        )
    return WaiverAdvice(ranked, agent_called=True)


def fallback_advice(
    options: Sequence[ClaimOption], tiers: Sequence[BidTier], reason: str
) -> WaiverAdvice:
    """Code's ranking when the agent can't run: by projected season points (streams, which have
    none, after claims), each at a default tier — the smallest real bid, or a priority claim."""
    names = {t.name: t for t in tiers}
    default = names.get("low") or names.get("minimum") or names.get("claim") or tiers[0]
    stream = names.get("minimum") or names.get("wait") or tiers[0]

    def key(o: ClaimOption) -> tuple[int, float]:
        return (
            o.kind == "stream",
            -(o.season_gain if o.season_gain is not None else o.week_gain or 0),
        )

    ranked = [
        RankedOption(
            rank,
            option,
            stream if option.kind == "stream" else default,
            "Ranked by projected points gained; the waiver agent didn't run.",
            tuple(dict.fromkeys(r.source for r in option.reasons)),
        )
        for rank, option in enumerate(sorted(options, key=key), start=1)
    ]
    return WaiverAdvice(ranked, agent_called=False, note=reason)


def _ids(option: ClaimOption) -> set[str]:
    return {option.add} | ({option.drop} if option.drop else set())


def _who(pid: str, players: Mapping[str, Player]) -> str:
    player = players.get(pid)
    if player is None:
        return pid
    return f"{player.display_name} ({player.position or '?'}, {player.team or 'no team'})"


def _prompt(
    options: Sequence[ClaimOption],
    state: WaiverState,
    tiers: Sequence[BidTier],
    players: Mapping[str, Player],
    evidence: Sequence[Evidence],
) -> str:
    lines = [state.describe(), "", "Offered tiers:"]
    lines += [f"- {t.name}: {t.label}" for t in tiers]
    lines += ["", "Options:"]
    for o in options:
        drop = _who(o.drop, players) if o.drop else "nobody (an open roster spot)"
        numbers = []
        if o.season_gain is not None:
            numbers.append(f"rest of season {o.season_gain:+.1f} projected lineup points")
        if o.week_gain is not None:
            numbers.append(f"this week {o.week_gain:+.1f}")
        if o.win_before is not None and o.win_after is not None:
            numbers.append(f"win probability this week {o.win_before:.0%} -> {o.win_after:.0%}")
        lines.append(f"Option {o.option_id} [{o.kind}]: add {_who(o.add, players)}; drop {drop}")
        lines.append(f"  Value: {'; '.join(numbers) or 'not computed'}")
        lines += [f"  Why surfaced: {r.detail}" for r in o.reasons]
    if evidence:
        lines += ["", "Evidence:"]
        for i, item in enumerate(evidence):
            about = _who(item.player_id, players) if item.player_id else f"team {item.team}"
            lines.append(f"Evidence {i} [{item.kind}] about {about} — {item.source}: {item.text}")
    return "\n".join(lines)
