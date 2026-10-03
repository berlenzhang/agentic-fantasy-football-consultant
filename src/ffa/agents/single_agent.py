"""A single-agent lineup picker: the backtest's comparison for the multi-agent pipeline.

Not used by any live job. It gets, in one request, everything the multi-agent pipeline spreads
across its agents — the week's injury report, usage trends, matchup facts, and the betting line
for every rostered player, as numbered facts — plus the Matchup Scout's candidate lineups with
their simulated win probabilities, and picks one candidate. No researchers, no separate Lineup
agent, no Skeptic, no forecasters.

Same rules as the others: it only chooses among code's candidates (rule 1); keeping candidate 0,
the optimizer's pick, is the default, and any other pick must cite the facts it rests on (rules 3
and 4). With no facts at all, code keeps candidate 0 without a call.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ffa.agents.base import AgentClient
from ffa.agents.forecasters import ForecastFact
from ffa.sim.scout import ScoutReport
from ffa.sleeper.models import Player

AGENT_NAME = "single_agent"

SYSTEM_PROMPT = (
    "You are a fantasy football manager's lineup adviser. Code built every candidate lineup and "
    "simulated each one's win probability from consensus projections; candidate 0 is the "
    "projections' own pick. You also get numbered facts: the injury report, usage trends, "
    "matchups, and betting lines. Keep candidate 0 unless a fact shows the projections are "
    "missing something that changes the answer; to pick another, cite the fact ids it rests on. "
    "Never calculate anything or state a fact that isn't given."
)


@dataclass(frozen=True)
class SinglePick:
    candidate_id: int
    reason: str
    fact_ids: tuple[str, ...]
    called: bool


class SingleAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: int
    reason: str
    fact_ids: list[str]
    confidence: Literal["low", "medium", "high"]


def _who(players: Mapping[str, Player], pid: str) -> str:
    p = players.get(pid)
    return f"{p.display_name} ({p.position or '?'}, {p.team or 'no team'})" if p else pid


def _prompt(
    report: ScoutReport, facts: Sequence[ForecastFact], players: Mapping[str, Player]
) -> str:
    top = report.top
    lines = ["Candidates:"]
    for c in report.candidates:
        starts = ", ".join(_who(players, p) for p in sorted(c.starters))
        line = f"Candidate {c.candidate_id}: starts {starts}; "
        line += f"win probability {c.win_probability:.0%}"
        if c.candidate_id != top.candidate_id:
            gained = ", ".join(_who(players, p) for p in sorted(c.starters - top.starters))
            lost = ", ".join(_who(players, p) for p in sorted(top.starters - c.starters))
            line += f" (vs candidate 0: starts {gained} instead of {lost})"
        lines.append(line)
    lines += ["", "Facts:", *(f"{f.fact_id}: {f.text}" for f in facts)]
    return "\n".join(lines)


def pick_lineup(
    client: AgentClient,
    model: str,
    report: ScoutReport,
    facts: Sequence[ForecastFact],
    players: Mapping[str, Player],
) -> SinglePick:
    """Raises ``AgentError`` when the model can't produce a valid pick."""
    if not facts:
        return SinglePick(0, "No change from projections.", (), called=False)
    ids = {c.candidate_id for c in report.candidates if c.candidate_id is not None}
    known = {f.fact_id for f in facts}

    def check(answer: SingleAnswer) -> None:
        if answer.candidate_id not in ids:
            raise ValueError(f"candidate_id must be one of {sorted(ids)}")
        unknown = [f for f in answer.fact_ids if f not in known]
        if unknown:
            raise ValueError(f"{unknown} are not given facts")
        if answer.candidate_id != 0 and not answer.fact_ids:
            raise ValueError("a pick other than candidate 0 must cite the facts it rests on")

    answer = client.structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(report, facts, players),
        output_model=SingleAnswer,
        max_tokens=800,
        extra_check=check,
        label=AGENT_NAME,
    )
    return SinglePick(
        answer.candidate_id, answer.reason.strip(), tuple(answer.fact_ids), called=True
    )
