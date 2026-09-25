"""Three forecasters for close start/sit calls: usage, matchup, and game script.

Only for the Scout's close calls (``sim/scout.py``: a candidate lineup within
``LINEUP_CLOSE_CALL_GAP`` of the optimizer's pick), where the projections alone barely separate
two choices. Each close call is a question with two sides: side A starts the players the
optimizer's pick starts, side B starts the alternative's instead.

**Independent by construction.** Each forecaster is its own request with its own system prompt
and its own fact sheet, built by code for that approach only: *usage* sees nflverse targets plus
carries, *matchup* sees the opponent's fantasy points allowed to the position and notable
weather, *game script* sees the betting line (spread, total, implied team points). None sees
another's facts, answer, or reasoning, and all run concurrently, so none can go first.

Each answers ``A``, ``B``, or ``no_edge`` (rule 3: its facts don't separate the sides), citing its
own fact ids for a pick. It never states a number that isn't in its facts (rule 1). A forecaster
with no facts at all for the players in question abstains without a call.

**Agreement is the confidence** (:func:`consensus`, code): every forecaster that picked a side
picked the same one — three is high confidence, two medium, one low; any split is a
**coin flip**; no picks at all is "no edge: no change from projections".
"""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ffa.agents.base import AgentClient, AgentError

AGENT_NAME = "forecasters"

Approach = Literal["usage", "matchup", "game_script"]
APPROACHES: tuple[Approach, ...] = ("usage", "matchup", "game_script")
Pick = Literal["A", "B", "no_edge"]
Verdict = Literal["favor_a", "favor_b", "coin_flip", "no_edge"]
Confidence = Literal["high", "medium", "low"]

LABELS: Mapping[Approach, str] = {
    "usage": "usage",
    "matchup": "matchup",
    "game_script": "game script",
}

_LENS: Mapping[Approach, str] = {
    "usage": (
        "Your only lens is usage: how many opportunities (targets plus carries) each player is "
        "getting, and which way that is trending. A growing role is upside the projection may lag."
    ),
    "matchup": (
        "Your only lens is the matchup: how many fantasy points each player's opponent allows to "
        "his position, and weather that could hurt passing or kicking."
    ),
    "game_script": (
        "Your only lens is game script, read from the betting line: a big favorite tends to run "
        "late, an underdog tends to throw while trailing, a high total means more scoring to go "
        "around, and a high implied team total means more touchdown chances."
    ),
}


def system_prompt(approach: Approach) -> str:
    return (
        "You are one of several independent forecasters on a fantasy football start/sit call. "
        "The projections rate the two sides nearly even. " + _LENS[approach] + "\n"
        "Using only the numbered facts given, answer which side is more likely to score more "
        "fantasy points this week: A or B. If your facts don't clearly separate the sides, answer "
        "no_edge — that is the right answer whenever the evidence is thin; do not guess. For A or "
        "B, give one sentence of reason and the fact ids it rests on. Never calculate anything or "
        "state a number or fact that isn't in the facts."
    )


@dataclass(frozen=True)
class ForecastFact:
    fact_id: str  # "U0", "M1", "G2", ...
    text: str
    source: str


@dataclass(frozen=True)
class Question:
    call_id: int  # the Scout's candidate id for the alternative lineup
    kind: str  # "toss-up" or "close call"
    side_a: str  # "start Player One (WR, CIN)" — the optimizer's pick
    side_b: str  # "start Player Two (WR, TEN) instead"


@dataclass(frozen=True)
class Forecast:
    approach: Approach
    pick: Pick
    reason: str
    fact_ids: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    called: bool = False
    error: str | None = None


class ForecastAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pick: Pick
    reason: str
    fact_ids: list[str]


def check_answer(answer: ForecastAnswer, facts: Sequence[ForecastFact]) -> None:
    known = {f.fact_id for f in facts}
    if answer.pick == "no_edge":
        return
    if not answer.fact_ids:
        raise ValueError("a pick of A or B must cite the fact ids it rests on")
    unknown = [f for f in answer.fact_ids if f not in known]
    if unknown:
        raise ValueError(f"{unknown} are not in your facts")
    if not answer.reason.strip():
        raise ValueError("give one sentence of reason for the pick")


def _prompt(question: Question, facts: Sequence[ForecastFact]) -> str:
    return "\n".join(
        [
            f"This week's {question.kind}:",
            f"A: {question.side_a}",
            f"B: {question.side_b}",
            "",
            "Facts:",
            *(f"{f.fact_id}: {f.text}" for f in facts),
        ]
    )


async def forecast(
    client: AgentClient,
    model: str,
    approach: Approach,
    question: Question,
    facts: Sequence[ForecastFact],
) -> Forecast:
    """One forecaster on one question. Never raises: a failure is a forecast with an error,
    which :func:`consensus` leaves out."""
    if not facts:
        return Forecast(approach, "no_edge", f"No {LABELS[approach]} data for these players.")
    sources = {f.fact_id: f.source for f in facts}
    try:
        answer = await client.astructured(
            model=model,
            system=system_prompt(approach),
            user=_prompt(question, facts),
            output_model=ForecastAnswer,
            max_tokens=400,
            extra_check=lambda a: check_answer(a, facts),
            label=f"forecaster:{approach}",
        )
    except AgentError as exc:
        return Forecast(approach, "no_edge", "", error=str(exc))
    cited = tuple(answer.fact_ids) if answer.pick != "no_edge" else ()
    return Forecast(
        approach,
        answer.pick,
        answer.reason.strip(),
        cited,
        tuple(dict.fromkeys(sources[f] for f in cited)),
        called=True,
    )


async def _all(
    client: AgentClient,
    model: str,
    work: Sequence[tuple[Question, Mapping[Approach, Sequence[ForecastFact]]]],
    limit: int,
) -> list[list[Forecast]]:
    semaphore = asyncio.Semaphore(max(1, limit))

    async def one(q: Question, approach: Approach, facts: Sequence[ForecastFact]) -> Forecast:
        async with semaphore:
            return await forecast(client, model, approach, q, facts)

    per_question = [
        asyncio.gather(*(one(q, a, sheets.get(a, ())) for a in APPROACHES)) for q, sheets in work
    ]
    return [list(r) for r in await asyncio.gather(*per_question)]


def run_forecasters(
    client: AgentClient,
    model: str,
    work: Sequence[tuple[Question, Mapping[Approach, Sequence[ForecastFact]]]],
    *,
    limit: int = 6,
) -> dict[int, list[Forecast]]:
    """Every forecaster on every question, concurrently; forecasts by question id."""
    if not work:
        return {}
    results = asyncio.run(_all(client, model, work, limit))
    return {q.call_id: r for (q, _), r in zip(work, results, strict=True)}


@dataclass(frozen=True)
class Consensus:
    verdict: Verdict
    agreeing: int  # forecasters on the winning side (0 for a coin flip or no edge)
    voting: int  # forecasters that picked a side
    confidence: Confidence | None  # only when every pick agrees

    def phrase(self, side_a: str, side_b: str) -> str:
        """Code's wording (rule 1): "3 of 3 forecasters favor ... (high confidence)"."""
        if self.verdict == "no_edge":
            return "No forecaster found an edge: no change from projections."
        if self.verdict == "coin_flip":
            return "Coin flip: the forecasters split."
        side = side_a if self.verdict == "favor_a" else side_b
        return (
            f"{self.agreeing} of {len(APPROACHES)} forecasters favor: {side} "
            f"({self.confidence} confidence)."
        )


def consensus(forecasts: Sequence[Forecast]) -> Consensus:
    votes = [f.pick for f in forecasts if f.error is None and f.pick != "no_edge"]
    if not votes:
        return Consensus("no_edge", 0, 0, None)
    if len(set(votes)) > 1:
        return Consensus("coin_flip", 0, len(votes), None)
    confidence: Confidence = "high" if len(votes) >= 3 else "medium" if len(votes) == 2 else "low"
    return Consensus(
        "favor_a" if votes[0] == "A" else "favor_b", len(votes), len(votes), confidence
    )
