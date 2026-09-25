"""The Lineup agent: picks one of the optimizer's candidate lineups, and says why only when it
has something the projections don't.

What it is handed is all code's work (CLAUDE.md rule 1): the Matchup Scout's ranked candidate
lineups with their win probabilities, expected points, floors and ceilings
(:class:`ffa.sim.scout.ScoutReport`), the close calls between them, and each candidate's
differences from the optimizer's pick. It never edits a lineup, adds a player, or compares
numbers itself — it chooses a candidate by number and :mod:`ffa.validate.lineup` rejects
anything that isn't exactly one of them.

Rule 3 is the default: the answer is the optimizer's pick, verdict
``no_change_from_projections``, unless the agent cites an :class:`~ffa.agents.evidence.Evidence`
item — late injury news, an inactive, weather, a role change, a beat-writer report — about a
player that choosing a different candidate actually changes. When there's no evidence that
could possibly justify a deviation, no call is made at all.

Rule 4: every citation on the result (``source``, ``url``) is copied from the input item the
agent cited by number, never from the model's own text. Numbers on the result (win
probabilities) are the Scout's; the only words the model contributes are the per-item claims
and, for a deviation, a one-paragraph rationale. The toss-up wording is code's.
"""

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ffa.agents.base import AgentClient
from ffa.agents.evidence import Evidence, EvidenceKind
from ffa.agents.news_agent import ClassifiedNews
from ffa.sim.scout import EvaluatedLineup, Posture, ScoutReport
from ffa.sleeper.models import League, Player
from ffa.validate.lineup import DEVIATES, NO_CHANGE, check_lineup_choice

AGENT_NAME = "lineup"

Verdict = Literal["no_change_from_projections", "deviates_from_optimizer"]
Confidence = Literal["low", "medium", "high"]

NO_CHANGE_RATIONALE = "No change from projections."

_POSTURE_TEXT: Mapping[Posture, str] = {
    "floor": "floor-heavy (a likely win: candidates ranked by their low-end outcome)",
    "ceiling": "ceiling-heavy (a likely loss: candidates ranked by their high-end outcome)",
    "ev": "expected points (a competitive matchup)",
}

SYSTEM_PROMPT = (
    "You choose one fantasy football manager's starting lineup for the week from a short "
    "numbered list of candidate lineups. Code built every candidate, checked that each one is "
    "legal, and computed every number you are shown. Candidate 0 is the optimizer's pick from "
    "the projections, and the candidates are already ranked for this week's risk posture.\n"
    "Rules:\n"
    "- Choose exactly one candidate by its number and copy its starters' player ids exactly. "
    "Never edit a lineup, add or remove a player, or combine candidates.\n"
    "- The default is candidate 0 with verdict no_change_from_projections, citing no evidence.\n"
    "- Choose another candidate (verdict deviates_from_optimizer) only when a numbered "
    "evidence item gives specific new information the projections likely lack — a player "
    "ruled out, inactive or a late scratch, weather, a role change, a beat-writer report — "
    "about a player that candidate starts or benches differently from candidate 0. Cite those "
    "items by number and, for each, state in one sentence what it says, using only its own "
    "text.\n"
    "- Differences in win probability or points between candidates are already reflected in "
    "the ranking and are never, by themselves, a reason to deviate. Do not describe small "
    "differences as insight, do not calculate anything, and do not state any fact or number "
    "that is not in the input.\n"
    "- If the evidence is only speculative, or does not change who should start, answer "
    "no_change_from_projections.\n"
    "- confidence: how firmly the cited evidence supports a deviation (high: official, such "
    "as ruled out or inactive; medium: credible but unconfirmed; low: speculative). With "
    "no_change_from_projections, use high."
)


class LineupAgentAnswer(BaseModel):
    """The model's answer. Flat, parallel arrays (see agents/base.py's module docstring):
    ``evidence_ids[i]`` is supported by ``evidence_claims[i]``."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: int
    starter_player_ids: list[str]
    verdict: Verdict
    evidence_ids: list[int]
    evidence_claims: list[str]
    rationale: str
    confidence: Confidence

    @model_validator(mode="after")
    def _same_length(self) -> "LineupAgentAnswer":
        if len(self.evidence_ids) != len(self.evidence_claims):
            raise ValueError("evidence_ids and evidence_claims must be the same length")
        return self


class SlotPick(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slot: str
    player_id: str | None


class CitedEvidence(BaseModel):
    """One claim the recommendation rests on, with the cited item's own source and URL."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: EvidenceKind
    claim: str = Field(min_length=1)
    source: str = Field(min_length=1)
    url: str = Field(min_length=1)
    player_id: str | None = None


class CloseCallFlag(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: int
    win_probability_gap: float  # candidate 0's win probability minus this candidate's
    confidence: Literal["toss_up", "close"]
    note: str


class LineupRecommendation(BaseModel):
    """What the Lineup agent step produces for one league's week."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    league_id: str
    week: int
    verdict: Verdict
    posture: Posture
    recommended_candidate_id: int = Field(ge=0)
    recommended_lineup: list[SlotPick]
    current_candidate_id: int | None  # which candidate the current lineup is, if any
    current_win_probability: float = Field(ge=0, le=1)
    recommended_win_probability: float = Field(ge=0, le=1)
    optimizer_win_probability: float = Field(ge=0, le=1)
    evidence: list[CitedEvidence]
    rationale: str
    # no_change: from how close the optimizer's pick is to the next candidate (code's). A
    # deviation: how firmly the cited evidence supports it (the agent's).
    confidence: Confidence
    toss_up: bool  # the recommended lineup is a toss-up with another candidate
    close_calls: list[CloseCallFlag]
    agent_called: bool  # False: nothing could justify a deviation, so no model was asked
    # Starters kept on purpose despite an Out/IR-type status. validate/output.py rejects any such
    # starter not named here; nothing in this module names one today.
    flagged_starters: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _verdict_is_consistent(self) -> "LineupRecommendation":
        if self.verdict == NO_CHANGE and (self.recommended_candidate_id != 0 or self.evidence):
            raise ValueError(f"{NO_CHANGE} recommends candidate 0 and cites no evidence")
        if self.verdict == DEVIATES and (self.recommended_candidate_id == 0 or not self.evidence):
            raise ValueError(f"{DEVIATES} recommends another candidate and cites evidence")
        return self


def recommend_lineup(
    client: AgentClient,
    model: str,
    report: ScoutReport,
    league: League,
    players: Mapping[str, Player],
    *,
    news: Sequence[ClassifiedNews] = (),
    inactives: Sequence[Evidence] = (),
    weather: Sequence[Evidence] = (),
    feedback: str | None = None,
) -> LineupRecommendation:
    """Choose among ``report.candidates``. ``news`` is the News & Injury agent's output for
    this league (``ignore`` items are dropped here: nothing new); ``inactives`` and ``weather``
    are sourced items from whatever ingests them.

    Scout ``report`` with ``cover=players_concerned(evidence, ...)``
    (:mod:`ffa.agents.evidence`), so every player the evidence is about has a candidate that
    acts on it. No evidence about any player a candidate would change means no call and the
    optimizer's pick.

    ``feedback`` is :mod:`ffa.validate.output`'s rejection of a previous answer, shown to the
    model on its one retry.

    Raises :class:`~ffa.agents.base.AgentError` if the model can't produce a valid choice after
    one repair attempt; callers fall back to the optimizer's pick, as with every other agent.
    """
    teams = {p: players[p].team if p in players else None for p in report.positions}
    changed = [top_diff(report.top, c) for c in report.candidates[1:]]
    swappable = frozenset().union(*(started | benched for started, benched in changed))
    pool = [Evidence.from_news(c) for c in news if c.action != "ignore"]
    pool += [*inactives, *weather]
    evidence = [e for e in pool if e.concerns(swappable, teams)]
    if not evidence:
        return _no_change(report, agent_called=False)

    def check(answer: LineupAgentAnswer) -> None:
        check_lineup_choice(
            candidate_id=answer.candidate_id,
            starter_ids=answer.starter_player_ids,
            verdict=answer.verdict,
            evidence_ids=answer.evidence_ids,
            candidates=report.candidates,
            slots=league.starter_slots,
            positions=report.positions,
            teams=teams,
            evidence=evidence,
        )

    answer = client.structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(report, players, evidence, feedback),
        output_model=LineupAgentAnswer,
        max_tokens=2048,
        extra_check=check,
        label=AGENT_NAME,
    )
    if answer.verdict == NO_CHANGE:
        return _no_change(report, agent_called=True)

    chosen = report.candidates[answer.candidate_id]
    cited = [
        CitedEvidence(
            kind=evidence[i].kind,
            claim=claim,
            source=evidence[i].source,
            url=evidence[i].url,
            player_id=evidence[i].player_id,
        )
        for i, claim in zip(answer.evidence_ids, answer.evidence_claims, strict=True)
    ]
    return _recommendation(
        report, chosen, DEVIATES, cited, answer.rationale, answer.confidence, agent_called=True
    )


def top_diff(top: EvaluatedLineup, other: EvaluatedLineup) -> tuple[frozenset[str], frozenset[str]]:
    """``(started, benched)``: who ``other`` starts that ``top`` doesn't, and the reverse."""
    return other.starters - top.starters, top.starters - other.starters


def _no_change(report: ScoutReport, *, agent_called: bool) -> LineupRecommendation:
    calls = [c for c in report.close_calls if c.confidence == "toss_up"]
    rationale = NO_CHANGE_RATIONALE
    if calls:
        rationale += " " + " ".join(c.note for c in calls)
    if calls:
        confidence: Confidence = "low"
    elif report.close_calls:
        confidence = "medium"
    else:
        confidence = "high"
    return _recommendation(
        report, report.top, NO_CHANGE, [], rationale, confidence, agent_called=agent_called
    )


def _recommendation(
    report: ScoutReport,
    chosen: EvaluatedLineup,
    verdict: Verdict,
    evidence: list[CitedEvidence],
    rationale: str,
    confidence: Confidence,
    *,
    agent_called: bool,
) -> LineupRecommendation:
    assert chosen.candidate_id is not None
    toss_ups = {c.candidate_id for c in report.close_calls if c.confidence == "toss_up"}
    toss_up = bool(toss_ups) if chosen.candidate_id == 0 else chosen.candidate_id in toss_ups
    return LineupRecommendation(
        league_id=report.league_id,
        week=report.week,
        verdict=verdict,
        posture=report.posture,
        recommended_candidate_id=chosen.candidate_id,
        recommended_lineup=[
            SlotPick(slot=a.slot, player_id=a.player_id) for a in chosen.assignments
        ],
        current_candidate_id=report.current_candidate_id,
        current_win_probability=report.current.win_probability,
        recommended_win_probability=chosen.win_probability,
        optimizer_win_probability=report.top.win_probability,
        evidence=evidence,
        rationale=rationale,
        confidence=confidence,
        toss_up=toss_up,
        close_calls=[
            CloseCallFlag(
                candidate_id=c.candidate_id,
                win_probability_gap=c.win_probability_gap,
                confidence=c.confidence,
                note=c.note,
            )
            for c in report.close_calls
        ],
        agent_called=agent_called,
    )


def _who(player_id: str, players: Mapping[str, Player], positions: Mapping[str, str]) -> str:
    player = players.get(player_id)
    name = player.display_name if player else player_id
    team = player.team if player and player.team else "no team"
    return f"{name} (id {player_id}, {positions.get(player_id, '?')}, {team})"


def _prompt(
    report: ScoutReport,
    players: Mapping[str, Player],
    evidence: Sequence[Evidence],
    feedback: str | None = None,
) -> str:
    def names(ids: frozenset[str]) -> str:
        return ", ".join(_who(p, players, report.positions) for p in sorted(ids))

    current = report.current_candidate_id
    current_text = (
        f"the same as candidate {current}" if current is not None else "not one of the candidates"
    )
    lines = [
        f"League {report.league_id}, week {report.week}.",
        f"Risk posture: {_POSTURE_TEXT[report.posture]}.",
        f"The lineup currently set in Sleeper wins {report.current.win_probability:.1%} of "
        f"simulations and is {current_text}.",
        "",
        "Candidates:",
    ]
    for candidate in report.candidates:
        label = " (the optimizer's pick)" if candidate.candidate_id == 0 else ""
        lines.append(
            f"Candidate {candidate.candidate_id}{label}: wins {candidate.win_probability:.1%}, "
            f"expected points {candidate.expected_points:.1f}, floor {candidate.floor:.1f}, "
            f"ceiling {candidate.ceiling:.1f}"
        )
        if candidate.candidate_id == 0:
            lines.append(
                "  Starters: "
                + "; ".join(
                    f"{a.slot} {_who(a.player_id, players, report.positions)}"
                    if a.player_id is not None
                    else f"{a.slot} (empty)"
                    for a in candidate.assignments
                )
            )
        else:
            started, benched = top_diff(report.top, candidate)
            lines.append(f"  Versus candidate 0: starts {names(started)}; benches {names(benched)}")
        lines.append(f"  starter_player_ids: {sorted(candidate.starters)}")
    if report.close_calls:
        lines += ["", "Close calls:", *(f"- {c.note}" for c in report.close_calls)]
    lines += ["", "Evidence:"]
    for i, item in enumerate(evidence):
        about = (
            _who(item.player_id, players, report.positions)
            if item.player_id is not None
            else f"team {item.team}"
        )
        published = f", published {item.published_at.isoformat()}" if item.published_at else ""
        lines.append(f"Evidence {i} [{item.kind}] about {about} — {item.source}{published}")
        lines.append(f"  {item.text}")
        if item.note:
            lines.append(f"  {item.note}")
    if feedback:
        lines += [
            "",
            "Your previous recommendation was rejected by the output validator:",
            feedback,
            "Choose a candidate that avoids these problems. If none does, answer "
            "no_change_from_projections.",
        ]
    return "\n".join(lines)
