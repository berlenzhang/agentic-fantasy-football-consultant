"""The Skeptic: tries to break a recommendation, seeing only the data and the recommendation.

It never sees the recommending agent's reasoning — no rationale, no cited evidence, no message
draft — only a code-built **fact sheet** (numbered ``F0``, ``F1``, ...: projections, injury
designations, byes, weather, news headlines, win probabilities, FAAB left, each with its source)
and a plain statement of what is being recommended. Its question is "what is this ignoring?".

For each recommendation (a *subject*) it answers ``agree``, ``concern`` (``minor`` or ``serious``),
or ``veto``, with the fact ids its finding rests on; a concern or veto that cites nothing is
rejected (rule 4), and it never states a number or fact outside the sheet (rule 1).

What a finding *does* is code's (:func:`adjust_confidence`, :meth:`SkepticFinding.caveat`): a veto
drops the recommendation's confidence to low and a serious concern lowers it one step; either
one shows in the email as a flagged caveat. Nothing is blocked — the manager decides. A minor
concern is recorded but not shown.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from ffa.agents.base import AgentClient

AGENT_NAME = "skeptic"

Verdict = Literal["agree", "concern", "veto"]
Severity = Literal["none", "minor", "serious"]
Confidence = Literal["low", "medium", "high"]
_STEPS: tuple[Confidence, ...] = ("low", "medium", "high")

SYSTEM_PROMPT = (
    "You are a skeptic reviewing fantasy football recommendations before they reach a manager. "
    "You see numbered facts (F0, F1, ...) that code gathered — projections, injury designations, "
    "byes, weather, news headlines, win probabilities, budget — and, for each numbered subject, "
    "exactly what is being recommended. You do not see why it was recommended. Try to break it: "
    "what does it ignore, underweight, or get wrong, given these facts?\n"
    "For each subject answer one verdict:\n"
    "- agree: the facts support it, or nothing in them cuts against it.\n"
    "- concern: a fact cuts against it. severity minor (worth knowing) or serious (could "
    "change the decision).\n"
    "- veto: a fact shows it is clearly wrong (for example starting a player listed Out, or "
    "spending most of the budget on a one-week move). severity serious.\n"
    "For agree, severity is none. For concern or veto, write one sentence saying what is "
    "ignored and list the fact ids it rests on, comma-separated (e.g. 'F2,F5'). Use only the "
    "facts given; never calculate anything or state a number or fact that isn't in them. Do not "
    "invent doubts: if the facts support the recommendation, agree."
)


@dataclass(frozen=True)
class SkepticFact:
    fact_id: str  # "F0", "F1", ...
    text: str
    source: str  # a URL, or a plain label for a file you imported


@dataclass(frozen=True)
class Subject:
    subject_id: int
    kind: str  # "lineup", "waiver claim", "stream"
    recommendation: str  # what is recommended, stated by code
    fact_ids: tuple[str, ...]  # the facts that bear on it


@dataclass(frozen=True)
class SkepticFinding:
    subject_id: int
    verdict: Verdict
    severity: Severity
    concern: str
    fact_ids: tuple[str, ...]
    evidence: tuple[str, ...]  # the cited facts' own sources

    @property
    def flagged(self) -> bool:
        """Shown in the email and lowers confidence: a veto, or a serious concern."""
        return self.verdict == "veto" or (self.verdict == "concern" and self.severity == "serious")

    def caveat(self, before: Confidence, after: Confidence) -> str | None:
        if not self.flagged:
            return None
        label = "Skeptic veto" if self.verdict == "veto" else "Skeptic concern"
        change = f" Confidence {before} → {after}." if after != before else ""
        return f"{label}: {self.concern}{change}"


def adjust_confidence(confidence: Confidence, finding: SkepticFinding | None) -> Confidence:
    """A veto means low; a serious concern means one step down; anything else, unchanged."""
    if finding is None or not finding.flagged:
        return confidence
    if finding.verdict == "veto":
        return "low"
    return _STEPS[max(0, _STEPS.index(confidence) - 1)]


class SkepticAnswer(BaseModel):
    """Flat, equal-length parallel arrays — see agents/base.py's module docstring."""

    model_config = ConfigDict(extra="forbid")

    subject_ids: list[int]
    verdicts: list[Verdict]
    severities: list[Severity]
    concerns: list[str]
    evidence: list[str]  # comma-separated fact ids per subject; "" for agree

    @model_validator(mode="after")
    def _same_length(self) -> "SkepticAnswer":
        sizes = {
            len(self.subject_ids),
            len(self.verdicts),
            len(self.severities),
            len(self.concerns),
            len(self.evidence),
        }
        if len(sizes) != 1:
            raise ValueError("every array must be the same length")
        return self


def _ids(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def review(
    client: AgentClient,
    model: str,
    subjects: Sequence[Subject],
    facts: Sequence[SkepticFact],
) -> list[SkepticFinding]:
    """One finding per subject. No subjects, no call. Raises ``AgentError``: callers report the
    review as missing and leave every confidence as it was — a failed skeptic changes nothing."""
    if not subjects:
        return []
    by_id = {s.subject_id: s for s in subjects}
    sources = {f.fact_id: f.source for f in facts}

    def check(answer: SkepticAnswer) -> None:
        problems = []
        if sorted(answer.subject_ids) != sorted(by_id):
            problems.append(f"subject_ids must list each of {sorted(by_id)} exactly once")
        for sid, verdict, severity, concern, evidence in zip(
            answer.subject_ids,
            answer.verdicts,
            answer.severities,
            answer.concerns,
            answer.evidence,
            strict=True,
        ):
            subject = by_id.get(sid)
            if subject is None:
                continue
            cited = _ids(evidence)
            if verdict == "agree":
                if severity != "none":
                    problems.append(f"subject {sid}: agree has severity none")
                continue
            if verdict == "veto" and severity != "serious":
                problems.append(f"subject {sid}: a veto is serious")
            if verdict == "concern" and severity == "none":
                problems.append(f"subject {sid}: a concern is minor or serious")
            if not cited:
                problems.append(f"subject {sid}: a {verdict} must cite the facts it rests on")
            unknown = [f for f in cited if f not in subject.fact_ids]
            if unknown:
                problems.append(f"subject {sid}: {unknown} are not facts about this subject")
            if not concern.strip():
                problems.append(f"subject {sid}: say what is ignored")
        if problems:
            raise ValueError("; ".join(problems))

    answer = client.structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(subjects, facts),
        output_model=SkepticAnswer,
        max_tokens=1500,
        extra_check=check,
        label=AGENT_NAME,
    )
    findings = []
    for sid, verdict, severity, concern, evidence in zip(
        answer.subject_ids,
        answer.verdicts,
        answer.severities,
        answer.concerns,
        answer.evidence,
        strict=True,
    ):
        cited = tuple(_ids(evidence)) if verdict != "agree" else ()
        findings.append(
            SkepticFinding(
                sid,
                verdict,
                severity,
                concern.strip(),
                cited,
                tuple(dict.fromkeys(sources[f] for f in cited)),
            )
        )
    return sorted(findings, key=lambda f: f.subject_id)


def agree_without_asking(subject: Subject) -> SkepticFinding:
    """Code's finding when the sheet holds nothing a skeptic could cite against it (rule 3)."""
    return SkepticFinding(subject.subject_id, "agree", "none", "", (), ())


def _prompt(subjects: Sequence[Subject], facts: Sequence[SkepticFact]) -> str:
    lines = ["Facts:", *(f"{f.fact_id}: {f.text}" for f in facts), ""]
    for s in subjects:
        lines.append(f"Subject {s.subject_id} [{s.kind}]: {s.recommendation}")
        lines.append(f"  Facts about it: {', '.join(s.fact_ids) or 'none'}")
    return "\n".join(lines)


def findings_by_subject(findings: Sequence[SkepticFinding]) -> Mapping[int, SkepticFinding]:
    return {f.subject_id: f for f in findings}
