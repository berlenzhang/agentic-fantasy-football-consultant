"""The Roster Auditor agent: turns code's findings into a prioritized weakness report.

Code (``sim/audit.py``) finds each weakness, states it with its facts, and lists the fixes that
exist — a waiver add or a trade target, each valued in rest-of-season projected lineup points,
or no move. This agent puts the findings in priority order, picks one fix per finding (by
number, or -1 for no move), and writes one or two sentences saying why and what to do. It never
invents a weakness, a player, a trade, or a number (rule 1). If the model can't produce a valid
report, :func:`fallback_report` orders by code's impact and takes each finding's first fix.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, model_validator

from ffa.agents.base import AgentClient
from ffa.sim.audit import Finding, Fix

AGENT_NAME = "roster_auditor"

SYSTEM_PROMPT = (
    "You write a weekly roster audit for one fantasy football manager. Code found every "
    "weakness listed, with its facts, and every fix that exists for it (a waiver add or a trade "
    "target, each with the rest-of-season projected lineup points it adds, or no move). Put "
    "every finding in priority order (most important first, each exactly once), choose one of "
    "its fixes by number (or -1 for no move), and write one or two sentences: what the weakness "
    "is and what to do about it, and when if it's time-sensitive (a bye week, the trade "
    "deadline).\n"
    "Rules: use only the facts, names, and numbers given; never calculate anything or state a "
    "fact that isn't in the input. A trade's points are before what the manager would send "
    "back, so never present them as free. Weigh how much a fix adds, how soon the problem bites, "
    "and how sure the facts are (a schedule based on few weeks is weak evidence). If a finding "
    "isn't worth acting on yet, choose -1 and say so plainly."
)


@dataclass(frozen=True)
class AuditItem:
    rank: int
    finding: Finding
    fix: Fix | None  # None: no move
    note: str


@dataclass(frozen=True)
class AuditReport:
    items: list[AuditItem]
    agent_called: bool


class AuditAnswer(BaseModel):
    """Flat, equal-length parallel arrays — see agents/base.py's module docstring."""

    model_config = ConfigDict(extra="forbid")

    finding_ids: list[int]
    fix_ids: list[int]  # -1: no move
    notes: list[str]

    @model_validator(mode="after")
    def _same_length(self) -> "AuditAnswer":
        if not len(self.finding_ids) == len(self.fix_ids) == len(self.notes):
            raise ValueError("finding_ids, fix_ids, and notes must be the same length")
        return self


def write_report(client: AgentClient, model: str, findings: Sequence[Finding]) -> AuditReport:
    """Rank and write up ``findings``. None, no call (rule 3). Raises ``AgentError``."""
    if not findings:
        return AuditReport([], agent_called=False)
    by_id = {f.finding_id: f for f in findings}

    def check(answer: AuditAnswer) -> None:
        problems = []
        if sorted(answer.finding_ids) != sorted(by_id):
            problems.append(f"finding_ids must list each of {sorted(by_id)} exactly once")
        for fid, fix, note in zip(answer.finding_ids, answer.fix_ids, answer.notes, strict=True):
            finding = by_id.get(fid)
            if finding is None:
                continue
            ids = {f.fix_id for f in finding.fixes if f.kind != "monitor"}
            if fix != -1 and fix not in ids:
                problems.append(f"finding {fid}: fix {fix} is not one of {sorted(ids)} or -1")
            if not note.strip():
                problems.append(f"finding {fid}: note is empty")
        if problems:
            raise ValueError("; ".join(problems))

    answer = client.structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(findings),
        output_model=AuditAnswer,
        max_tokens=3000,
        extra_check=check,
    )
    items = []
    for rank, (fid, fix_id, note) in enumerate(
        zip(answer.finding_ids, answer.fix_ids, answer.notes, strict=True), start=1
    ):
        finding = by_id[fid]
        fix = next((f for f in finding.fixes if f.fix_id == fix_id), None)
        items.append(AuditItem(rank, finding, fix, note.strip()))
    return AuditReport(items, agent_called=True)


def fallback_report(findings: Sequence[Finding]) -> AuditReport:
    """Code's report: by impact (the order ``sim.audit.audit`` returns), first real fix."""
    items = []
    for rank, finding in enumerate(findings, start=1):
        fix = next((f for f in finding.fixes if f.kind != "monitor"), None)
        note = f"{finding.headline}. " + (
            f"Suggested: {fix.detail}." if fix else "No move stands out yet."
        )
        items.append(AuditItem(rank, finding, fix, note))
    return AuditReport(items, agent_called=False)


def _prompt(findings: Sequence[Finding]) -> str:
    lines = []
    for f in findings:
        lines.append(f"Finding {f.finding_id} [{f.kind}, {f.position}]: {f.headline}")
        lines += [f"  Fact: {fact}" for fact in f.facts]
        lines += [
            f"  Fix {fix.fix_id} [{fix.kind}]: {fix.detail}"
            for fix in f.fixes
            if fix.kind != "monitor"
        ]
    return "\n".join(lines)
