"""The Roster Planner agent: for each problem week in the bye grid, when and how to fix it.

Code finds the problem weeks and their facts (``sim/byes.py``: who is on bye or out, which slots
go empty, projected points short of full strength, win probability with and without them) and
lists the legal fixes with the facts behind each (stash a named free agent now, add one the week
before, trade before the deadline, or ride it out). This agent only picks one fix — and
optionally a second — per week, and writes one plain sentence a manager can act on, such as
"Week 9 leaves you one RB short; stash Jordan Mason now or trade before the week 11 deadline."
It never invents a move, a player, or a number (rule 1), and if the week is minor it says to
ride it out (rule 3).

If the model can't produce a valid plan, :func:`fallback_plans` picks by a fixed order and uses
code's own summary sentence.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from ffa.agents.base import AgentClient
from ffa.sim.byes import FixOption, WeekRow
from ffa.sleeper.models import Player

AGENT_NAME = "roster_planner"

Stage = Literal["heads_up", "reminder"]
_FALLBACK_ORDER = ("stash_now", "trade_before_deadline", "add_week_before", "accept")

SYSTEM_PROMPT = (
    "You plan around bye weeks and injuries for one fantasy football manager. For each numbered "
    "problem week, code lists what goes wrong and the fixes available, with every fact and "
    "number already worked out. For each week choose one fix by its option number, optionally a "
    "second-best fix (or -1), and write one sentence the manager can act on that names the week "
    "and the problem and says what to do and when — for example: 'Week 9 leaves you one RB "
    "short; stash Jordan Mason now or trade before the week 11 deadline.'\n"
    "Rules: use only the facts and names given; never calculate anything or state a number that "
    "isn't in the input. Prefer the cheapest fix that solves the week. A week only a few points "
    "short is usually one to ride out: say so plainly instead of inventing urgency. A heads-up "
    "is three weeks out, so there is still time; a reminder is the week before, so favor fixes "
    "that can still happen in time."
)


@dataclass(frozen=True)
class ByeIssue:
    issue_id: int
    row: WeekRow
    stage: Stage
    needed: tuple[str, ...]
    options: tuple[FixOption, ...]


@dataclass(frozen=True)
class ByePlan:
    issue: ByeIssue
    choice: FixOption
    alternative: FixOption | None
    message: str
    agent_called: bool


class ByePlanAnswer(BaseModel):
    """Flat, equal-length parallel arrays — see agents/base.py's module docstring."""

    model_config = ConfigDict(extra="forbid")

    issue_ids: list[int]
    choices: list[int]
    alternatives: list[int]  # -1: none
    messages: list[str]

    @model_validator(mode="after")
    def _same_length(self) -> "ByePlanAnswer":
        sizes = {len(self.issue_ids), len(self.choices), len(self.alternatives), len(self.messages)}
        if len(sizes) != 1:
            raise ValueError("issue_ids, choices, alternatives, messages must be the same length")
        return self


def plan_fixes(
    client: AgentClient,
    model: str,
    issues: Sequence[ByeIssue],
    players: Mapping[str, Player],
) -> list[ByePlan]:
    """One plan per issue. No issues, no call (rule 3). Raises ``AgentError`` like every agent;
    callers fall back to :func:`fallback_plans`."""
    if not issues:
        return []
    by_id = {i.issue_id: i for i in issues}

    def check(answer: ByePlanAnswer) -> None:
        problems = []
        if sorted(answer.issue_ids) != sorted(by_id):
            problems.append(f"issue_ids must list each of {sorted(by_id)} exactly once")
        for iid, choice, alt, message in zip(
            answer.issue_ids, answer.choices, answer.alternatives, answer.messages, strict=True
        ):
            issue = by_id.get(iid)
            if issue is None:
                continue
            ids = {o.option_id for o in issue.options}
            if choice not in ids:
                problems.append(f"issue {iid}: choice {choice} is not one of {sorted(ids)}")
            if alt != -1 and (alt not in ids or alt == choice):
                problems.append(f"issue {iid}: alternative {alt} must be another option, or -1")
            if not message.strip():
                problems.append(f"issue {iid}: message is empty")
        if problems:
            raise ValueError("; ".join(problems))

    answer = client.structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(issues, players),
        output_model=ByePlanAnswer,
        max_tokens=2048,
        extra_check=check,
    )
    plans = []
    for iid, choice, alt, message in zip(
        answer.issue_ids, answer.choices, answer.alternatives, answer.messages, strict=True
    ):
        issue = by_id[iid]
        options = {o.option_id: o for o in issue.options}
        plans.append(
            ByePlan(issue, options[choice], options.get(alt), message.strip(), agent_called=True)
        )
    return sorted(plans, key=lambda p: p.issue.row.week)


def fallback_plans(issues: Sequence[ByeIssue], players: Mapping[str, Player]) -> list[ByePlan]:
    """Code's plan when the agent can't run: the first available fix in a fixed order."""
    plans = []
    for issue in issues:
        kinds = {o.kind: o for o in issue.options}
        choice = next(kinds[k] for k in _FALLBACK_ORDER if k in kinds)
        message = f"{summarize(issue.row, issue.needed, players)}; suggested: {choice.detail}."
        plans.append(ByePlan(issue, choice, None, message, agent_called=False))
    return sorted(plans, key=lambda p: p.issue.row.week)


def summarize(row: WeekRow, needed: Sequence[str], players: Mapping[str, Player]) -> str:
    """Code's one-line description of what goes wrong in a week (wording from counts: rule 1)."""
    parts = []
    if row.empty_slots:
        count = len(row.empty_slots)
        what = "/".join(needed[:2]) or "starter"
        parts.append(f"leaves you {count} {what}{'s' if count > 1 else ''} short")
    if row.overlap:
        parts.append(f"{len(row.overlap)} starters on bye ({_names(row.overlap, players)})")
    elif row.missing and not row.empty_slots:
        parts.append(f"without {_names(row.missing, players)}")
    lost = row.points_lost
    if lost is not None and lost > 0:
        parts.append(f"{lost:.1f} projected points short of full strength")
    return f"Week {row.week} " + ("; ".join(parts) or "is thin")


def _names(ids: Sequence[str], players: Mapping[str, Player]) -> str:
    return ", ".join(players[p].display_name if p in players else p for p in ids)


def _prompt(issues: Sequence[ByeIssue], players: Mapping[str, Player]) -> str:
    lines = []
    for issue in issues:
        row = issue.row
        stage = (
            "heads-up (three weeks out)" if issue.stage == "heads_up" else "reminder (next week)"
        )
        lines.append(f"Issue {issue.issue_id}: week {row.week}, {stage}")
        lines.append(f"  Code's summary: {summarize(row, issue.needed, players)}")
        for pid in row.missing:
            cell = row.cells[pid]
            why = "on bye" if cell.status == "bye" else f"out ({cell.note})"
            lines.append(f"  Missing starter: {_names([pid], players)} — {why}")
        if row.empty_slots:
            lines.append(f"  Unfillable slots: {', '.join(row.empty_slots)}")
        if row.injured_byes:
            lines.append(f"  Bye lands on already-injured: {_names(row.injured_byes, players)}")
        if row.full_points is not None and row.actual_points is not None:
            lines.append(
                f"  Projected lineup points: {row.actual_points:.1f} "
                f"(full strength {row.full_points:.1f})"
            )
        if row.win_full is not None and row.win_actual is not None:
            lines.append(
                f"  Win probability that week: {row.win_actual:.0%} "
                f"(full strength {row.win_full:.0%})"
            )
        lines += [f"  Option {o.option_id} [{o.kind}]: {o.detail}" for o in issue.options]
    return "\n".join(lines)
