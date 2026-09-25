"""The researcher agent: one narrow brief about one player, one structured, cited summary.

The research fan-out (``jobs/research.py``) gives every rostered player and every top waiver
target his own researcher, run concurrently. Each gets a **brief** code built: the player's news
items (numbered ``N0``, ``N1``, ...), a usage fact (``U``: targets + carries, recent vs before,
from nflverse actuals), a matchup fact (``M``: this week's opponent, and how many fantasy points
that defense allows his position), and his role on each of the manager's teams. Every fact comes
with its source (rule 4).

The researcher classifies each news item (``act_now``/``monitor``/``ignore``, the same actions the
News & Injury classification always used, so the Editor and the Lineup agent read it unchanged),
gives an overall status, and writes at most two sentences citing the fact ids it rests on. Code
turns the ids into URLs; the model's own text is never trusted as a source.

Rule 3: a brief with no news and no real usage change has nothing the projections lack — a
matchup alone is already priced in — so no model is asked; code answers "No change from
projections." (:func:`no_change`).
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from ffa.agents.base import AgentClient, AgentError
from ffa.agents.news_agent import Action, ClassifiedNews
from ffa.data.news import NewsItem

AGENT_NAME = "researcher"
NO_CHANGE = "No change from projections."

Status = Literal["no_change", "monitor", "act_now"]

SYSTEM_PROMPT = (
    "You research one fantasy football player for one manager, from a short brief code built: "
    "numbered news items (N0, N1, ...), a usage fact (U), a matchup fact (M), and his role on "
    "the manager's teams. Do three things:\n"
    "1. Classify every news item: act_now (should change a lineup or a waiver decision now: "
    "ruled out, a role change, a suspension), monitor (worth watching, not yet actionable), or "
    "ignore (routine, already known, or minor — most items).\n"
    "2. Give an overall status: act_now if any item is act_now; monitor if something is worth "
    "watching (an item, or a real usage change); otherwise no_change.\n"
    "3. Write a summary of at most two sentences, and list in summary_sources the ids (N0, U, "
    "M, ...) of every fact it uses. With no_change, the summary is exactly "
    f"'{NO_CHANGE}' and cites nothing.\n"
    "Rules: use only what the brief says; never calculate anything or state a number, fact, or "
    "rumor that isn't in it. A matchup on its own is already in the projections: never the "
    "reason for act_now."
)


@dataclass(frozen=True)
class Fact:
    fact_id: str  # "U", "M"
    text: str
    source: str  # a URL


@dataclass(frozen=True)
class Brief:
    """Everything one researcher may look at. ``new_information`` is code's call: news, or a
    usage change past the stated threshold."""

    player_id: str
    name: str
    position: str
    team: str
    roles: tuple[str, ...]  # "starter (WR) in League A", "waiver target in League B"
    league_ids: tuple[str, ...]  # the leagues he matters to, first one pays for the research
    news: tuple[NewsItem, ...]
    facts: tuple[Fact, ...]
    new_information: bool


@dataclass(frozen=True)
class ResearchResult:
    player_id: str
    status: Status
    summary: str
    citations: tuple[str, ...]  # URLs, from the facts and items the summary cites
    classified: tuple[ClassifiedNews, ...]
    called: bool  # False: code answered (nothing new), or the call failed (see error)
    error: str | None = None
    latency_s: float = 0.0
    tokens: int = 0
    cost_usd: float = 0.0
    league_ids: tuple[str, ...] = field(default=())


class ResearchAnswer(BaseModel):
    """Flat, equal-length item arrays — see agents/base.py's module docstring."""

    model_config = ConfigDict(extra="forbid")

    status: Status
    summary: str
    summary_sources: list[str]
    item_ids: list[int]
    item_actions: list[Action]
    item_reasons: list[str]

    @model_validator(mode="after")
    def _same_length(self) -> "ResearchAnswer":
        if not len(self.item_ids) == len(self.item_actions) == len(self.item_reasons):
            raise ValueError("item_ids, item_actions, and item_reasons must be the same length")
        return self


def check_answer(answer: ResearchAnswer, brief: Brief) -> None:
    """Every item classified once; citations exist and back any status but no_change; the
    status agrees with the items. Raises ``ValueError`` (the one-retry repair path)."""
    problems = []
    want = set(range(len(brief.news)))
    if set(answer.item_ids) != want or len(answer.item_ids) != len(want):
        problems.append(f"item_ids must list each of {sorted(want)} exactly once")
    known = {f"N{i}" for i in want} | {f.fact_id for f in brief.facts}
    unknown = sorted(set(answer.summary_sources) - known)
    if unknown:
        problems.append(f"summary_sources {unknown} are not in the brief ({sorted(known)})")
    if answer.status != "no_change" and not answer.summary_sources:
        problems.append(f"a {answer.status} summary must cite the facts it rests on")
    if "act_now" in answer.item_actions and answer.status != "act_now":
        problems.append("an act_now item makes the status act_now")
    if answer.status == "no_change" and set(answer.item_actions) - {"ignore"}:
        problems.append("no_change means every item is ignore")
    if not answer.summary.strip():
        problems.append("summary is empty")
    if problems:
        raise ValueError("; ".join(problems))


def no_change(brief: Brief) -> ResearchResult:
    """Code's answer for a brief with nothing new: no model call (rule 3)."""
    return ResearchResult(
        brief.player_id,
        "no_change",
        NO_CHANGE,
        (),
        tuple(ClassifiedNews(item, "ignore", "nothing new") for item in brief.news),
        called=False,
        league_ids=brief.league_ids,
    )


async def research(client: AgentClient, model: str, brief: Brief) -> ResearchResult:
    """One researcher. Never raises: a failed call (including the cost cap) comes back as a
    result with ``error`` set and no classifications, for the caller to report."""
    if not brief.new_information:
        return no_change(brief)
    label = f"{AGENT_NAME}:{brief.player_id}"
    started = time.perf_counter()
    try:
        answer = await client.astructured(
            model=model,
            system=SYSTEM_PROMPT,
            user=prompt(brief),
            output_model=ResearchAnswer,
            max_tokens=800,
            extra_check=lambda a: check_answer(a, brief),
            label=label,
        )
    except AgentError as exc:
        records = client.calls_for(label)
        return ResearchResult(
            brief.player_id,
            "no_change",
            "",
            (),
            (),
            called=False,
            error=str(exc),
            latency_s=time.perf_counter() - started,
            tokens=sum(r.usage.total_tokens for r in records),
            cost_usd=sum(r.cost_usd for r in records),
            league_ids=brief.league_ids,
        )
    records = client.calls_for(label)
    sources = {f"N{i}": item.url for i, item in enumerate(brief.news)}
    sources.update({f.fact_id: f.source for f in brief.facts})
    by_id = dict(
        zip(
            answer.item_ids, zip(answer.item_actions, answer.item_reasons, strict=True), strict=True
        )
    )
    return ResearchResult(
        brief.player_id,
        answer.status,
        answer.summary.strip() if answer.status != "no_change" else NO_CHANGE,
        tuple(dict.fromkeys(sources[s] for s in answer.summary_sources)),
        tuple(
            ClassifiedNews(brief.news[i], action, reason)
            for i, (action, reason) in sorted(by_id.items())
        ),
        called=True,
        latency_s=time.perf_counter() - started,
        tokens=sum(r.usage.total_tokens for r in records),
        cost_usd=sum(r.cost_usd for r in records),
        league_ids=brief.league_ids,
    )


def prompt(brief: Brief) -> str:
    lines = [
        f"Player: {brief.name} ({brief.position}, {brief.team})",
        "Role: " + "; ".join(brief.roles),
        "",
    ]
    if brief.news:
        for i, item in enumerate(brief.news):
            lines.append(
                f"N{i} ({item.source}, {item.published_at:%Y-%m-%d %H:%M}): {item.headline}"
            )
            if item.summary:
                lines.append(f"   {item.summary}")
    else:
        lines.append("News: none")
    lines += [f"{f.fact_id}: {f.text}" for f in brief.facts]
    return "\n".join(lines)


def results_by_player(results: Sequence[ResearchResult]) -> dict[str, ResearchResult]:
    return {r.player_id: r for r in results}
