"""The Editor agent: ranks already-classified items by urgency and writes the payload.

It never decides *whether* something matters or *which* email section an item belongs
in — that is a fixed rule code applies before this agent ever runs (:func:`ffa.agents.
news_agent.classify_news`'s ``act_now``/``monitor`` decides that; ``ignore`` items never
reach here, and CLAUDE.md rule 1 keeps that mapping in code, not in a second model's
judgment). What this agent is for: deciding *order* within a section, and writing a
short headline and detail grounded only in the item it was given — nothing invented
beyond what the News agent and the item's own text already established.
"""

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ffa.agents.base import AgentClient
from ffa.agents.news_agent import ClassifiedNews
from ffa.email.content import DigestItem
from ffa.sleeper.models import Player

AGENT_NAME = "editor"

HEADLINE_MAX_CHARS = 100

SYSTEM_PROMPT = (
    "You are the editor of a daily fantasy football email. You will be given a numbered "
    "list of news items already classified as act_now or monitor, each with the "
    "player's name, team, the classifier's action and reason, and the item's own "
    "headline and summary. For every item, write:\n"
    f"- a headline (at most {HEADLINE_MAX_CHARS} characters) a manager could act on at a "
    "glance, e.g. 'Start Puka Nacua over Tyler Lockett' or 'Monitor McCaffrey's practice "
    "status'\n"
    "- a one-to-two sentence detail explaining why, grounded only in the item's own text "
    "and the classifier's reason — never add a fact, stat, or rumor that isn't already "
    "there\n"
    "- a rank: an integer where 1 is the most urgent across everything you were given, "
    "no two items sharing the same fantasy relevance should tie unless they really are "
    "equally urgent\n"
    "Cover every item you were given; do not skip or merge any."
)


class EditorResult(BaseModel):
    """Flat, equal-length parallel arrays — see agents/base.py's module docstring."""

    model_config = ConfigDict(extra="forbid")

    item_ids: list[int]
    headlines: list[str] = Field(description=f"at most {HEADLINE_MAX_CHARS} characters each")
    details: list[str]
    ranks: list[int]

    @model_validator(mode="after")
    def _same_length(self) -> "EditorResult":
        lengths = {len(self.item_ids), len(self.headlines), len(self.details), len(self.ranks)}
        if len(lengths) != 1:
            raise ValueError("item_ids, headlines, details, and ranks must all be the same length")
        return self


def edit_digest(
    client: AgentClient,
    model: str,
    items: Sequence[ClassifiedNews],
    players: dict[str, Player],
) -> tuple[list[DigestItem], list[DigestItem]]:
    """Rank and write up ``items`` (already ``act_now``/``monitor``; never ``ignore``).

    Returns ``(action_needed, watch)`` — each ordered most-urgent first, ready to hand
    to :class:`ffa.email.content.LeagueSection`. Empty in, empty out, no call made.
    """
    if not items:
        return [], []
    if any(i.action not in ("act_now", "monitor") for i in items):
        raise ValueError("edit_digest only takes act_now/monitor items; filter ignore first")

    result = client.structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(items, players),
        output_model=EditorResult,
        max_tokens=4096,
        extra_check=lambda r: _check_coverage(r, len(items)),
    )
    ranked = sorted(
        zip(result.item_ids, result.headlines, result.details, result.ranks, strict=True),
        key=lambda row: row[3],
    )
    action_needed: list[DigestItem] = []
    watch: list[DigestItem] = []
    for item_id, headline, detail, _rank in ranked:
        source = items[item_id]
        player = players.get(source.item.player_id)
        digest_item = DigestItem(
            headline=headline[:HEADLINE_MAX_CHARS],
            detail=detail,
            sources=(source.item.url,),
            player=player.display_name if player else None,
            team=player.team if player else None,
        )
        (action_needed if source.action == "act_now" else watch).append(digest_item)
    return action_needed, watch


def _check_coverage(result: EditorResult, count: int) -> None:
    got, want = set(result.item_ids), set(range(count))
    if got != want or len(result.item_ids) != len(got):
        missing, extra = sorted(want - got), sorted(got - want)
        problems = []
        if missing:
            problems.append(f"missing {missing}")
        if extra:
            problems.append(f"unknown ids {extra}")
        if len(result.item_ids) != len(got):
            problems.append("an id was repeated")
        raise ValueError(
            f"item_ids must cover exactly 0..{count - 1} once each: {'; '.join(problems)}"
        )


def _prompt(items: Sequence[ClassifiedNews], players: dict[str, Player]) -> str:
    blocks = []
    for i, classified in enumerate(items):
        player = players.get(classified.item.player_id)
        who = player.display_name if player else classified.item.player_id
        team = player.team if player and player.team else "no team"
        blocks.append(
            f"Item {i}: {who} ({team}) — classified {classified.action}\n"
            f"  Classifier's reason: {classified.reason}\n"
            f"  Headline: {classified.item.headline}\n"
            f"  Summary: {classified.item.summary or '(none)'}"
        )
    return "Rank and write up each item below.\n\n" + "\n\n".join(blocks)
