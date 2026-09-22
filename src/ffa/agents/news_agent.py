"""The News & Injury agent: classifies news already matched to one league's roster.

CLAUDE.md rule 3: this agent adds value only where it has information the projections
lack. It is handed exactly the ``NewsItem``s that :mod:`ffa.data.matching` already tied
to one league's roster, plus the roster context (starter or bench, position, team) code
already computed — it does not match names to players and it does not decide who
starts. For each item it decides how urgently the manager should react, and why.

Every claim it can cite is the item it was given (rule 4): the ``source``/``url`` on a
:class:`ClassifiedNews` always comes from the underlying ``NewsItem``, attached by code
after classification — never trusted from the model's own echo of it.

If there is nothing to classify, no call is made at all: silence over invention.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from ffa.agents.base import AgentClient
from ffa.data.news import NewsItem
from ffa.sleeper.models import Player
from ffa.sleeper.roster_view import RosterEntry

AGENT_NAME = "news_injury"

Action = Literal["act_now", "monitor", "ignore"]

SYSTEM_PROMPT = (
    "You are a fantasy football news classifier. You will be given a numbered list of "
    "news items already confirmed to be about players on one manager's roster, each "
    "with the player's position, team, and whether they currently start. Classify every "
    "item by how urgently the manager should react:\n"
    "- act_now: something that should change this week's lineup or a waiver claim "
    "(ruled out, a role change, a suspension, a trade that changes touches).\n"
    "- monitor: worth watching but not yet actionable (questionable, limited practice, "
    "an unconfirmed report).\n"
    "- ignore: routine, already reflected in the player's known status, or too minor to "
    "matter — most items should end up here.\n"
    "Base every reason only on the item's own headline and summary. Never state a fact, "
    "stat, or rumor that is not in the text you were given, and never guess at a game "
    "status the item doesn't state. If an item gives you nothing actionable, say so "
    "plainly rather than inventing urgency. Classify every item; do not skip any."
)


class NewsClassificationResult(BaseModel):
    """The model's answer: flat, equal-length parallel arrays rather than a nested list
    of objects, so the JSON schema the tool call is forced through is exactly the flat
    shape Anthropic's docs demonstrate (see agents/base.py's module docstring)."""

    model_config = ConfigDict(extra="forbid")

    item_ids: list[int]
    actions: list[Action]
    reasons: list[str]

    @model_validator(mode="after")
    def _same_length(self) -> "NewsClassificationResult":
        if not len(self.item_ids) == len(self.actions) == len(self.reasons):
            raise ValueError("item_ids, actions, and reasons must all be the same length")
        return self


@dataclass(frozen=True)
class ClassifiedNews:
    """One item, classified. ``source``/``url`` are the underlying ``NewsItem``'s own —
    never the model's."""

    item: NewsItem
    action: Action
    reason: str


def classify_news(
    client: AgentClient,
    model: str,
    items: Sequence[NewsItem],
    players: Mapping[str, Player],
    roster_by_player: Mapping[str, RosterEntry],
) -> list[ClassifiedNews]:
    """Classify ``items``, already matched to this league's roster.

    Empty in, empty out, no call made — rule 3: an agent with nothing new says nothing.
    """
    if not items:
        return []

    result = client.structured(
        model=model,
        system=SYSTEM_PROMPT,
        user=_prompt(items, players, roster_by_player),
        output_model=NewsClassificationResult,
        max_tokens=4096,
        extra_check=lambda r: _check_coverage(r, len(items)),
    )
    by_id = dict(
        zip(result.item_ids, zip(result.actions, result.reasons, strict=True), strict=True)
    )
    return [
        ClassifiedNews(item=items[i], action=a, reason=r) for i, (a, r) in sorted(by_id.items())
    ]


def _check_coverage(result: NewsClassificationResult, count: int) -> None:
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


def _prompt(
    items: Sequence[NewsItem],
    players: Mapping[str, Player],
    roster_by_player: Mapping[str, RosterEntry],
) -> str:
    blocks = []
    for i, item in enumerate(items):
        player = players.get(item.player_id)
        entry = roster_by_player.get(item.player_id)
        who = player.display_name if player else item.player_id
        team = player.team if player and player.team else "no team"
        position = player.position if player and player.position else "?"
        status = f"{entry.section} (slot {entry.slot})" if entry else "not currently rostered"
        blocks.append(
            f"Item {i}: {who} ({position}, {team}) — {status}\n"
            f"  Headline: {item.headline}\n"
            f"  Summary: {item.summary or '(none)'}\n"
            f"  Published: {item.published_at.isoformat()}"
        )
    return "Classify each item below.\n\n" + "\n\n".join(blocks)
