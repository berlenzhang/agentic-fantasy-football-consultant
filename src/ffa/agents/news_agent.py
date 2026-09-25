"""What a classified news item is: the shape every agent downstream of research reads.

News classification used to be one call per league here (``classify_news``). It now happens per
player in the research fan-out (``agents/researcher.py``, ``jobs/research.py``): each researcher
classifies its own player's items with these same actions, so the Editor, the Lineup agent, and
the evidence the Lineup agent cites read :class:`ClassifiedNews` exactly as before.

Every claim it can cite is the item it was given (rule 4): the ``source``/``url`` on a
:class:`ClassifiedNews` always comes from the underlying ``NewsItem``, never from a model.
"""

from dataclasses import dataclass
from typing import Literal

from ffa.data.news import NewsItem

Action = Literal["act_now", "monitor", "ignore"]


@dataclass(frozen=True)
class ClassifiedNews:
    """One item, classified. ``source``/``url`` are the underlying ``NewsItem``'s own —
    never the model's."""

    item: NewsItem
    action: Action
    reason: str
