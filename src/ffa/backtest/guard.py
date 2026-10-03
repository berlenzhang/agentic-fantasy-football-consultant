"""Look-ahead guards for the backtest, and the ledger of what they could and couldn't guarantee.

Every input a replayed week sees passes through ``backtest/data.py``'s ``as_of``, which filters by
the simulated decision time and records here, for each kind of data, how far the filter can be
trusted:

* ``guaranteed`` — the data carries a timestamp or week that the filter checked
  (:func:`require_before` raises :class:`LookAheadError` otherwise);
* ``assumed`` — no timestamp, but the source's publication schedule puts it before the decision
  (e.g. the week's final injury report, published Friday/Saturday for a Sunday decision);
* ``not_guaranteed`` — no way to rule look-ahead out (e.g. a model that may have been trained on
  the season being replayed, or projections files whose publication time is unknown);
* ``missing`` — not a leak but the opposite: information the live system would have had that a
  replay can't recover (news feeds, game-day inactives). It biases the result *against* the agents.

The report prints every entry, so a result is never presented as cleaner than it is.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

Guarantee = Literal["guaranteed", "assumed", "not_guaranteed", "missing"]
_ORDER: dict[Guarantee, int] = {"not_guaranteed": 0, "assumed": 1, "missing": 2, "guaranteed": 3}


class LookAheadError(Exception):
    """A replayed week tried to use something published after its decision time."""


def require_before(available_at: datetime, decision_time: datetime, what: str) -> None:
    if available_at > decision_time:
        raise LookAheadError(
            f"{what} was available at {available_at.isoformat()}, after the simulated decision "
            f"time {decision_time.isoformat()}"
        )


def require_prior_weeks(weeks: Iterable[int], week: int, what: str) -> None:
    """Raise unless every week in ``weeks`` is strictly before ``week``."""
    late = sorted({w for w in weeks if w >= week})
    if late:
        raise LookAheadError(f"{what} includes week(s) {late}, not before week {week}")


@dataclass
class LeakFlag:
    key: str
    source: str
    guarantee: Guarantee
    detail: str
    count: int = 1  # how many times (weeks, players) it applied


class Ledger:
    """What the backtest could and couldn't guarantee, aggregated by ``key``."""

    def __init__(self) -> None:
        self._flags: dict[str, LeakFlag] = {}

    def note(
        self, key: str, source: str, guarantee: Guarantee, detail: str, *, count: int = 1
    ) -> None:
        if count <= 0:
            return
        if key in self._flags:
            self._flags[key].count += count
        else:
            self._flags[key] = LeakFlag(key, source, guarantee, detail, count)

    def flags(self) -> list[LeakFlag]:
        return sorted(self._flags.values(), key=lambda f: (_ORDER[f.guarantee], f.key))

    def of(self, guarantee: Guarantee) -> list[LeakFlag]:
        return [f for f in self.flags() if f.guarantee == guarantee]
