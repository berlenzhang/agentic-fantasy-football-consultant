"""DST-safe gating for cron-triggered runs.

GitHub Actions cron is UTC-only and cannot itself account for daylight saving. A job that
must run "at 7am local" needs two UTC cron entries, a year-round DST shift apart (e.g. 11:00
and 12:00 UTC for ``America/New_York``'s 7:00 EDT/EST), so one of the two firings is always
right. This module is what tells the *other* firing to do nothing: it is pure, deterministic
math over a ``now`` the caller supplies, never a clock of its own, so it stays testable without
mocking the wall clock.

A firing this module rejects is not a failure — it is the expected, silent half of a
deliberately redundant pair — so callers must not send it to Healthchecks.io at all.
"""

from dataclasses import dataclass
from datetime import datetime, time
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class TargetTime:
    """A local wall-clock time, and how many minutes on either side still count as "now"."""

    local_time: time
    window_minutes: int = 20


def parse_local_time(value: str) -> time:
    """Parse ``"HH:MM"`` (24-hour) into a :class:`~datetime.time`.

    Raises :class:`ValueError` (with a message naming the bad value) on anything else.
    """
    hour_str, sep, minute_str = value.partition(":")
    if not sep:
        raise ValueError(f"expected a time as HH:MM, got {value!r}")
    try:
        return time(hour=int(hour_str), minute=int(minute_str))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"expected a time as HH:MM, got {value!r}") from exc


def is_target_window(now: datetime, timezone: str, target: TargetTime) -> bool:
    """True if ``now`` (any timezone-aware instant) falls within ``target``'s window of
    ``target.local_time``, measured in ``timezone``'s local clock, on ``now``'s local date."""
    local = now.astimezone(ZoneInfo(timezone))
    target_local = local.replace(
        hour=target.local_time.hour,
        minute=target.local_time.minute,
        second=0,
        microsecond=0,
    )
    return abs((local - target_local).total_seconds()) <= target.window_minutes * 60
