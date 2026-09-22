"""schedule_gate: parsing HH:MM and matching a UTC instant against a DST-bracketed target."""

from datetime import UTC, datetime, time

import pytest

from ffa.jobs.schedule_gate import TargetTime, is_target_window, parse_local_time


def test_parse_local_time_reads_hh_mm() -> None:
    assert parse_local_time("07:00") == time(7, 0)
    assert parse_local_time("23:45") == time(23, 45)


@pytest.mark.parametrize("bad", ["", "garbage", "7", "07-00", "25:00", "07:99"])
def test_parse_local_time_rejects_anything_else(bad: str) -> None:
    with pytest.raises(ValueError, match="HH:MM"):
        parse_local_time(bad)


# America/New_York is EDT (UTC-4) in July and EST (UTC-5) in January: a 7:00am local target
# is 11:00 UTC in summer and 12:00 UTC in winter — exactly the two cron entries this gate exists
# to choose between.


def test_matches_the_edt_cron_firing_in_summer() -> None:
    now = datetime(2026, 7, 1, 11, 0, tzinfo=UTC)
    assert is_target_window(now, "America/New_York", TargetTime(time(7, 0)))


def test_rejects_the_est_cron_firing_in_summer() -> None:
    now = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)  # would be 8:00am EDT
    assert not is_target_window(now, "America/New_York", TargetTime(time(7, 0)))


def test_matches_the_est_cron_firing_in_winter() -> None:
    now = datetime(2026, 1, 15, 12, 0, tzinfo=UTC)
    assert is_target_window(now, "America/New_York", TargetTime(time(7, 0)))


def test_rejects_the_edt_cron_firing_in_winter() -> None:
    now = datetime(2026, 1, 15, 11, 0, tzinfo=UTC)  # would be 6:00am EST
    assert not is_target_window(now, "America/New_York", TargetTime(time(7, 0)))


def test_window_minutes_extends_the_tolerance() -> None:
    now = datetime(2026, 7, 1, 11, 15, tzinfo=UTC)  # 7:15am EDT
    assert is_target_window(now, "America/New_York", TargetTime(time(7, 0), window_minutes=20))
    assert not is_target_window(now, "America/New_York", TargetTime(time(7, 0), window_minutes=10))


def test_a_different_timezone_is_respected() -> None:
    # 7:00am in Los Angeles in July (PDT, UTC-7) is 14:00 UTC.
    now = datetime(2026, 7, 1, 14, 0, tzinfo=UTC)
    assert is_target_window(now, "America/Los_Angeles", TargetTime(time(7, 0)))
    assert not is_target_window(now, "America/New_York", TargetTime(time(7, 0)))
