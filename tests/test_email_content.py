"""Pure content-model logic: headlines, status lines, subjects — no rendering, no I/O."""

from datetime import UTC, datetime

import pytest

from ffa.email.content import Digest, DigestItem, LeagueSection, headline, status_line, subject_line
from ffa.validate.gate import HealthReport, SourceHealth, Status

NOW = datetime(2026, 9, 22, 12, 0, tzinfo=UTC)


def health(*sources: SourceHealth) -> HealthReport:
    """A report with the given sources; ``HealthReport.status`` is derived from them."""
    return HealthReport("L1", NOW, sources, ())


def item(headline_text: str = "Start someone", **overrides: object) -> DigestItem:
    return DigestItem(
        headline=headline_text,
        detail="because reasons",
        sources=("https://example.com/a",),
        **overrides,  # type: ignore[arg-type]
    )


def league(**overrides: object) -> LeagueSection:
    base: dict[str, object] = dict(
        league_id="L1",
        league_name="Test League",
        team_name="My Team",
        health=health(SourceHealth("sleeper:league", Status.HEALTHY)),
    )
    return LeagueSection(**(base | overrides))  # type: ignore[arg-type]


# -- DigestItem: rule 4 -------------------------------------------------------------------------


def test_an_item_with_no_sources_is_refused() -> None:
    with pytest.raises(ValueError, match="rule 4"):
        DigestItem(headline="h", detail="d", sources=())


def test_subtitle_combines_player_and_team_when_both_are_given() -> None:
    assert item(player="Puka Nacua", team="LAR").subtitle == "Puka Nacua · LAR"
    assert item(player="Puka Nacua").subtitle == "Puka Nacua"
    assert item().subtitle == ""


# -- Digest: at least one league ----------------------------------------------------------------


def test_a_digest_needs_at_least_one_league() -> None:
    with pytest.raises(ValueError, match="at least one league"):
        Digest(generated_at=NOW, leagues=())


# -- headline -------------------------------------------------------------------------------------


def test_no_action_items_anywhere_says_so() -> None:
    digest = Digest(generated_at=NOW, leagues=(league(),))
    assert headline(digest) == "No action needed today"


def test_one_action_item_is_the_headline_verbatim() -> None:
    digest = Digest(generated_at=NOW, leagues=(league(action_needed=(item("Start Nacua"),)),))
    assert headline(digest) == "Do this: Start Nacua"


def test_several_action_items_show_the_first_plus_a_count() -> None:
    digest = Digest(
        generated_at=NOW,
        leagues=(league(action_needed=(item("Start Nacua"), item("Bench Woods"))),),
    )
    assert headline(digest) == "Do this: Start Nacua (+1 more)"


def test_action_items_across_leagues_all_count_toward_the_headline() -> None:
    digest = Digest(
        generated_at=NOW,
        leagues=(
            league(league_id="A", action_needed=(item("Start Nacua"),)),
            league(league_id="B", action_needed=(item("Bench Woods"), item("Drop Foo"))),
        ),
    )
    assert headline(digest) == "Do this: Start Nacua (+2 more)"


def test_watch_and_fyi_items_never_drive_the_headline() -> None:
    digest = Digest(generated_at=NOW, leagues=(league(watch=(item(),), fyi=(item(), item())),))
    assert headline(digest) == "No action needed today"


# -- status_line -------------------------------------------------------------------------------


def test_a_healthy_report_says_all_clear() -> None:
    h = health(SourceHealth("sleeper:league", Status.HEALTHY))
    assert status_line(h) == "✅ All sources healthy"


def test_a_degraded_report_names_the_unhealthy_source_and_reason() -> None:
    h = health(
        SourceHealth("sleeper:league", Status.HEALTHY),
        SourceHealth("rss:ESPN NFL", Status.DEGRADED, ("data is 3.0d old (max 2.0d)",)),
    )
    line = status_line(h)
    assert line.startswith("⚠️ Degraded:")
    assert "rss:ESPN NFL (data is 3.0d old (max 2.0d))" in line
    assert "sleeper:league" not in line  # only the unhealthy sources are named


def test_a_failed_report_is_marked_failed() -> None:
    h = health(SourceHealth("sleeper:rosters", Status.FAILED, ("fetch failed: x",)))
    assert status_line(h).startswith("❌ Failed:")


# -- subject_line -------------------------------------------------------------------------------


def test_subject_line_wraps_the_headline() -> None:
    digest = Digest(generated_at=NOW, leagues=(league(action_needed=(item("Start Nacua"),)),))
    assert subject_line(digest) == "FFA Digest — Do this: Start Nacua"


def test_a_very_long_headline_is_truncated_for_the_subject_line() -> None:
    long_headline = "x" * 200
    digest = Digest(generated_at=NOW, leagues=(league(action_needed=(item(long_headline),)),))
    subject = subject_line(digest)
    assert len(subject) <= 78
    assert subject.endswith("…")
