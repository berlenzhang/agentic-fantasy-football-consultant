"""Rendering a Digest to HTML and text: the templates, not the content logic."""

import re
from datetime import UTC, datetime

from ffa.email.content import Digest, DigestItem, LeagueSection, headline
from ffa.email.render import render_digest
from ffa.validate.gate import HealthReport, SourceHealth, Status

NOW = datetime(2026, 9, 22, 9, 30, tzinfo=UTC)


def healthy() -> HealthReport:
    return HealthReport("L1", NOW, (SourceHealth("sleeper:league", Status.HEALTHY),), ())


def degraded() -> HealthReport:
    return HealthReport(
        "L1",
        NOW,
        (SourceHealth("rss:ESPN NFL", Status.DEGRADED, ("data is 3.0d old (max 2.0d)",)),),
        (),
    )


def full_league(**overrides: object) -> LeagueSection:
    base: dict[str, object] = dict(
        league_id="L1",
        league_name="Test League",
        team_name="My Team",
        health=healthy(),
        action_needed=(
            DigestItem(
                "Start Puka Nacua",
                "He's healthy and Lockett is questionable.",
                ("https://example.com/a",),
                player="Puka Nacua",
                team="LAR",
            ),
        ),
        watch=(DigestItem("Watch McCaffrey", "Limited in practice.", ("https://example.com/b",)),),
        fyi=(
            DigestItem("Robinson getting reps", "Per the team site.", ("https://example.com/c",)),
        ),
    )
    return LeagueSection(**(base | overrides))  # type: ignore[arg-type]


def digest_of(*leagues: LeagueSection, note: str | None = None) -> Digest:
    return Digest(generated_at=NOW, leagues=leagues, note=note)


NO_JINJA_LEFTOVER = re.compile(r"{[{%]")


# -- shared shape -----------------------------------------------------------------------------


def test_both_outputs_render_with_no_leftover_template_syntax() -> None:
    html, text = render_digest(digest_of(full_league()))
    assert not NO_JINJA_LEFTOVER.search(html)
    assert not NO_JINJA_LEFTOVER.search(text)


def test_the_headline_and_subject_appear_in_both_outputs() -> None:
    digest = digest_of(full_league())
    html, text = render_digest(digest)
    expected = headline(digest)
    assert expected in html and expected in text
    assert "FFA Digest" in html  # <title>


def test_the_html_declares_a_mobile_viewport() -> None:
    html, _ = render_digest(digest_of(full_league()))
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in html


# -- sections render only when non-empty --------------------------------------------------------


def test_all_three_sections_appear_when_populated() -> None:
    html, text = render_digest(digest_of(full_league()))
    for label in ("Action Needed", "Watch List", "FYI"):
        assert label in html
    for label in ("ACTION NEEDED", "WATCH LIST", "FYI"):
        assert label in text
    for item_text in ("Start Puka Nacua", "Watch McCaffrey", "Robinson getting reps"):
        assert item_text in html and item_text in text


def test_a_league_with_no_items_says_no_change_from_projections() -> None:
    quiet = LeagueSection("L1", "Test League", "My Team", healthy())
    html, text = render_digest(digest_of(quiet))
    assert "No change from projections." in html
    assert "No change from projections." in text
    for label in ("Action Needed", "Watch List", "FYI", "ACTION NEEDED", "WATCH LIST"):
        assert label not in html + text


def test_an_empty_section_is_left_out_while_others_still_show() -> None:
    only_watch = LeagueSection(
        "L1",
        "Test League",
        "My Team",
        healthy(),
        watch=(DigestItem("Watch someone", "why", ("https://example.com/a",)),),
    )
    html, text = render_digest(digest_of(only_watch))
    assert "Watch List" in html and "Action Needed" not in html and "FYI" not in html
    assert "WATCH LIST" in text and "ACTION NEEDED" not in text


# -- status line and multi-league ----------------------------------------------------------------


def test_each_leagues_own_status_line_is_shown() -> None:
    a = full_league(league_id="A", league_name="League A", health=healthy())
    b = full_league(league_id="B", league_name="League B", health=degraded())
    html, text = render_digest(digest_of(a, b))
    assert "✅ All sources healthy" in html and "✅ All sources healthy" in text
    assert "rss:ESPN NFL" in html and "rss:ESPN NFL" in text
    assert "League A" in html and "League B" in html


# -- the sample-digest note banner ----------------------------------------------------------------


def test_the_note_banner_shows_only_when_set() -> None:
    with_note = digest_of(full_league(), note="This is a sample.")
    without_note = digest_of(full_league())
    html_with, text_with = render_digest(with_note)
    html_without, text_without = render_digest(without_note)
    assert "This is a sample." in html_with and "This is a sample." in text_with
    assert "This is a sample." not in html_without and "This is a sample." not in text_without


# -- escaping ---------------------------------------------------------------------------------


def test_html_special_characters_are_escaped_in_html_but_left_alone_in_text() -> None:
    item = DigestItem(
        "Bench <script>alert(1)</script> & Foo's Team",
        "detail",
        ("https://example.com/a",),
    )
    html, text = render_digest(digest_of(full_league(action_needed=(item,))))
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html and "&amp;" in html and "&#39;" in html
    assert "Bench <script>alert(1)</script> & Foo's Team" in text
