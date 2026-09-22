"""The dry-run provider: writes messages to files instead of sending them."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from ffa.email.dryrun import FileProvider
from ffa.email.provider import EmailError, OutboundEmail


def message(**overrides: str) -> OutboundEmail:
    base = dict(
        sender="ffa <onboarding@resend.dev>",
        to="me@example.test",
        subject="FFA Digest",
        html="<p>hi</p>",
        text="hi",
        idempotency_key="k1",
    )
    return OutboundEmail(**(base | overrides))


def test_writes_matching_html_and_text_files(tmp_path: Path) -> None:
    provider = FileProvider(tmp_path, now=lambda: datetime(2026, 9, 22, 9, 30, tzinfo=UTC))
    result = provider.send(message())
    html_path = Path(result.reference)
    assert html_path.parent == tmp_path
    assert html_path.name == "20260922-093000-email.html"
    assert html_path.read_text() == "<p>hi</p>"
    assert html_path.with_suffix(".txt").read_text() == "hi"
    assert result.provider == "dry-run"


def test_creates_the_output_directory_if_missing(tmp_path: Path) -> None:
    out_dir = tmp_path / "nested" / "out"
    FileProvider(out_dir).send(message())
    assert (out_dir).is_dir()
    assert len(list(out_dir.glob("*.html"))) == 1


def test_an_unwritable_directory_raises_email_error(tmp_path: Path) -> None:
    blocker = tmp_path / "out"
    blocker.write_text("not a directory")  # mkdir(out_dir) will collide with this file
    provider = FileProvider(blocker)
    with pytest.raises(EmailError, match="cannot write dry-run output"):
        provider.send(message())


def test_close_is_a_harmless_no_op(tmp_path: Path) -> None:
    FileProvider(tmp_path).close()
