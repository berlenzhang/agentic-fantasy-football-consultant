"""The dry-run "provider": write the message to a directory instead of sending it.

Each message becomes a ``.html`` file to open in a browser and a ``.txt`` file with the
plain-text alternative. Nothing leaves the machine.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from ffa.email.provider import EmailError, OutboundEmail, SendResult

DEFAULT_OUT_DIR = Path("out")


def _utcnow() -> datetime:
    return datetime.now(UTC)


class FileProvider:
    name = "dry-run"

    def __init__(
        self, out_dir: Path = DEFAULT_OUT_DIR, *, now: Callable[[], datetime] = _utcnow
    ) -> None:
        self._out_dir = out_dir
        self._now = now

    def send(self, message: OutboundEmail) -> SendResult:
        stem = f"{self._now():%Y%m%d-%H%M%S}-email"
        html_path = self._out_dir / f"{stem}.html"
        try:
            self._out_dir.mkdir(parents=True, exist_ok=True)
            html_path.write_text(message.html, encoding="utf-8")
            html_path.with_suffix(".txt").write_text(message.text, encoding="utf-8")
        except OSError as exc:
            raise EmailError(
                f"cannot write dry-run output to {self._out_dir}: {exc.strerror or exc}",
                provider=self.name,
            ) from exc
        return SendResult(self.name, str(html_path))

    def close(self) -> None:
        """Nothing held open; here so callers can treat every provider the same way."""
