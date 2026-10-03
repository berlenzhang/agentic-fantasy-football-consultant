"""The dry-run push "provider": write the notification to a text file instead of sending it."""

from pathlib import Path

from ffa.push.provider import PushError, PushMessage, PushResult

DEFAULT_OUT_DIR = Path("out")


class FilePushProvider:
    name = "dry-run"

    def __init__(self, out_dir: Path = DEFAULT_OUT_DIR) -> None:
        self._out_dir = out_dir

    def send(self, message: PushMessage) -> PushResult:
        path = self._out_dir / f"push-{message.key}.txt"
        try:
            self._out_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"[{message.priority}] {message.title}\n\n{message.body}\n", encoding="utf-8"
            )
        except OSError as exc:
            raise PushError(
                f"cannot write dry-run push to {self._out_dir}: {exc.strerror or exc}",
                provider=self.name,
            ) from exc
        return PushResult(self.name, str(path))

    def close(self) -> None:
        """Nothing held open."""
