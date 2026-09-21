"""A small on-disk cache for raw HTTP response bodies.

Freshness is judged from the file's mtime, so the cache needs no index and
survives across processes. Writes are atomic: a reader never sees a partial file.
"""

import hashlib
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path


class DiskCache:
    """Bytes-in, bytes-out cache under ``directory``, one file per key."""

    def __init__(self, directory: Path, *, clock: Callable[[], float] = time.time) -> None:
        self._directory = directory
        self._clock = clock

    def _path(self, key: str) -> Path:
        return self._directory / f"{hashlib.sha256(key.encode()).hexdigest()[:40]}.bin"

    def read(self, key: str) -> tuple[bytes, float] | None:
        """Return ``(body, age_seconds)`` for ``key``, or None if it was never stored."""
        path = self._path(key)
        try:
            body = path.read_bytes()
            age = self._clock() - path.stat().st_mtime
        except OSError:
            return None
        return body, max(age, 0.0)

    def write(self, key: str, body: bytes) -> None:
        """Store ``body`` under ``key``, replacing any earlier value atomically."""
        self._directory.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self._directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(body)
            os.replace(tmp_name, self._path(key))
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
