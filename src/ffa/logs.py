"""Structured logging: context fields on every record, JSON output, and secret redaction.

``configure_logging(settings)`` replaces each command's ad-hoc ``basicConfig``. With
``LOG_FORMAT=json`` (the GitHub Actions workflows), every line is one JSON object::

    {"ts": "...", "level": "WARNING", "logger": "ffa.jobs.daily", "msg": "...",
     "job": "pregame", "league_id": "123", "run_id": "ab12..."}

Context comes from :func:`log_context`, a context manager the jobs wrap around each league's
work, so a warning deep in a client is still tied to its league and run without passing ids
around (rule 5). ``extra={...}`` fields on a call are included too.

Every configured secret (API keys, tokens, the private ntfy topics, the healthcheck URL) is
replaced with ``[redacted]`` in every message, from any logger, before it is written.
"""

import json
import logging
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from ffa.config import Settings

_CONTEXT: ContextVar[Mapping[str, str] | None] = ContextVar("ffa_log_context", default=None)
# LogRecord's own attributes: anything else on a record came from ``extra=``.
_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "ctx"}
SECRET_FIELDS = (
    "anthropic_api_key",
    "resend_api_key",
    "postmark_server_token",
    "ntfy_token",
    "ntfy_topic",
    "feedback_ntfy_topic",
    "healthcheck_url",
)
REDACTED = "[redacted]"
_HANDLER_NAME = "ffa"


@contextmanager
def log_context(**fields: object) -> Iterator[None]:
    """Attach ``fields`` (league_id, run_id, job, ...) to every log record inside the block."""
    token = _CONTEXT.set({**(_CONTEXT.get() or {}), **{k: str(v) for k, v in fields.items()}})
    try:
        yield
    finally:
        _CONTEXT.reset(token)


def current_context() -> Mapping[str, str]:
    return dict(_CONTEXT.get() or {})


class ContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.ctx = current_context()
        return True


class RedactFilter(logging.Filter):
    """Replace every secret value with ``[redacted]`` in the rendered message."""

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        # longest first, so a secret containing another is replaced whole
        self._secrets = sorted({s for s in secrets if len(s) >= 6}, key=len, reverse=True)

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secrets:
            return True
        message = record.getMessage()
        cleaned = message
        for secret in self._secrets:
            cleaned = cleaned.replace(secret, REDACTED)
        if cleaned != message:
            record.msg, record.args = cleaned, None
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        entry.update(getattr(record, "ctx", {}))
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                entry[key] = value
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """``LEVEL logger: message [league_id=... run_id=...]``."""

    def format(self, record: logging.LogRecord) -> str:
        line = f"{record.levelname} {record.name}: {record.getMessage()}"
        ctx = getattr(record, "ctx", {})
        if ctx:
            line += " [" + " ".join(f"{k}={v}" for k, v in ctx.items()) + "]"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def configure_logging(settings: Settings, *, verbose: bool = False) -> None:
    """Route every ``ffa`` log through one handler on stderr, in ``settings.log_format``.
    ``verbose`` (a command's ``-v``) lowers the level to INFO."""
    level = logging.INFO if verbose else logging.getLevelName(settings.log_level.upper())
    if not isinstance(level, int):
        level = logging.WARNING
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if settings.log_format == "json" else TextFormatter())
    handler.addFilter(ContextFilter())
    handler.addFilter(RedactFilter([str(getattr(settings, f, "")) for f in SECRET_FIELDS]))
    handler.set_name(_HANDLER_NAME)
    root = logging.getLogger()
    for existing in list(root.handlers):  # only ours: a test's capture handler stays
        if existing.get_name() == _HANDLER_NAME:
            root.removeHandler(existing)
    root.addHandler(handler)
    root.setLevel(level)
