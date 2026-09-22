"""Healthchecks.io liveness pings (CLAUDE.md rule 6: every external call goes through a client).

``ffa daily`` runs unattended from a cron job; a missing ping is what tells the operator the
job never finished at all — a crashed runner, an unhandled exception, GitHub Actions itself
being down — which none of this package's own data checks can see. Healthchecks.io's external
monitor does the actual alerting once a ping is late or never arrives; this client's only job
is to make the ping attempt honestly, over :class:`~ffa.http.HttpClient` like every other
integration (timeouts, retries, throttling).

A ping that itself fails to reach Healthchecks.io must never take the job down: that failure
mode is exactly what the missing-ping alert already covers. :meth:`ping_success` and
:meth:`ping_fail` swallow :class:`~ffa.http.HttpError` and only log it.
"""

import logging
from types import TracebackType
from typing import Self

from ffa.config import Settings
from ffa.http import HttpClient, HttpError

log = logging.getLogger(__name__)


class HealthcheckClient:
    """Pings one Healthchecks.io check URL. A no-op everywhere if none is configured."""

    def __init__(self, http: HttpClient, url: str) -> None:
        self._http = http
        self._url = url.rstrip("/")

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(HttpClient(""), settings.healthcheck_url)

    @property
    def enabled(self) -> bool:
        return bool(self._url)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def ping_success(self) -> None:
        """Tell Healthchecks.io the job completed. A no-op if HEALTHCHECK_URL is unset."""
        self._ping(self._url)

    def ping_fail(self) -> None:
        """Tell Healthchecks.io the job failed, so it alerts right away instead of waiting
        out the grace period a merely-missing ping gets."""
        self._ping(f"{self._url}/fail")

    def _ping(self, url: str) -> None:
        if not self._url:
            return
        try:
            self._http.get_bytes(url, ttl=None)
        except HttpError as exc:
            log.warning("healthcheck ping to %s failed: %s", url, exc)
